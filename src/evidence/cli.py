"""Command line entry for portable batch runs."""
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import time
import shutil
import sys
import traceback
import platform
import importlib.metadata
from . import project, core, experiments, reports
import logging


def get_args(argv):
    p=argparse.ArgumentParser(description="门式刚架多视图尺寸标注实验")
    p.add_argument("command",choices=["prepare",*experiments.NAMES,"all"])
    p.add_argument("--mode", choices=["elements","png","both"],default="elements")
    p.add_argument("--data-root",type=Path)
    p.add_argument("--out-root",type=Path)
    p.add_argument("--expected-buildings",type=int,default=500)
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--force",action="store_true",help="重新计算，保留历史运行目录")
    p.add_argument("--smoke",action="store_true",help="最多 4 栋调试，独立配置和输出")
    args=p.parse_args(argv)
    if args.command=="prepare" and not args.data_root:
        p.error("prepare 需要 --data-root")
    if args.jobs<1:
        p.error("--jobs 需大于 0")
    return args


def stamp():
    return datetime.now().strftime("%Y%m%d-%H%M%S-%f")


def publish(src,dst):
    dst.parent.mkdir(exist_ok=True,parents=True)
    tmp=dst.with_name(dst.name+"."+stamp())
    shutil.copytree(src,tmp)
    old=dst.with_name(dst.name+".old."+stamp())
    if dst.exists():
        dst.rename(old)
    try:
        tmp.rename(dst)
    except Exception:
        if old.exists():
            old.rename(dst)
        raise
    if old.exists():
        # Only our own, already archived HTML export is ever replaced.
        shutil.rmtree(old)


def refresh(conf):
    out=Path(conf["out"])
    latest=out/"latest"
    dataset=conf["dataset"]
    if latest.exists() and (not (latest/"batch.txt").exists() or
                            (latest/"batch.txt").read_text(encoding="utf8").strip()!=dataset):
        latest.rename(out/("previous-"+stamp()))
    latest.mkdir(parents=True,exist_ok=True)
    project.write(latest/"batch.txt",dataset)
    shutil.copyfile(out/"datasets"/dataset/"dataset_summary.csv",latest/"dataset_summary.csv")
    reports.index(conf,latest)
    return latest


def run_mode(conf,mode,opt,latest):
    out=Path(conf["out"])
    fingerprint=project.version()
    cache=out/"datasets"/conf["dataset"]/"experiments"/mode/fingerprint
    groups=list(experiments.NAMES) if opt.command=="all" else [opt.command]
    pending=[]
    for name in groups:
        checkpoint=cache/(name+".json")
        if checkpoint.exists() and not opt.force:
            prev=out/"runs"/project.load(checkpoint)["run"]
            if (prev/"done.json").is_file() and (prev/"report/index.html").is_file():
                target=latest/mode/name
                if not (target/"index.html").is_file() or not (target/"done.json").is_file() or project.load(target/"done.json")!=project.load(prev/"done.json"):
                    publish(prev/"report",target)
                print(f"复用 {mode} {name}：{target/'index.html'}")
                continue
        pending.append(name)
    if not pending:
        return
    print(f"{mode} 提取与准备 {len(conf['ids'])} 栋建筑",flush=True)
    cases={b:(pub,core.build(pub),gt) for b,(pub,gt) in
           project.inputs(conf,mode,opt.jobs,opt.force).items()}
    models=[]
    test={b:cases[b] for b in conf["split"]["test"]}
    for name in pending:
        start=time.monotonic()
        run_id=f"{stamp()}-{mode}-{name}"
        folder=out/"runs"/run_id
        folder.mkdir(parents=True)
        print(f"开始 {name} {experiments.NAMES[name]}",flush=True)
        config=dict(mode=mode,group=name,run=run_id,code=fingerprint,dataset=conf["dataset"],
                    smoke=conf["smoke"],split=conf["split"],jobs=opt.jobs)
        project.write(folder/"config.json",config)
        try:
            if name!="exp1" and not models:
                models=experiments.fit_models(cache,conf["split"],cases,opt.smoke,opt.force)
            if name!="exp1":
                project.write(folder/"weights.json",models)
            tables=experiments.run(name,conf,test,mode,models,folder,cache,opt)
            reports.render(conf,mode,name,folder,tables,test,models)
            info=dict(run=run_id,signature=fingerprint,seconds=round(time.monotonic()-start,2),
                      python=platform.python_version(),package_versions={})
            for package in ("numpy","openpyxl","matplotlib","Pillow","opencv-python","opencv-python-headless","scipy"):
                try:
                    info["package_versions"][package]=importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    pass
            project.write(folder/"report/done.json",info)
            project.write(folder/"done.json",info)
            dst=latest/mode/name
            publish(folder/"report",dst)
            project.write(cache/(name+".json"),{"run":run_id})
            refresh(conf)
            print(f"{name} 用时 {info['seconds']} 秒。{dst/'index.html'}\n{dst/'results.xlsx'}",flush=True)
        except Exception:
            project.write(folder/"incomplete.log",traceback.format_exc())
            raise


def main(root=None,argv=None):
    logging.getLogger("fontTools.subset").setLevel(logging.ERROR)
    opt=get_args(argv)
    root=root or Path.cwd()
    default=Path(root)/"runs"/"association"
    pointer=default/("active-smoke.json" if opt.smoke else "active.json")
    try:
        if not (default/".gitignore").exists():
            project.write(default/".gitignore","*\n")
        if opt.command=="prepare":
            conf=project.prepare(opt,root,pointer)
        else:
            if opt.data_root:
                raise ValueError("请先用 prepare 配置数据目录。")
            if opt.out_root:
                pointer=opt.out_root.resolve()/("smoke" if opt.smoke else "")/"project.json"
            if not pointer.exists():
                raise ValueError("请先运行 prepare --data-root <样本目录>，调试模式前后均加 --smoke。")
            conf=project.load(pointer)
            if conf["version"]!=project.version("data","project"):
                raise ValueError("数据适配器已更新，请重新运行 prepare。")
        latest=refresh(conf)
        print("调试结果" if opt.smoke else "正式实验", {k:len(v) for k,v in conf["split"].items()})
        if opt.command!="prepare":
            for mode in (["elements","png"] if opt.mode=="both" else [opt.mode]):
                run_mode(conf,mode,opt,latest)
        print("结果入口",refresh(conf)/"index.html")
        print("图表报告",latest/"report.html")
        return 0
    except Exception as e:
        print(f"实验未完成：{type(e).__name__}: {e}",file=sys.stderr)
        if not isinstance(e,(ValueError,FileNotFoundError,ImportError)):
            traceback.print_exc()
        return 1

