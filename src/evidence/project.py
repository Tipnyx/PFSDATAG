"""Dataset setup, cache invalidation and restartable building-level work."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile
import numpy as np
from . import data, metrics


def load(file):
    return json.loads(Path(file).read_bytes())


def write(file, obj):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    value = obj if isinstance(obj,str) else json.dumps(obj, ensure_ascii=False, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=file.parent, delete=False) as handle:
        handle.write(value)
        tmp = Path(handle.name)
    tmp.replace(file)


def table(file, rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    file.parent.mkdir(exist_ok=True,parents=True)
    with file.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def digest(files):
    sha=hashlib.sha256()
    for f in files:
        sha.update(f.name.encode())
        sha.update(f.read_bytes())
    return sha.hexdigest()[:20]


def version(*names):
    path=Path(__file__).parent
    files=[path/(n+".py") for n in names] if names else sorted(path.glob("*.py"))
    return digest(files)


def split(groups):
    keys=sorted(groups)
    if len(keys)<3:
        raise ValueError("至少需要 3 个独立建筑组，才能划分训练、验证、测试集。")
    np.random.default_rng(42).shuffle(keys)
    i=min(len(keys)-2,int(.7*len(keys)))
    j=i+max(1,int(.15*len(keys)))
    return {k:sorted(b for z in part for b in groups[z]) for k,part in
            zip(("train","val","test"),(keys[:i],keys[i:j],keys[j:]))}


def inspect_sample(args):
    folder,cache,force=args
    base=folder/"engineering"
    files=[base/"annotations.json",folder/"detail_model.json"]+[base/f for f in data.VIEWS.values()]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(str(f))
    token=digest(files)
    out=cache/folder.name/token
    if not force and all((out/f).exists() for f in ("meta.json","public.json","truth.json")):
        return load(out/"meta.json")
    pub,truth=data.load_sample(folder)
    # A second render of exactly the same structural model stays in the same split.
    model=load(folder/"detail_model.json")
    body=json.dumps([model.get(k) for k in ("params","layout","members")],sort_keys=True)
    physical=hashlib.sha256(body.encode()).hexdigest()
    gt={(v,i):g["key"] for v in data.VIEWS for i,g in truth[v].items() if g["pair"]}
    pairs=metrics.edges(gt)
    counts=Counter(truth[v][i]["type"] for (v,i),_ in pairs)
    counts2=Counter(truth[v][i]["type"] for v,i in gt)
    info=dict(building=folder.name, dataset_id=str(model.get("sample_id",folder.name)),
              checksum=token,physical=physical, valid=len(gt),edges=len(pairs),
              **{v:len(truth[v]) for v in data.VIEWS},
              **{"pair_"+k:value for k,value in counts.items()},
              **{"type_"+k:value for k,value in counts2.items()})
    write(out/"public.json",pub)
    write(out/"truth.json",truth)
    write(out/"meta.json",info)
    return info


def parallel(fn, items, jobs):
    if jobs<=1:
        for arg in items:
            yield fn(arg)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            yield from pool.map(fn,items)


def prepare(options, root, pointer):
    source=options.data_root.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"样本目录不存在: {source}")
    out=(options.out_root or root/"runs"/"association").resolve()
    if options.smoke:
        out=out/"smoke"
    if options.smoke:
        # Intentionally limit discovery before opening any sample contents.
        from itertools import islice
        folders=sorted(islice((p for p in sorted(source.glob("sample_*")) if p.is_dir()),4))
    else:
        folders=sorted(p for p in source.glob("sample_*") if p.is_dir())
    if not options.smoke and len(folders)!=options.expected_buildings:
        raise ValueError(f"发现 {len(folders)} 个样本目录，预期 {options.expected_buildings}，请检查 --data-root。")
    cache=out/"datasets"/version("data","project")/"elements"
    items=[(folder,cache,options.force) for folder in folders]
    records=[]
    for i,r in enumerate(parallel(inspect_sample,items,options.jobs),1):
        records.append(r)
        if i%25==0 or i==len(items):
            print(f"已检查建筑 {i}/{len(items)}",flush=True)
    if len({r["dataset_id"] for r in records})!=len(records):
        raise ValueError("sample_id 重复，请先校对输入批次。")
    groups={}
    for r in records:
        groups.setdefault(r["physical"],[]).append(r["building"])
    parts=split(groups)
    fingerprint=hashlib.sha256(json.dumps([records,parts,str(cache)],sort_keys=True).encode()).hexdigest()[:16]
    folder=out/"datasets"/fingerprint
    by_id={r["building"]:r for r in records}
    for name,ids in parts.items():
        for b in ids:
            by_id[b]["split"]=name
    conf=dict(source=str(source),out=str(out),cache=str(cache),dataset=fingerprint,
              smoke=options.smoke,ids=by_id,split=parts,version=version("data","project"))
    write(folder/"manifest.json",records)
    write(folder/"split.json",parts)
    table(folder/"dataset_summary.csv",records)
    write(out/"project.json",conf)
    write(pointer,conf)
    return conf


def sample_paths(conf,b):
    f=Path(conf["cache"])/b/conf["ids"][b]["checksum"]
    return f/"public.json",f/"truth.json"


def get_image(args):
    conf,b,force,scale,occlusion,view,seed=args
    from . import image
    key=f"{view or 'all'}-{scale}-{occlusion}-{seed}"
    directory=Path(conf["out"])/"datasets"/conf["dataset"]/"image"/version("image")/b
    file=directory/(key+".json")
    if not force and file.exists():
        return load(file)
    pub=image.extract(Path(conf["source"])/b,scale=scale,occlusion=occlusion,seed=seed,view=view)
    write(file,pub)
    return pub


def inputs(conf,mode,jobs,force=False):
    ids=list(conf["ids"])
    if mode=="png":
        from . import image
        image._deps()
        images=parallel(get_image,[(conf,b,force,1.,0.,None,42) for b in ids],jobs)
    cases={}
    for b in ids:
        pub,truth=map(load,sample_paths(conf,b))
        if mode=="png":
            predicted=next(images)
            truth=image.align(predicted,pub,truth)
            pub=predicted
        cases[b]=(pub,truth)
    return cases
