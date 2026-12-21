"""Experiment definitions, perturbations, condition checkpoints and audit logs."""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
import gzip
import json
from pathlib import Path
from statistics import mean, stdev
from random import Random

from . import core, metrics, project, train

NAMES = {"exp1":"候选生成","exp2":"方法对比","exp3":"权重学习","exp4":"多视图与消融","exp5":"鲁棒性"}
EQUAL=[.2]*5
STRESS={"平移":(.5,1,1.5),"端点":(.1,.25,.5),"界线":(.1,.2,.3,.4),
        "读数":(.05,.1,.2),"缺图标注":(.25,.5,1)}
PIXELS={"缩放":(.25,.5,.75),"遮挡":(.10,.20,.30)}


def perturb(pub, target, kind, amount, seed):
    """One shared displacement per tick; remove annotations on the reference side only."""
    result=deepcopy(pub)
    rng=Random(f"{pub['id']}:{target}:{kind}:{seed}")
    sheet=result["views"][target]
    dims=sheet["dims"]
    h=sheet["h"] or 1.
    changed=0
    if kind=="缺图标注":
        for v,other in result["views"].items():
            if v!=target:
                old=other["dims"]
                other["dims"]=[d for d in old if rng.random()>=amount]
                changed+=len(old)-len(other["dims"])
    if kind=="平移" and dims:
        # Reassign shifted labels to slots by maximum benefit over leaving a slot blank.
        words=[]
        for d in dims:
            if d.get("center") is not None and d["text"]:
                delta=rng.choice([-1,1])*amount*h
                box=list(d["box"])
                for k in ([0,2] if d["axis"]=="x" else [1,3]):
                    box[k]+=delta if d["axis"]=="x" else -delta
                words.append((d["axis"],d["center"]+delta,d["t"],box,d["text"],d["value"]))
            d.update(center=None,text="",value=None,box=None)
        costs=[]
        for dim in dims:
            a,b=dim["a"],dim["b"]
            costs.append([abs(t-dim["t"])/h+abs(s-(a+b)/2)/max(h,b-a)
                          if axis==dim["axis"] and a-.25*h<=s<=b+.25*h and abs(t-dim["t"])<=1.5*h
                          else 1e6 for axis,s,t,*_ in words]+[2.]*len(dims))
        for i,j in enumerate(assign(costs)):
            if j<len(words) and costs[i][j]<2.:
                _,s,_,box,text,value=words[j]
                dims[i].update(center=s,text=text,value=value,box=box)
        changed=len(words)
    shifts={}
    for d in dims:
        if kind=="端点":
            for j,name in enumerate(("a","b")):
                tick=d["ticks"][j]
                d[name]+=shifts.setdefault(tick,rng.gauss(0,amount*h))
            changed+=1
        if kind=="界线":
            for j in [0,1]:
                if d["wit"][j] is not None and rng.random()<amount:
                    d["wit"][j]=None
                    changed+=1
        if kind=="读数" and rng.random()<amount:
            raw=d["text"] or ""
            digits=[k for k,c in enumerate(raw) if c.isdecimal()]
            if digits:
                k=rng.choice(digits)
                new=rng.choice([a for a in "0123456789" if a!=raw[k]])
                raw=raw[:k]+new+raw[k+1:]
                d.update(text=raw,value=float(raw))
                changed+=1
    return result,changed


def assign(cost):
    """Minimum-cost rectangular assignment, n rows and at least n columns."""
    n,m=len(cost),len(cost[0])
    u,v,p,way=[0.]*(n+1),[0.]*(m+1),[0]*(m+1),[0]*(m+1)
    for i in range(1,n+1):
        p[0]=i
        j0=0
        used=set()
        best=[float("inf")]*(m+1)
        while p[j0]:
            used.add(j0)
            i0=p[j0]
            delta=float("inf")
            for j in range(1,m+1):
                if j in used:
                    continue
                c=cost[i0-1][j-1]-u[i0]-v[j]
                if c<best[j]:
                    best[j],way[j]=c,j0
                if best[j]<delta:
                    delta,j1=best[j],j
            for j in range(m+1):
                if j in used:
                    u[p[j]]+=delta
                    v[j]-=delta
                else:
                    best[j]-=delta
            j0=j1
        while j0:
            p[j0],j0=p[way[j0]],way[j0]
    ans=[0]*n
    for j,i in enumerate(p[1:]):
        if i:
            ans[i-1]=j
    return ans


def variants(group,model):
    base={k:model[k] for k in ("weights","eta","lam","beta")}
    local=dict(base,eta=0,lam=0)
    if group=="exp2":
        return {"文字最近邻":dict(local,method="nearest"),"端点几何":dict(local,method="endpoint"),
                "等权":dict(local,weights=EQUAL),"学习权重":local,"单图尺寸链":dict(base,eta=0),"完整模型":base}
    if group=="exp3":
        return {"等权":dict(base,eta=0,weights=EQUAL),"学习权重":dict(base,eta=0)}
    ref={"关闭跨图":dict(base,eta=0),"完整模型":base}
    if not base["eta"]:
        ref["正系数对照"]=dict(base,eta=model["positive_eta"])
    if group=="exp4":
        ref.update({"等权替换":dict(base,weights=EQUAL),"关闭链约束":local|{"eta":base["eta"]},
                    "等权独立":dict(local,weights=EQUAL)})
        for k in range(5):
            ref[f"去掉 f{k+1}"]=dict(base,drop=k)
    return ref


def aggregate(records):
    groups=defaultdict(list)
    for r in records:
        groups[(r["method"],r.get("view"),r.get("noise"),r.get("level"))].append(r)
    result=[]
    for runs in groups.values():
        first=runs[0]
        row={k:first[k] for k in ("method","view","noise","level") if k in first}
        row["seeds"]=len(runs)
        for k,v in first.items():
            if k=="seed" or k in row or isinstance(v,(str,list)):
                continue
            numbers=[r[k] for r in runs if r[k] is not None]
            row[k]=mean(numbers) if numbers else None
            if k in ("accuracy","edge_f1","e2e_f1","shared_accuracy"):
                row[k+"_sd"]=stdev(numbers) if len(numbers)>1 else None
        result.append(row)
    return result


def fit_models(cache, parts, cases, smoke, force):
    models=[]
    for seed in ([42] if smoke else [42,43,44]):
        path=cache/f"ga-{seed}.json"
        if force or not path.exists():
            print(f"学习特征权重，种子 {seed}",flush=True)
            train_set=[cases[b][1:] for b in parts["train"]]
            validation=[cases[b][1:] for b in parts["val"]]
            model=train.fit(train_set,validation,seed=seed,smoke=smoke)
            project.write(path,model)
        else:
            print(f"复用权重 {seed}")
        models.append(project.load(path))
    return models


def evaluate(cases,settings,tag,log=None,target=None):
    rows,edge_counts=[],Counter()
    conflict=0
    for b,(pub,prepared,truth) in cases.items():
        pred=core.predict(prepared,**settings)
        rr,counts=metrics.measure(pub,truth,pred,target)
        rows.extend(rr)
        edge_counts.update(counts)
        obs=list(metrics.observations(pub,pred))
        conflict+=sum(o["status"]=="conflict" for o in obs)
        if log:
            detail=dict(**tag,building=b,observations=obs,predictions=pred,
                        dims={v:g["dims"] for v,g in pub["views"].items()})
            log.write(json.dumps(detail,ensure_ascii=False,allow_nan=False)+"\n")
    main,breakdown=metrics.summarize(rows,edge_counts,not target)
    main.update(conflicts=conflict,**tag)
    if main["n_covered"] < main["correct"]:
        raise AssertionError("coverage error")
    return main,[r|tag for r in breakdown],rows


def _degrade(conf,cases,view,kind,level,seed,jobs):
    changed=0
    result={}
    if not level:
        return cases,0
    if kind in PIXELS:
        from . import image
        args=[(conf,b,False,1-level if kind=="缩放" else 1.,level if kind=="遮挡" else 0.,view,seed)
              for b in cases]
        views=project.parallel(project.get_image,args,jobs)
    for b,(pub,_,truth) in cases.items():
        if kind in PIXELS:
            modified=deepcopy(pub)
            modified["views"][view]=next(views)["views"][view]
            given,gt=map(project.load,project.sample_paths(conf,b))
            truth=image.align(modified,given,gt)
            changed+=1
        else:
            modified,n=perturb(pub,view,kind,level,seed)
            changed+=n
        result[b]=(modified,core.build(modified),truth)
    return result,changed


def robustness(conf,cases,mode,models,cache,force,jobs):
    result=[]
    tests=STRESS.copy()
    if mode=="png":
        tests.update(PIXELS)
    for view in ("plan","side","front"):
        print(f"鲁棒性试验：{view}",flush=True)
        for noise,levels in tests.items():
            for level in (0,*levels):
                path=cache/f"{view}-{noise}-{level}.json"
                if path.exists() and not force:
                    result.extend(project.load(path))
                    continue
                # Keep perturbations identical for all optimizers and ablations.
                cases2,num=_degrade(conf,cases,view,noise,level,42,jobs)
                rows=[]
                for model in models:
                    for name,settings in variants("exp5",model).items():
                        tag=dict(seed=model["seed"],method=name,view=view,noise=noise,level=level,
                                 changed=num,eta=settings["eta"])
                        r,_,_=evaluate(cases2,settings,tag,target=view)
                        rows.append(r)
                project.write(path,rows)
                result.extend(rows)
    clean={(r["seed"],r["method"],r["view"],r["noise"]):r["accuracy"] for r in result if r["level"]==0}
    for r in result:
        baseline=clean[r["seed"],r["method"],r["view"],r["noise"]]
        r["delta_pp"]=100*(r["accuracy"]-baseline) if baseline is not None else None
    return result


def run(group,conf,cases,mode,models,folder,cache,options):
    records=[]
    detail=[]
    diffs=[]
    failures=[]
    settings_log=[]
    if group=="exp5":
        records=robustness(conf,cases,mode,models,cache/"perturb",options.force,options.jobs)
    elif group=="exp1":
        for radius in (.5,1,1.5,2,2.5,3):
            batch={k:(p,core.build(p,radius),t) for k,(p,_,t) in cases.items()}
            r,rr,_=evaluate(batch,{},dict(seed=42,method=f"{radius:g}h",radius=radius))
            cols=("seed","method","radius","group","category","N","coverage","candidates","empty_rate","single_rate","multi_rate","n_covered","n_count")
            records.append({k:r[k] for k in cols if k in r})
            detail.extend({k:row[k] for k in cols if k in row} for row in rr)
    else:
        with gzip.open(folder/"predictions.jsonl.gz","wt",encoding="utf8",compresslevel=2) as log:
            for model in models:
                control={}
                for name,settings in variants(group,model).items():
                    tag=dict(seed=model["seed"],method=name)
                    settings_log.append({**settings,**tag,"scoring":settings.get("method","score")})
                    r,rr,rows=evaluate(cases,settings,tag,log)
                    detail+=rr
                    failures.extend(t|tag for t in rows if t["reason"]!="ok")
                    if group=="exp4":
                        counts=Counter()
                        for t in rows:
                            k=t["building"],t["view"],t["dim"]
                            if name=="关闭跨图":
                                control[k]=t
                            old=control[k]
                            if t["predicted"]!=old["predicted"]:
                                change=t["correct"]-old["correct"]
                                counts[change]+=1
                                diffs.append(dict(**tag,**t,before=old["predicted"],change=change))
                        r.update(fixed=counts[1],regressed=counts[-1],changed=sum(counts.values()))
                    records.append(r)
    tables={"summary":aggregate(records),"runs":records,"breakdown":detail,
            "errors":failures,"changes":diffs,"settings":settings_log}
    if group=="exp3":
        tables["history"]=[dict(seed=m["seed"],**r) for m in models for r in m["history"]]
        tables["validation"]=[dict(seed=m["seed"],**r) for m in models for r in m["grid"]]
        tables["weights"]=[dict(seed=m["seed"],feature=f"f{i+1}",weight=w,available=m["activation"][i])
                           for m in models for i,w in enumerate(m["weights"])]
    return tables

