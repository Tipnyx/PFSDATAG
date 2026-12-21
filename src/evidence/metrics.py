"""Instance matching and cross-view metrics. Truth is only read after decoding."""
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
from decimal import Decimal


def ratio(x, n):
    return x / n if n else None


def equal_mm(a, b):
    return a is not None and b is not None and Decimal(str(a)) == Decimal(str(b))


def edges(mapping):
    groups = defaultdict(list)
    for node, key in mapping.items():
        if key:
            groups[tuple(key)].append(node)
    return {(a, b) for group in groups.values() for a, b in combinations(sorted(group), 2)
            if a[0] != b[0]}


def observations(public, pred):
    """Group independently of eta or the truth. Never pool unkeyed observations."""
    groups = defaultdict(list)
    for v, sheet in public["views"].items():
        for dim in sheet["dims"]:
            i = dim["id"]
            p = pred[v][i]
            if p["pair"]:
                k = tuple(p["key"]) if p["key"] else (public["id"], v, i)
                groups[k].append(dict(view=v, dim_id=i, bbox=dim["box"], raw=dim["text"],
                                      value_mm=dim["value"], refs=p["pair"], score=p["score"]))
    for k, obs in groups.items():
        vals = {Decimal(str(o["value_mm"])) for o in obs if o["value_mm"] is not None}
        cross = len({o["view"] for o in obs}) > 1
        status = "conflict" if len(vals)>1 else ("missing" if not vals else
                 ("consistent" if cross else "single_view"))
        yield dict(building=public["id"], parameter_key=k if len(k)==4 else None,
                   status=status, observations=obs)


def measure(public, truth, pred, target=None):
    """Evaluate a building. Optional target limits dimension stats, not edge stats."""
    b = public["id"]
    GT, PD, out, extra = {}, {}, [], 0
    for v, sheet in public["views"].items():
        g = truth[v]
        dims = {d["id"]:d for d in sheet["dims"]}
        for i, p in pred[v].items():
            if i in g and g[i]["pair"] is None:
                continue
            if p["key"] and p["pair"]:
                PD[v, i] = p["key"]
            if i not in g and p["pair"] and (not target or target==v):
                extra += 1
        for i, t in g.items():
            if t["pair"] is None:
                continue
            if t["key"]:
                GT[v, i] = t["key"]
            if target and v!=target:
                continue
            d, p = dims.get(i, {}), pred[v].get(i, {})
            chosen = p.get("pair")
            cs = p.get("candidates",[])
            active = p.get("active",[False]*5)
            correct = chosen == t["pair"]
            matchable = any(c["pair"]==t["pair"] for c in cs)
            if correct and not matchable:
                raise AssertionError("Selected a pair absent from candidate set")
            read = equal_mm(d.get("value"), t["value"])
            reason = ("wrong_pair" if chosen else p.get("status", "interval_missing")) if not correct else (
                "missing_value" if d.get("value") is None else ("wrong_value" if not read else "ok"))
            userref = lambda r: " | ".join(r) if r else ""
            out.append(dict(building=b,view=v,dim=i,original=t["original"],type=t["type"],
                truth=userref(t["pair"]), predicted=userref(chosen), truth_mm=t["value"],
                read_mm=d.get("value"),reason=reason, n=1, detected=int(bool(d)),
                covered=int(matchable),accepted=int(bool(chosen)),correct=int(correct),
                ambiguous=int(p.get("status")=="ambiguous"), count=len(cs), empty=int(not cs),
                single=int(len(cs)==1),multi=int(len(cs)>1),
                supported=int(any(c["H"] for c in cs)), reference=int(any(c["support"] for c in cs)),
                end_tp=int(correct and read and t.get("box_ok",True)),
                **{f"use{j+1}":int(a) for j,a in enumerate(active)}))
    G,P = edges(GT),edges(PD)
    nodes = {i for e in G for i in e}
    for row in out:
        row["shared"]=int((row["view"],row["dim"]) in nodes)
    pair = Counter(edge_true=len(G),edge_pred=len(P),edge_tp=len(P&G),
                   edge_exact=sum(all(PD[n]==GT[n] for n in e) for e in P&G),extra=extra)
    return out,pair


def stats(rows, pair=None):
    cols = ("n","detected","covered","accepted","correct","ambiguous","count","empty",
            "single","multi","supported","reference","end_tp","use1","use2","use3","use4","use5")
    a = {k:sum(r[k] for r in rows) for k in cols}
    n=a["n"]
    m = {"N":n, "correct":a["correct"],"micro":ratio(a["correct"],n),
         "coverage":ratio(a["covered"],n), "candidates":ratio(a["count"],n),
         "detect_rate":ratio(a["detected"],n), "conditional":ratio(a["correct"],a["covered"]),
         "accept_precision":ratio(a["correct"],a["accepted"]),
         "rejection":ratio(a["detected"]-a["accepted"]-a["ambiguous"],n)}
    for k in ("empty","single","multi","supported","reference","accepted","ambiguous",
              "use1","use2","use3","use4","use5"):
        m[k+"_rate"]=ratio(a[k],n)
    if pair is not None:
        m.update(pair)
        for prefix,tp,den,num in [("edge",pair["edge_tp"],pair["edge_true"],pair["edge_pred"]),
                                  ("e2e",a["end_tp"],n,a["accepted"]+pair["extra"])]:
            m.update({prefix+"_precision":ratio(tp,num),prefix+"_recall":ratio(tp,den),
                      prefix+"_f1":ratio(2*tp,num+den)})
        m["edge_strict"]=ratio(pair["edge_exact"],pair["edge_true"])
    m.update({"n_"+k:v for k,v in a.items() if k not in ("n","correct")})
    return m


def summarize(rows, edge_counts, detailed=True):
    buildings=defaultdict(list)
    groups=defaultdict(list)
    for r in rows:
        buildings[r["building"]].append(r)
        if detailed:
            groups["view",r["view"]].append(r)
            groups["type",r["type"]].append(r)
    groups["subset","shared"]=[r for r in rows if r["shared"]]
    groups["subset","multi"]=[r for r in rows if r["multi"]]
    agg=stats(rows,edge_counts)
    def macro(rr):
        ids=Counter(r["building"] for r in rr)
        return sum(r["correct"]/ids[r["building"]] for r in rr)/len(ids) if ids else None
    agg.update(buildings=len(buildings),accuracy=macro(rows),
               shared_accuracy=macro(groups["subset","shared"]),multi_accuracy=macro(groups["subset","multi"]))
    breakdown=[dict(group=k,category=v,accuracy=macro(rr),**stats(rr))
               for (k,v),rr in groups.items()]
    if detailed:
        breakdown.extend(dict(group="building",category=b,accuracy=macro(rr),**stats(rr))
                         for b,rr in buildings.items())
    return agg,breakdown
