"""Candidate construction, cross-view support and chain decoding (chapter 3).

Only public observations enter this module. Build once per building and input
condition. Reuse the resulting immutable-by-convention records for ablations.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from math import exp, isfinite
import re

TOL = 1e-9
THETA = 5.0
FEATURES = ("endpoint", "witness", "direction", "length", "semantic")
DIRECTIONS = {
    ("plan", "x"): "longitudinal",
    ("side", "x"): "longitudinal",
    ("plan", "y"): "transverse",
    ("front", "x"): "transverse",
}


def _reading(value):
    """Compare displayed millimetres, not the underlying model floats."""
    try:
        mm = Decimal(str(value))
    except (ValueError, InvalidOperation):
        return None
    return mm if mm.is_finite() and mm > 0 else None


def _axis_label(ref, q):
    if (not q or ref["kind"] != "grid" or ref.get("q") != q
            or not ref.get("label_valid", True) or ref.get("label") is None):
        return None
    label = str(ref["label"]).strip().upper()
    if q == "longitudinal" and re.fullmatch(r"[0-9]+", label):
        return str(int(label))
    if q == "transverse" and re.fullmatch(r"[A-Z]+", label):
        return label
    return None


def _key(building_id, view, axis, left, right):
    q = DIRECTIONS.get((view, axis))
    labels = [_axis_label(ref, q) for ref in (left, right)]
    if None in labels or labels[0] == labels[1]:
        return None
    # E.g. 2 < 10 and Z < AA. May reverse the order observed on the drawing.
    labels.sort(key=lambda a: (len(a), a))
    return [building_id, q, *labels]


def _identity(ref):
    # obj distinguishes e.g. two jambs; kind separates both faces of one door.
    return (ref.get("obj") or ref["id"], ref["kind"])


def _semantic(target, left, right):
    kinds = (left["kind"], right["kind"])
    if not target or target == "unknown":
        return None
    if "unknown" in kinds:
        return 0.5
    same_object = left.get("obj") is not None and left.get("obj") == right.get("obj")
    if target == "grid_distance":
        return float(kinds == ("grid", "grid") and bool(left.get("q"))
                     and left["q"] == right.get("q") and not same_object)
    if target == "clear_width":
        return float(kinds == ("left_face", "right_face") and same_object)
    if target == "clear_height":
        return float(kinds == ("bottom", "top") and same_object)
    if target == "jamb_spacing":
        return float(kinds == ("center", "center") and not same_object)
    if target == "eave_height":
        return float(kinds == ("ground", "eave"))
    if target == "girt_gap":
        return float(kinds[0] in ("ground", "girt") and kinds[1] in ("girt", "eave"))
    return None


def _gap(t, ref):
    return min(max(min(a, b) - t, 0.0, t - max(a, b)) for a, b in ref["spans"])


def _local(building_id, view, sheet, dim, refs, radius):
    """Return one public record, and a possible independently determined anchor."""
    h = sheet.get("h")
    start, end = dim["a"], dim["b"]
    row = {"dim": dim, "candidates": [], "active": [False] * 5}
    if not h or h <= 0 or not isfinite(h):
        row["issue"] = "no_text_scale"
        return row, None
    if not (isfinite(start) and isfinite(end) and start < end):
        row["issue"] = "interval_invalid"
        return row, None
    pools = [[r for r in refs if abs(r["x"] - pos) <= radius * h] for pos in (start, end)]
    m = _reading(dim.get("value"))
    target = dim.get("target")
    anchor = None
    if target == "grid_distance" and m is not None:
        # Count even gridlines with an unreadable ID as competition.
        grids = [[r for r in rs if r["kind"] == "grid"] for rs in pools]
        if len(grids[0]) == len(grids[1]) == 1:
            l, r = grids[0][0], grids[1][0]
            if l["x"] < r["x"] and _identity(l) != _identity(r):
                anchor = _key(building_id, view, dim["axis"], l, r)

    pairs = [(a, b) for a in pools[0] for b in pools[1]
             if a["x"] < b["x"] and _identity(a) != _identity(b)]
    if not pairs:
        return row, None
    # Same mask for all competing pairs. A witness end may be missing.
    wit = dim.get("wit") or (None, None)
    ends = [e for e in (0, 1) if wit[e] is not None and isfinite(wit[e])
            and all(p[e].get("spans") for p in pairs)]
    alpha = sheet.get("alpha")
    use_length = m is not None and alpha is not None and isfinite(alpha) and alpha > 0
    center = dim.get("center")
    for left, right in pairs:
        x1, x2 = left["x"], right["x"]
        fp = exp(-(abs(x1 - start) + abs(x2 - end)) / (2 * h))
        fw = None
        if ends:
            gap = sum(_gap(wit[e], (left, right)[e]) for e in ends) / len(ends)
            fw = exp(-gap / h)
        fa = 1 - (abs(left.get("angle", 0)) + abs(right.get("angle", 0))) / (2 * THETA)
        fl = None
        if use_length:
            fl = exp(-abs(alpha * (x2 - x1) - float(m)) / max(0.05 * float(m), 2 * alpha))
        fs = _semantic(target, left, right)
        row["candidates"].append({
            "pair": [left["id"], right["id"]],
            "link": [_identity(left), _identity(right)],
            "key": _key(building_id, view, dim["axis"], left, right),
            "f": [fp, fw, fa, fl, fs],
            "distance": abs((x1 + x2) / 2 - center) if center is not None else None,
        })
    row["active"] = [f is not None for f in row["candidates"][0]["f"]]
    return row, anchor


def _support(view, value, key, anchors):
    if not key:
        return 0, [], "not_axis_pair"
    refs = [r for r in anchors.get(tuple(key), ()) if r["view"] != view]
    if not refs:
        return 0, refs, "no_other_view"
    mm = _reading(value)
    if mm is None:
        return 0, refs, "missing_value"
    if any(_reading(r["value"]) != mm for r in refs):
        return 0, refs, "reading_conflict"
    return 1, refs, "supported"


def _assign_chains(rows):
    """Link consecutive units by shared tick IDs only. Break at branches."""
    arrivals, departures = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        d = row["dim"]
        if d.get("ticks") and d["a"] < d["b"]:
            start, end = d["ticks"]
            if start is not None:
                departures[d["axis"], start].append(i)
            if end is not None:
                arrivals[d["axis"], end].append(i)
    previous = {}
    for tick in arrivals.keys() & departures.keys():
        if len(arrivals[tick]) == len(departures[tick]) == 1:
            i, j = arrivals[tick][0], departures[tick][0]
            a, b = rows[i]["dim"], rows[j]["dim"]
            if i < j and abs(a["t"] - b["t"]) <= TOL and abs(a["b"] - b["a"]) <= TOL:
                previous[j] = i
    for i, row in enumerate(rows):
        row["chain_id"] = rows[previous[i]]["chain_id"] if i in previous else i


def build(public, radius=2.0):
    """Compile one building's public evidence, independently of all weights."""
    if radius < 0 or not isfinite(radius):
        raise ValueError("radius must be finite and nonnegative")
    prepared, anchors = {}, defaultdict(list)
    for view, sheet in sorted(public["views"].items()):
        by_axis = defaultdict(list)
        for ref in sheet["refs"]:
            if abs(ref.get("angle", 0)) <= THETA and isfinite(ref["x"]):
                by_axis[ref["axis"]].append(ref)
        for refs in by_axis.values():
            refs.sort(key=lambda r: (r["x"], r["kind"], r["id"]))
        records = prepared[view] = {}
        order = lambda d: (d["axis"], d["t"], d["a"], d["b"], d["id"])
        for dim in sorted(sheet["dims"], key=order):
            if dim["id"] in records:
                raise ValueError(f"Duplicate public dimension: {view}/{dim['id']}")
            row, anchor = _local(public["id"], view, sheet, dim, by_axis[dim["axis"]], radius)
            records[dim["id"]] = row
            if anchor:
                anchors[tuple(anchor)].append({"view": view, "id": dim["id"], "value": dim["value"]})
        _assign_chains(list(records.values()))

    # Freeze the support pool *before* scoring. No self-reinforcement or GT lookup.
    for view, records in prepared.items():
        for row in records.values():
            for c in row["candidates"]:
                c["H"], c["support"], c["reason"] = _support(
                    view, row["dim"].get("value"), c["key"], anchors)
    return prepared


def chains(records):
    groups = defaultdict(list)
    for row in records.values():
        groups[row["chain_id"]].append(row)
    for rows in groups.values():
        yield sorted(rows, key=lambda r: r["dim"]["a"])


def _step(old, current, states, penalty, reverse):
    # All transitions cost either zero (null, or a shared identity) or penalty.
    # Pool by shared endpoint to avoid a quadratic transition matrix.
    prev = states[-1]
    floor = max(prev, max(states) - penalty)
    best = {}
    src, dest = (0, 1) if reverse else (1, 0)
    for candidate, v in zip(old, states):
        key = tuple(candidate["link"][src])
        best[key] = max(v, best.get(key, floor))
    return [best.get(tuple(c["link"][dest]), floor) for c in current] + [max(states)]


def decode_chain(options, lam=0.15, beta=0.60):
    """Return optimal state indices per segment (None = null), retaining all ties."""
    if not options:
        return [], 0.0
    local = [[c["U"] for c in row] + [beta] for row in options]
    left = [local[0]]
    for i in range(1, len(options)):
        inc = _step(options[i-1], options[i], left[-1], lam, False)
        left.append([u + v for u, v in zip(local[i], inc)])
    total = max(left[-1])
    # Highest total attainable through each state = best prefix + best suffix.
    suffix = [0.0] * len(local[-1])
    winners = [None] * len(options)
    for i in reversed(range(len(options))):
        winners[i] = [j if j < len(options[i]) else None for j, (a, b)
                      in enumerate(zip(left[i], suffix)) if a + b >= total - TOL]
        if i:
            inc = [u + v for u, v in zip(local[i], suffix)]
            suffix = _step(options[i], options[i-1], inc, lam, True)
    return winners, total


def _score(row, weights, eta, method, drop):
    active = [k for k, ok in enumerate(row["active"])
              if ok and k != drop and (method != "endpoint" or k == 0)]
    den = sum(weights[k] for k in active)
    candidates = []
    for c in row["candidates"]:
        if method == "nearest":
            score = 1 / (1 + c["distance"]) if c["distance"] is not None else 0.0
            corrected = score
        elif den > 0:
            score = sum(weights[k] * c["f"][k] for k in active) / den
            corrected = score + eta * (1 - score) * c["H"]
        else:
            score = corrected = 0.0
        candidates.append({**c, "S": score, "U": corrected, "selected": False})
    return candidates, [i in active and method != "nearest" for i in range(5)]


def predict(prepared, weights=(0.2,) * 5, eta=0.0, lam=0.15, beta=0.60,
            method="score", drop=None):
    """Decode one building. Setting eta=0 preserves all axis keys in the output."""
    if method not in {"score", "nearest", "endpoint"} or drop not in (None, 0, 1, 2, 3, 4):
        raise ValueError("Invalid scoring mode or feature number")
    weights = list(map(float, weights))
    if len(weights) != 5 or any(not isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Five finite positive weights are required")
    if not (0 <= eta <= 1 and 0 <= beta <= 1 and isfinite(lam) and lam >= 0):
        raise ValueError("Invalid scoring parameters")
    if method != "score":
        eta = lam = 0.0
    result = {}
    for view, records in prepared.items():
        out = result[view] = {}
        for seq in chains(records):
            scored = [_score(r, weights, eta, method, drop) for r in seq]
            options = [cs for cs, _ in scored]
            if method == "nearest":
                # Use pixel-distance ties directly, not a tolerance on the score.
                win = []
                chain_score = 0.0
                for cs in options:
                    d = min((c["distance"] for c in cs if c["distance"] is not None), default=None)
                    win.append([i for i, c in enumerate(cs) if c["distance"] is not None
                                and c["distance"] <= d + TOL] or [None])
                    if d is not None:
                        chain_score += 1 / (1 + d)
            else:
                win, chain_score = decode_chain(options, lam, beta)
            for row, (cs, mask), choices in zip(seq, scored, win):
                chosen = None
                if not cs:
                    status = "no_candidate"
                elif method == "nearest" and cs[0]["distance"] is None:
                    status = "missing_text"
                elif method != "nearest" and not any(mask):
                    status = "no_score"
                elif len(choices) != 1:
                    status = "ambiguous"
                elif choices[0] is None:
                    status = "below_beta" if max(c["U"] for c in cs) <= beta + TOL else "chain_conflict"
                else:
                    chosen = cs[choices[0]]
                    chosen["selected"] = True
                    status = "matched"
                out[row["dim"]["id"]] = {
                    "pair": chosen["pair"] if chosen else None,
                    "key": chosen["key"] if chosen else None,
                    "score": chosen["U"] if chosen else None,
                    "status": status, "active": mask, "chain_id": row["chain_id"],
                    "chain_score": chain_score, "candidates": cs,
                    "warning": row.get("issue") or ("missing_value" if row["dim"].get("value") is None else None),
                }
    return result
