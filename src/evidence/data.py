"""Read PFSDATAG engineering_compact_v1 in given-elements mode.

The public side uses already grouped drawing primitives plus an independent
inventory of projected physical references. It contains no design dimensions,
design coordinates, source keys, scale or canonical object identifiers.
The evaluator alone joins the source records to the design reference bank.
"""
from __future__ import annotations

import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import median

VIEWS = {"plan": "plan.png", "side": "side_elevation.png", "front": "front_elevation.png"}
TOL = 1e-6  # metres


def _near(a, b):
    return isclose(a, b, abs_tol=TOL, rel_tol=0.0)


def _box(text, sx, sy):
    """Same sheet-space bounds as Sheet.text_box, then PNG coordinates."""
    size = text["size"]
    rows = text["text"].split("\n")
    w = max(sum(size * (0.98 if ord(c) > 127 else 0.54) for c in row) for row in rows) + 3
    h = size * 1.2 * len(rows) + 2
    if text.get("rotation") == 90:
        w, h = h, w
    x, y = text["point"]
    left = x - {"left": 0, "center": 0.5, "right": 1}[text.get("anchor", "center")] * w
    return [left * sx, (y - h / 2) * sy, (left + w) * sx, (y + h / 2) * sy]


def _dim_groups(sheet):
    """Recover the exporter's dimension() bundles, including optional leaders.

    This is a reader for grouped vector elements. It deliberately does not
    infer the measuring objects from membership in a vector bundle.
    """
    items = [p for p in sheet["primitives"] if p.get("layer") == "annotation"]
    for i, el in enumerate(items):
        if el["kind"] != "text" or i < 5:
            continue
        # Two witnesses, dimension line, two ticks, optional leader, text.
        j = i - 1 if items[i - 1].get("width") == 0.28 else i
        if j < 5:
            continue
        lines = items[j - 5:j]
        if [p.get("width") for p in lines] != [0.32, 0.32, 0.4, 0.8, 0.8]:
            continue
        yield el, lines


def _segment(el, lines, sx, sy, height):
    def xy(point):
        return (point[0] * sx, height - 1 - point[1] * sy)
    start, end = lines[2]["points"]
    axis = 0 if abs(end[0] - start[0]) > abs(end[1] - start[1]) else 1
    direction = "xy"[axis]
    t = xy(start)[1 - axis]
    ends = []
    for tick, wit in zip(lines[3:5], lines[:2]):
        a, b = tick["points"]
        s = xy([(a[0]+b[0])/2, (a[1]+b[1])/2])[axis]
        # Exporter draws from the object side, ending 5 pt beyond the line.
        witness = xy(wit["points"][0])[1-axis]
        ends.append((s, witness))
    ends.sort()
    box = _box(el, sx, sy)
    center = (box[axis] + box[axis + 2]) / 2
    if axis:
        center = height - 1 - center
    try:
        value = float(el["text"])
    except ValueError:
        value = None
    return {
        "axis": direction, "a": ends[0][0], "b": ends[1][0], "t": t,
        "ticks": [f"{direction}:{t:.5f}:{s:.5f}" for s, _ in ends],
        "wit": [w for _, w in ends], "box": box, "text": el["text"],
        "value": value, "center": center,
    }


def _bank(sheet, model, view, rng):
    """Enumerate all references before looking at any dimension record."""
    m = sheet["view_to_pixel"]
    w, height = sheet["image_size_px"]
    sx, sy = w / sheet["sheet_size"][0], height / sheet["sheet_size"][1]
    if abs(m[0][1]) > TOL or abs(m[1][0]) > TOL:
        raise ValueError("Only orthogonal engineering_compact_v1 views are supported")

    def px(a, x):
        coord = x * m[a][a] + m[a][2]
        return coord if a == 0 else height - 1 - coord

    members, layout = model["members"], model["layout"]
    cols = [x for x in members if x["role"] == "main_column"]
    xs = sorted(layout.get("frame_positions_m") or {x["start"][0] for x in cols})
    zs = sorted(layout.get("transverse_axes_m") or {x["start"][2] for x in cols})
    eave = model["params"]["eave_height"]
    bank = []
    objects = {}

    def add(axis, pos, kind, obj, ranges, *, label=None, q=None, canonical=None):
        a = "xy".index(axis)
        ref = {
            "obj": objects.setdefault(obj, f"o{rng.getrandbits(64):016x}"),
            "kind": kind, "axis": axis, "x": px(a, pos), "angle": 0.0,
            "label": label, "q": q, "spans": ranges,
        }
        bank.append((ref, pos, obj, canonical))

    def axes(axis, values, direction):
        axis_primitives = [p for p in sheet["primitives"] if p.get("layer") == "axes"]
        def coord(point):
            x, y = point[0]*sx, height-1-point[1]*sy
            return (x, y) if axis == "x" else (y, x)
        for i, pos in enumerate(values):
            s = px("xy".index(axis), pos)
            canonical = str(i + 1) if direction == "longitudinal" else chr(65 + i)
            labels, ranges = set(), []
            for p in axis_primitives:
                if p["kind"] == "text" and abs(coord(p["point"])[0] - s) < 0.1:
                    labels.add(p["text"])
                elif p["kind"] == "line":
                    line = [coord(x) for x in p["points"]]
                    if all(abs(u - s) < 0.1 for u, _ in line):
                        ranges.append(sorted([line[0][1], line[-1][1]]))
            label = next(iter(labels)) if len(labels) == 1 else None
            add(axis, pos, "grid", f"{direction}:{canonical}", ranges, label=label,
                q=direction, canonical=canonical)

    if view in ("plan", "side"):
        axes("x", xs, "longitudinal")
    if view in ("plan", "front"):
        axes("y" if view == "plan" else "x", zs, "transverse")

    def span(a, lo, hi):
        return sorted([px(a, lo), px(a, hi)])

    if view == "front":
        for item in members:
            if item["role"] not in ("door_jamb", "gable_post"):
                continue
            if not (item.get("wall") == "front" or item.get("frame_index") == 0):
                continue
            pos = item["start"][2]
            # Co-located grid and post references are canonicalized as a grid.
            if not any(_near(pos, z) for z in zs):
                add("x", pos, "center", item["id"],
                    [span(1, item["start"][1], item["end"][1])])
        for door in layout.get("doors", []):
            if door["wall"] != "front" or "clear_width_m" not in door or "clear_height_m" not in door:
                continue
            center = door["center_m"]
            half = door["clear_width_m"] / 2
            top = door["clear_height_m"]
            left, right = center - half, center + half
            for kind, pos in (("left_face", left), ("right_face", right)):
                add("x", pos, kind, door["id"], [span(1, 0, top)])
            for kind, pos in (("bottom", 0), ("top", top)):
                add("y", pos, kind, door["id"], [span(0, left, right)])

    if view in ("front", "side"):
        girt_role = "gable_girt" if view == "front" else "wall_girt"
        width = zs if view == "front" else xs
        main_span = [span(0, width[0], width[-1])]
        add("y", 0, "ground", f"{view}:ground", main_span)
        add("y", eave, "eave", f"{view}:eave", main_span)
        rows = {}
        for item in members:
            if item["role"] != girt_role:
                continue
            if view == "front" and item.get("wall") != "front" and not item["id"].startswith("G00_"):
                continue
            pos = item["start"][1]
            if 0 < pos < eave - TOL:
                i = 2 if view == "front" else 0
                segment = span(0, item["start"][i], item["end"][i])
                rows.setdefault(round(pos, 8), set()).add(tuple(segment))
        for j, (pos, segments) in enumerate(sorted(rows.items())):
            add("y", pos, "girt", f"{view}:girt:{j}", [list(s) for s in sorted(segments)])

    rng.shuffle(bank)
    for i, (r, *_) in enumerate(bank):
        r["id"] = f"r{i:03}"
    return bank

def _target(dim, refs, view, h):
    """Infer the target from drawing zones, never from source or member IDs."""
    if view == "plan" or (view == "side" and dim["axis"] == "x"):
        return "grid_distance"
    grids = [r["x"] for r in refs if r["kind"] == "grid" and r["axis"] == "x"]
    if dim["axis"] == "y":
        if view == "front" and min(grids) < dim["t"] < max(grids):
            in_opening = any(
                r["kind"] == "top" and
                any(a - h <= dim["t"] <= b + h for a, b in r["spans"])
                for r in refs
            )
            return "clear_height" if in_opening else "unknown"
        levels = {r["kind"]: r["x"] for r in refs if r["kind"] in ("ground", "eave")}
        if abs(dim["a"] - levels["ground"]) <= h and abs(dim["b"] - levels["eave"]) <= h:
            return "eave_height"
        return "girt_gap"

    ground = next(r["x"] for r in refs if r["kind"] == "ground")
    if dim["t"] > ground:
        return "clear_width" if any(
            r["kind"] == "left_face" and abs(dim["a"] - r["x"]) < h for r in refs
        ) else "unknown"
    # The lower front annotation row may mix axis-to-axis, post-to-post
    # and mixed measurements. Classify by nearby reference categories.
    ends = []
    for x in (dim["a"], dim["b"]):
        kinds = {r["kind"] for r in refs
                 if r["kind"] in ("grid", "center") and abs(r["x"] - x) <= 0.25 * h}
        ends.append(kinds)
    if all(k == {"grid"} for k in ends):
        return "grid_distance"
    if all(k == {"center"} for k in ends):
        return "jamb_spacing"
    return "unknown"


def _truth(record, dim, bank, building, sheet):
    source = record["source"]
    if source.endswith(("_clear_width", "_clear_height")):
        door, suffix = source.rsplit("_clear_", 1)
        category = "clear_" + suffix
        kinds = {"left_face", "right_face"} if suffix == "width" else {"bottom", "top"}
        candidates = [entry for entry in bank if entry[2] == door]
    else:
        category = source.rsplit("_", 1)[0] if source.rsplit("_", 1)[-1].isdigit() else source
        candidates = bank
        if category in ("bay_spacing", "total_length", "transverse_spacing", "span"):
            kinds = {"grid"}
        elif category == "front_post_spacing":
            kinds = {"grid", "center"}
        elif category in ("eave_height", "girt_level_gap"):
            kinds = {"ground", "girt", "eave"}
        else:
            kinds = set()

    axis = record["axis"]
    if dim["axis"] != "xy"[axis]:
        raise ValueError(f"Direction mismatch for {record['id']}")
    endpoints = [p[axis] for p in record["endpoints_view_m"]]
    matches = []
    for value in endpoints:
        hits = [entry for entry in candidates if entry[0]["axis"] == dim["axis"]
                and entry[0]["kind"] in kinds and _near(entry[1], value)]
        if len(hits) == 1:
            matches.append(hits[0])
    pair = key = None
    if len(matches) == 2 and matches[0][0]["id"] != matches[1][0]["id"]:
        matches.sort(key=lambda e: e[0]["x"])
        pair = [e[0]["id"] for e in matches]
        # Normalize by structural order independently of sheet projection.
        if all(e[0]["kind"] == "grid" for e in matches):
            ordered = sorted(matches, key=lambda e: e[1])
            key = [building, ordered[0][0]["q"], ordered[0][3], ordered[1][3]]
    # Check the interval came from the right vector bundle, independently
    # of the selected canonical basis identities.
    transform = sheet["view_to_pixel"][axis]
    projected = [transform[axis] * x + transform[2] for x in endpoints]
    if axis == 1:
        projected = [sheet["image_size_px"][1] - 1 - p for p in projected]
    if max(abs(x - y) for x, y in zip(sorted(projected), [dim["a"], dim["b"]])) > 0.1:
        raise ValueError(f"Wrong dimension bundle or projection: {record['id']}")
    return {
        "original": record["id"], "type": category, "pair": pair, "key": key,
        "value": float(record["displayed_text"]), "box": list(dim["box"]),
        "a": dim["a"], "b": dim["b"], "t": dim["t"], "axis": dim["axis"],
    }


def _view(sheet, model, view, building):
    w, height = sheet["image_size_px"]
    sx, sy = w / sheet["sheet_size"][0], height / sheet["sheet_size"][1]
    rng = Random(f"{building}.{view}.elements")
    bank = _bank(sheet, model, view, rng)
    refs = [entry[0] for entry in bank]
    groups = list(_dim_groups(sheet))
    if len(groups) != len(sheet["dimensions"]):
        raise ValueError(f"{building}.{view}: malformed dimension bundles "
                         f"({len(groups)} found, {len(sheet['dimensions'])} declared)")
    if not groups:
        raise ValueError(f"{building}.{view}: no dimension primitives")
    annotations = {(tuple(d["text_position_sheet"]), d["displayed_text"]): d
                   for d in sheet["dimensions"]}
    if len(annotations) != len(groups):
        raise ValueError(f"{building}.{view}: duplicate dimension anchors")
    rng.shuffle(groups)
    dims, truth = [], {}
    heights = []
    for i, (el, lines) in enumerate(groups):
        dim = _segment(el, lines, sx, sy, height)
        dim["id"] = f"d{i:03}"
        dims.append(dim)
        x0, y0, x1, y1 = dim["box"]
        heights.append(min(x1 - x0, y1 - y0))
        d = annotations.pop((tuple(el["point"]), el["text"]))
        truth[dim["id"]] = _truth(d, dim, bank, building, sheet)
    h = median(heights)
    for d in dims:
        d["target"] = _target(d, refs, view, h)
    refmap = {r["id"]: f"{obj}:{r['kind']}" for r, _, obj, _ in bank}
    return {"w": w, "height": height, "h": h, "alpha": None, "refs": refs, "dims": dims}, truth, refmap


def load_sample(folder: Path):
    """Return independent JSON-ready (given_elements, evaluator_labels)."""
    folder = Path(folder)
    ann = json.loads((folder / "engineering" / "annotations.json").read_bytes())
    if ann.get("style") != "engineering_compact_v1":
        raise ValueError(f"Unsupported drawing style: {ann.get('style')}")
    model = json.loads((folder / "detail_model.json").read_bytes())
    building = folder.name
    if str(ann["sample_id"]) != str(model["sample_id"]):
        raise ValueError(f"{building}: annotation/model identity mismatch")
    views, truth = {}, {"_refs": {}}
    for name in VIEWS:
        sheet = ann["sheets"][name]
        views[name], truth[name], truth["_refs"][name] = _view(sheet, model, name, building)
    return {"id": building, "views": views}, truth
