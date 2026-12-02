"""Model-grounded annotation sheets layered over existing IFC HLR views.

No new 3D geometry is constructed. Dimension endpoints are member centreline
coordinates in metres; annotations declare mm for dimensions and m for levels.
Output is separate from the clean training views: annotated/*.svg, *.png and
annotations.json. Logical sheet units are SVG points; PNG is rendered at 2x.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

SHEET_SIZE = (1200, 900)
PNG_SIZE = (2400, 1800)
TITLES = {"plan": "屋面结构投影图", "front": "正立面图", "side": "侧立面图"}
FILES = {"plan": "plan", "front": "front_elevation", "side": "side_elevation"}


def _format_mm(value):
    return f"{value * 1000:.3f}".rstrip("0").rstrip(".") if not math.isclose(value * 1000, round(value * 1000), abs_tol=1e-7) else str(round(value * 1000))


def _font():
    from matplotlib.font_manager import FontProperties, findfont
    for local in (Path("C:/Windows/Fonts/simsun.ttc"),
                  Path("/mnt/c/Windows/Fonts/simsun.ttc")):   # 后者用于 WSL
        if local.is_file():
            return FontProperties(fname=str(local))
    # Explicit error is preferable to publishing a drawing with missing glyphs.
    for family in ("Noto Sans CJK SC", "Source Han Sans SC", "SimSun"):
        try:
            return FontProperties(fname=findfont(FontProperties(family=family), fallback_to_default=False))
        except ValueError:
            pass
    raise RuntimeError("Annotated sheets require SimSun or Noto Sans CJK SC font")


def build_sheet(view_data, sample):
    """Return a serializable scene with geometry, labels and their provenance."""
    name = view_data["view"]
    params = sample["params"]
    source = {m["id"]: m for m in sample["members"]}
    projected = view_data["members"]
    if {m["member_id"]: m["ifc_guid"] for m in projected} != {k: m["ifc_guid"] for k, m in source.items()}:
        raise ValueError("IFC view identity differs from annotation metadata")
    all_points = np.array([p for m in projected for edge in m["edges"] for p in edge["points_m"]])
    lo, hi = all_points.min(0), all_points.max(0)
    scale = min(715 / max(hi[0]-lo[0], 1e-6), 430 / max(hi[1]-lo[1], 1e-6))
    sy = scale if name == "plan" else -scale
    center = (lo + hi) / 2
    transform = np.array([[scale, 0, 532.5-scale*center[0]],
                          [0, sy, 425-sy*center[1]], [0, 0, 1]])
    primitives, dimensions, levels, labels = [], [], [], []

    def xy(uv):
        return (transform @ [*uv, 1])[:2].tolist()

    def add_line(points, kind="annotation", width=.55, dashed=False):
        primitives.append(dict(kind="line", points=points, layer=kind, width=width, dashed=dashed))

    def text(point, value, size=13, rotation=0, anchor="center", kind="annotation"):
        primitives.append(dict(kind="text", point=point, text=value, size=size,
                               rotation=rotation, anchor=anchor, layer=kind))

    def tick(x, y):
        add_line([[x-3, y+4], [x+3, y-4]], width=.9)

    def dimension(a, b, offset, axis, source_key):
        pa, pb = xy(a), xy(b)
        value = abs(b[axis]-a[axis])
        if value < 1e-9:
            return
        label = _format_mm(value)
        if axis == 0:
            ya = offset
            add_line([[pa[0], pa[1]+5], [pa[0], ya+8]])
            add_line([[pb[0], pb[1]+5], [pb[0], ya+8]])
            add_line([[pa[0]-7, ya], [pb[0]+7, ya]])
            tick(pa[0], ya); tick(pb[0], ya)
            position = [(pa[0]+pb[0])/2, ya-12]
            text(position, label)
        else:
            xa = offset
            direction = -1 if xa < min(pa[0], pb[0]) else 1
            add_line([[pa[0]+direction*5, pa[1]], [xa+direction*8, pa[1]]])
            add_line([[pb[0]+direction*5, pb[1]], [xa+direction*8, pb[1]]])
            add_line([[xa, pa[1]], [xa, pb[1]]])
            tick(xa, pa[1]); tick(xa, pb[1])
            position = [xa-12, (pa[1]+pb[1])/2]
            text(position, label, rotation=90)
        dimensions.append(dict(id=f"D{len(dimensions)+1:02}", source=source_key,
                               endpoints_view_m=[list(a), list(b)], axis=axis,
                               value_m=value, displayed_text=label, display_unit="mm",
                               text_position_sheet=position))

    # Geometry stays identical to the clean IFC views, only page fit changes.
    for member in projected:
        for edge in member["edges"]:
            if edge["visibility"] == "hidden" and not view_data["hidden_edges_drawn"]:
                continue
            primitives.append(dict(kind="line", points=[xy(p) for p in edge["points_m"]],
                                   layer="geometry", width=.75 if edge["visibility"] == "visible" else .4,
                                   dashed=edge["visibility"] == "hidden", member_id=member["member_id"]))
    corners = np.array([xy(lo), xy(hi)])
    left, top = corners.min(0)
    right, bottom = corners.max(0)

    # Axis positions are derived from main-column centreline coordinates.
    columns = [m for m in source.values() if m["role"] == "main_column"]
    xs = sorted({float(m["start"][0]) for m in columns})
    zs = sorted({float(m["start"][2]) for m in columns})
    if len(xs) < (1 if sample.get("selected_frame_index") is not None else 2) or len(zs) != 2:
        raise ValueError("Annotation v1 expects a regular two-sided portal frame")
    if (sample.get("selected_frame_index") is None and not math.isclose(xs[-1]-xs[0], (params["length_m"] if "length_m" in params else params["bay_spacing"]*params["n_bays"]), abs_tol=1e-7)) or not math.isclose(zs[-1]-zs[0], params["span"], abs_tol=1e-7):
        raise ValueError("Dimension parameters do not match column geometry")
    eave = max(float(m["end"][1]) for m in columns)
    ridge = max(float(p[1]) for m in source.values() if m["role"] == "rafter" for p in (m["start"], m["end"]))
    if not math.isclose(eave, params["eave_height"], abs_tol=1e-7) or not math.isclose(ridge, params["ridge_height"], abs_tol=1e-7):
        raise ValueError("Height parameters do not match member geometry")

    transverse_axes = sample.get("layout", {}).get("transverse_axes_m", zs)
    if sample.get("selected_frame_index") is not None:
        transverse_axes = zs
    horizontal = transverse_axes if name == "front" else xs
    baseline = zs[-1] if name == "plan" else 0
    for i, coord in enumerate(horizontal):
        xx = xy([coord, baseline])[0]
        add_line([[xx, top-18], [xx, bottom+24]], kind="axes", dashed=True, width=.35)
        primitives.append(dict(kind="circle", center=[xx, bottom+30], radius=10, layer="axes"))
        text([xx, bottom+30], chr(65+i) if name == "front" else str(i+1), size=12, kind="axes")
    for i, (a, b) in enumerate(zip(horizontal, horizontal[1:])):
        key = "span" if name == "front" else "bay_spacing"
        if "layout" in sample:
            key = f"transverse_spacing_{i}" if name == "front" and len(horizontal)>2 else "span" if name == "front" else f"bay_spacing_{i}"
        dimension([a, baseline], [b, baseline], bottom+65, 0, key)
    if len(horizontal) > 2:
        dimension([horizontal[0], baseline], [horizontal[-1], baseline], bottom+104, 0, "span" if name == "front" else "total_length")
    if name == "plan":
        dimension([xs[0], zs[0]], [xs[0], zs[-1]], left-48, 1, "span")
        for z, label in zip(transverse_axes, (chr(65+i) for i in range(len(transverse_axes)))):
            yy = xy([xs[0], z])[1]
            add_line([[left-20, yy], [right+15, yy]], kind="axes", dashed=True, width=.35)
            primitives.append(dict(kind="circle", center=[left-25, yy], radius=10, layer="axes"))
            text([left-25, yy], label, size=12, kind="axes")
    else:
        dimension([horizontal[0], 0], [horizontal[0], eave], left-48, 1, "eave_height")
        dimension([horizontal[0], 0], [horizontal[0], ridge], left-90, 1, "ridge_height")
        height_values = {0.0, eave, ridge}
        height_values.update(float(m["start"][1]) for m in source.values() if m["role"] == "wall_girt")
        previous = -float("inf")
        for h in sorted(height_values, reverse=True):
            original_y = xy([horizontal[-1], h])[1]
            yy = max(original_y, previous+30)
            previous = yy
            sx = right+40
            add_line([[right+7, original_y], [sx-10, original_y], [sx, yy]], width=.4)
            add_line([[sx, yy-10], [sx+16, yy-10], [sx+8, yy], [sx, yy-10]], width=.7)
            add_line([[sx, yy], [sx+105, yy]], width=.5)
            value = f"{h:+.3f}"
            text([sx+62, yy-13], value, size=13)
            levels.append(dict(value_m=h, displayed_text=value, display_unit="m",
                               datum="model Y=0", point_view_m=[horizontal[-1], h],
                               text_position_sheet=[sx+62, yy-13]))

    # Label one visible representative of each section/type, not every repeated
    # member. A complete type schedule is emitted below with stable member IDs.
    groups = {}
    for member in sorted(source.values(), key=lambda m: m["id"]):
        if sample.get("structure_mode") == "detailed" and member["role"] not in ("main_column", "rafter", "roof_purlin"):
            continue
        groups.setdefault((member["type"], member["section"]), []).append(member["id"])
    schedule = []
    counters = {}
    for (member_type, section), ids in sorted(groups.items()):
        prefix = {"column": "Z", "rafter": "L", "purlin": "LT"}[member_type]
        counters[prefix] = counters.get(prefix, 0)+1
        code = f"{prefix}{counters[prefix]:02}"
        schedule.append(dict(code=code, type=member_type, section=section, member_ids=ids))
        candidates = []
        for m in projected:
            if m["member_id"] in ids:
                for edge in m["edges"]:
                    if edge["visibility"] == "visible":
                        pp = np.array(edge["points_m"])
                        length = np.linalg.norm(np.diff(pp, axis=0), axis=1).sum()
                        candidates.append((length, m["member_id"], ((pp[0]+pp[-1])/2).tolist()))
        if candidates:
            _, mid, anchor_uv = max(candidates)
            labels.append(dict(code=code, section=section, member_id=mid, anchor_view_m=anchor_uv))
    labels.sort(key=lambda label: xy(label["anchor_view_m"])[0])
    # Dedicated top band prevents callout text from intersecting model/dimensions.
    for i, label in enumerate(labels):
        pos = [220+i*min(260, 700/max(len(labels)-1, 1)), 145]
        anchor = xy(label["anchor_view_m"])
        elbow_y = 180+i*7
        add_line([anchor, [anchor[0], elbow_y], [pos[0], elbow_y], [pos[0], pos[1]+13]], width=.45)
        primitives.append(dict(kind="circle", center=anchor, radius=2, layer="annotation", filled=True))
        text(pos, label["code"]+"  "+label["section"], size=13)
        label["text_position_sheet"] = pos
    # Compact schedule/footer separate from all graphical dimension lanes.
    add_line([[24, 790], [1176, 790]], width=.6)
    for i, entry in enumerate(schedule):
        text([40+i*370, 812], f"{entry['code']}  {entry['section']}  ({len(entry['member_ids'])}件)", size=13, anchor="left", kind="schedule")
    text([40, 840], "尺寸单位：mm；标高：m。尺寸取构件中心线，标高基准为模型地面。", size=12, anchor="left")
    text([40, 861], "构件代号为同类型同截面分组；引线指向可见代表构件。整模型投影，非施工审定图。", size=11, anchor="left")
    text([600, 58], "门式刚架  /  "+TITLES[name], size=23)
    text([600, 89], f"样本 {sample['sample_id']:04d}    等比例投影    轴距与标高由模型自动生成", size=12)
    add_line([[20, 20], [1180, 20], [1180, 880], [20, 880], [20, 20]], width=.8)
    return dict(view=name, sheet_size=list(SHEET_SIZE), image_size_px=list(PNG_SIZE),
                view_to_sheet=transform.tolist(), view_to_pixel=(np.diag([2, 2, 1]) @ transform).tolist(),
                dimensions=dimensions, levels=levels, labels=labels, schedule=schedule,
                primitives=primitives, source_ifc="model.ifc", dimension_reference="member_centrelines")


def render_sheet(sheet, output, font=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Circle
    from matplotlib import rc_context

    font = font or _font()
    width, height = sheet.get("sheet_size", SHEET_SIZE)
    fig = Figure(figsize=(width/72, height/72), dpi=144, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.set_axis_off()
    text_artists = []
    # Axes behind geometry, annotations/text above it.
    order = {"axes": 1, "geometry": 2, "annotation": 3, "schedule": 3}
    for i, primitive in enumerate(sheet["primitives"]):
        z = order[primitive["layer"]]
        if primitive["kind"] == "line":
            p = np.asarray(primitive["points"])
            artist, = ax.plot(p[:, 0], p[:, 1], color="#777" if primitive["layer"] == "axes" else "#222",
                              linewidth=primitive["width"], linestyle=(0, (9, 3, 2, 3)) if primitive["dashed"] else "-", zorder=z)
        elif primitive["kind"] == "circle":
            artist = Circle(primitive["center"], primitive["radius"], facecolor="#222" if primitive.get("filled") else "white",
                            edgecolor="#333", linewidth=.55, zorder=z)
            ax.add_patch(artist)
        else:
            artist = ax.text(*primitive["point"], primitive["text"], fontproperties=font,
                             fontsize=primitive["size"], ha=primitive["anchor"], va="center",
                             rotation=primitive["rotation"], color="#222", zorder=5,
                             bbox=dict(facecolor="white", edgecolor="none", pad=1))
            text_artists.append(artist)
        artist.set_gid(f"{primitive['layer']}-{i:04}")
    canvas.draw()
    # Actual font metrics, not character-count estimates, verify the reserved lanes.
    renderer = canvas.get_renderer()
    boxes = [a.get_window_extent(renderer).expanded(1.01, 1.01) for a in text_artists]
    overlaps = [(text_artists[i].get_text(), text_artists[j].get_text())
                for i in range(len(boxes)) for j in range(i+1, len(boxes)) if boxes[i].overlaps(boxes[j])]
    if overlaps:
        raise ValueError(f"Annotation text collision in {sheet['view']}: {overlaps}")
    if any(b.x0 < 0 or b.y0 < 0 or b.x1 > 2*width or b.y1 > 2*height for b in boxes):
        raise ValueError("Annotation text outside the page")
    base = Path(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    canvas.print_png(str(base.with_suffix(".png")))
    with rc_context({"svg.fonttype": "path"}):
        fig.savefig(base.with_suffix(".svg"), format="svg")
    fig.clear()


def draw_annotated_all(sample_dir, sample, out_dir=None):
    sample_dir = Path(sample_dir)
    output = Path(out_dir) if out_dir else sample_dir / "annotated"
    views = json.loads((sample_dir / "views.json").read_text(encoding="utf-8"))["views"]
    sheets = {name: build_sheet(views[name], sample) for name in FILES}
    for name, sheet in sheets.items():
        render_sheet(sheet, output / FILES[name])
    payload = dict(schema_version="1.0", sample_id=sample["sample_id"], sheets=sheets)
    (output / "annotations.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="existing sample directory with model.ifc and views.json")
    parser.add_argument("--metadata", type=Path, help="defaults to sample parent/metadata.json")
    args = parser.parse_args(argv)
    metadata = json.loads((args.metadata or args.sample.parent / "metadata.json").read_text(encoding="utf-8"))
    sample_id = int(args.sample.name.removeprefix("sample_"))
    sample = next(m for m in metadata if m["sample_id"] == sample_id)
    if sample.get("structure_mode") == "detailed":
        from portal_bim.core.generate_detailed import export_detailed_views
        export_detailed_views(sample, args.sample, True, sample.get("show_hidden", False))
    else:
        draw_annotated_all(args.sample, sample)
    print(f"Annotated sheets written to {args.sample / 'annotated'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
