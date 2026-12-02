# -*- coding: utf-8 -*-
"""专业制图风格的工程标注图（做法参照 GB/T 50001 房屋建筑制图统一标准）。

与 ``draw_annotations.build_sheet`` 的差别：

* **幅面**：1200×849 单位 = A3 横放（420×297 mm），1 单位 = 0.35 mm，
  因此 1:75 这类比例在按 A3 打印时是真实的。原版 1200×900 是 4:3，比例无法成立。
* **线宽组**：按 GB 线宽组取 粗实线 b=0.7 mm（构件可见轮廓）、中虚线 0.5b、
  细实线 0.25b（尺寸线、轴线、引出线）。
* **字高**：按 GB 字高系列 3.5 / 5 / 10 mm（尺寸与标注 3.5、比例 5、图名 10）。
* **标注紧凑**：引出标注只写构件代号（规格进材料表），按锚点就近排列，引线短；
  尺寸链、标高列、引出线都贴近图形。
* 尺寸链分两层（细部→总尺寸），尺寸数字写在尺寸线上方中部；
  轴号圆圈贯通全高并上下两端成对；标高符号按 GB 等腰三角形 + 水平线画法。
* 材料表是带框线的正式表格；构件代号用国内常用代号（GJZ/GJL/LT/QL/SQZ…）。
* 不输出生成过程元信息与免责声明。

输出的 primitive schema 与 ``draw_annotations`` 一致，可直接用 ``render_sheet`` 渲染。
"""
import math
from pathlib import Path

import numpy as np

SHEET_SIZE = (1200, 849)                         # A3 横放，比例 420:297
PNG_SIZE = (2400, 1698)
MM_PER_UNIT = 420 / 1200.0                       # 1 单位 = 0.35 mm
STANDARD_SCALES = (20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300)
TITLES = {"plan": "屋面结构投影图", "front": "正立面图", "side": "侧立面图"}
FILES = {"plan": "plan", "front": "front_elevation", "side": "side_elevation"}


def _mm(value):
    """GB 字高（mm）换算为图纸单位。"""
    return value / MM_PER_UNIT


# GB 线宽组 b = 0.7 mm；粗实线 b、中虚线 0.5b、细实线 0.25b
WIDTH = dict(border=_mm(.7), member=_mm(.7), hidden=_mm(.35),
             dimension=_mm(.175), axis=_mm(.175), leader=_mm(.175),
             title_rule=_mm(.7), table=_mm(.35))
# GB 字高系列
FONT = dict(title=_mm(10), subtitle=_mm(5), cell=_mm(3.5), anno=_mm(3.5), axis=_mm(3.5))

ROLE_CODES = {
    "main_column": ("GJZ", "刚架柱"),
    "rafter": ("GJL", "刚架梁"),
    "roof_purlin": ("LT", "檩条"),
    "wall_girt": ("QL", "墙梁"),
    "gable_girt": ("SQQL", "山墙墙梁"),
    "gable_post": ("SQZ", "山墙柱"),
    "door_jamb": ("MKZ", "门框柱"),
    "door_header": ("ML", "门楣"),
    "wall_brace": ("ZC", "柱间支撑"),
    "roof_brace": ("WC", "屋面支撑"),
    "eave_strut": ("XL", "檐口系杆"),
    "ridge_strut": ("XJ", "脊系杆"),
    "fly_brace": ("YC", "隅撑"),
}
CONNECTION_NAMES = {"plate": "连接板", "fastener": "紧固件"}

# 版面分区（图纸单位）
BORDER = (16, 16, 1184, 833)
DRAW = dict(x0=40, x1=1180, y0=80, y1=676)
TABLE = dict(x0=30, x1=346, header_y=682.0, cols=(26, 44, 62, 150, 34))
NOTE = dict(x=30, y=0)         # y 由材料表实际底边推算
TITLE_TEXT = dict(center=1007, name_y=706, scale_y=744, unit_y=770)
CALLOUT_OFFSET = 76.0          # 引出文字带距模型顶边
AXIS_OFFSET = 102.0            # 上端轴号圆圈距模型顶边


def _fmt_mm(value):
    scaled = value * 1000
    if math.isclose(scaled, round(scaled), abs_tol=1e-7):
        return str(round(scaled))
    return f"{scaled:.3f}".rstrip("0").rstrip(".")


def pick_scale(width_m, height_m, usable_w, usable_h):
    """按标准比例系列选一个够用的比例，返回 (S, 每米对应的图上单位数)。"""
    for scale in STANDARD_SCALES:
        units_per_m = (1000 / scale) / MM_PER_UNIT
        if width_m * units_per_m <= usable_w and height_m * units_per_m <= usable_h:
            return scale, units_per_m
    raise ValueError("视图尺寸超出图纸可用范围，需要更大的幅面")


def build_professional_sheet(view_data, sample):
    name = view_data["view"]
    params = sample["params"]
    source = {m["id"]: m for m in sample["members"]}
    projected = view_data["members"]
    if {m["member_id"]: m["ifc_guid"] for m in projected} != {k: m["ifc_guid"] for k, m in source.items()}:
        raise ValueError("IFC view identity differs from annotation metadata")

    all_points = np.array([p for m in projected for edge in m["edges"] for p in edge["points_m"]])
    lo, hi = all_points.min(0), all_points.max(0)
    size = np.maximum(hi - lo, 1e-6)
    usable_w = (DRAW["x1"] - DRAW["x0"]) - 210      # 左右各留尺寸链/标高列
    usable_h = (DRAW["y1"] - DRAW["y0"]) - 120      # 下方尺寸链
    scale_ratio, scale = pick_scale(size[0], size[1], usable_w, usable_h)

    sy = scale if name == "plan" else -scale
    center = (lo + hi) / 2
    cx = (DRAW["x0"] + DRAW["x1"]) / 2
    cy = (DRAW["y0"] + DRAW["y1"]) / 2
    transform = np.array([[scale, 0, cx - scale * center[0]],
                          [0, sy, cy - sy * center[1]], [0, 0, 1]])
    primitives, dimensions, levels, labels = [], [], [], []

    def xy(uv):
        return (transform @ [*uv, 1])[:2].tolist()

    def add_line(points, kind="annotation", width=None, dashed=False):
        primitives.append(dict(kind="line", points=points, layer=kind,
                               width=WIDTH["dimension"] if width is None else width, dashed=dashed))

    def text(point, value, size=None, rotation=0, anchor="center", kind="annotation"):
        primitives.append(dict(kind="text", point=point, text=value,
                               size=FONT["anno"] if size is None else size,
                               rotation=rotation, anchor=anchor, layer=kind))

    def tick(x, y):
        """GB 尺寸起止符号：45° 中粗斜短线。"""
        add_line([[x - 3.0, y + 3.8], [x + 3.0, y - 3.8]], width=WIDTH["hidden"])

    def dimension(a, b, offset, axis, source_key):
        pa, pb = xy(a), xy(b)
        value = abs(b[axis] - a[axis])
        if value < 1e-9:
            return
        label = _fmt_mm(value)
        if axis == 0:
            ya = offset
            add_line([[pa[0], pa[1] + 4], [pa[0], ya + 6]])
            add_line([[pb[0], pb[1] + 4], [pb[0], ya + 6]])
            add_line([[pa[0] - 6, ya], [pb[0] + 6, ya]])
            tick(pa[0], ya); tick(pb[0], ya)
            position = [(pa[0] + pb[0]) / 2, ya - 10]
            text(position, label)
        else:
            xa = offset
            sign = -1 if xa < min(pa[0], pb[0]) else 1
            add_line([[pa[0] + sign * 4, pa[1]], [xa + sign * 6, pa[1]]])
            add_line([[pb[0] + sign * 4, pb[1]], [xa + sign * 6, pb[1]]])
            add_line([[xa, pa[1]], [xa, pb[1]]])
            tick(xa, pa[1]); tick(xa, pb[1])
            position = [xa - 10, (pa[1] + pb[1]) / 2]
            text(position, label, rotation=90)
        dimensions.append(dict(id=f"D{len(dimensions)+1:02}", source=source_key,
                               endpoints_view_m=[list(a), list(b)], axis=axis,
                               value_m=value, displayed_text=label, display_unit="mm",
                               text_position_sheet=position))

    for member in projected:
        for edge in member["edges"]:
            if edge["visibility"] == "hidden" and not view_data["hidden_edges_drawn"]:
                continue
            visible = edge["visibility"] == "visible"
            primitives.append(dict(kind="line", points=[xy(p) for p in edge["points_m"]],
                                   layer="geometry",
                                   width=WIDTH["member"] if visible else WIDTH["hidden"],
                                   dashed=not visible, member_id=member["member_id"]))
    corners = np.array([xy(lo), xy(hi)])
    left, top = corners.min(0)
    right, bottom = corners.max(0)

    columns = [m for m in source.values() if m["role"] == "main_column"]
    xs = sorted({float(m["start"][0]) for m in columns})
    zs = sorted({float(m["start"][2]) for m in columns})
    if len(xs) < (1 if sample.get("selected_frame_index") is not None else 2) or len(zs) != 2:
        raise ValueError("专业图纸目前只支持规则的双侧门式刚架")
    eave = max(float(m["end"][1]) for m in columns)
    ridge = max(float(p[1]) for m in source.values() if m["role"] == "rafter"
                for p in (m["start"], m["end"]))
    if not math.isclose(eave, params["eave_height"], abs_tol=1e-7) or \
       not math.isclose(ridge, params["ridge_height"], abs_tol=1e-7):
        raise ValueError("Height parameters do not match member geometry")

    transverse_axes = sample.get("layout", {}).get("transverse_axes_m", zs)
    if sample.get("selected_frame_index") is not None:
        transverse_axes = zs
    horizontal = transverse_axes if name == "front" else xs
    baseline = zs[-1] if name == "plan" else 0

    # 轴线：细点划线贯通全高，上下两端成对画轴号圆圈（GB 圆直径 8–10 mm）。
    # 上端轴号放在引出文字带之上，引线才不会穿过轴号圆圈。
    axis_top = max(min(bottom, top) - AXIS_OFFSET, BORDER[1] + 26)
    axis_bottom = bottom + 34
    axis_radius = _mm(4)
    for i, coord in enumerate(horizontal):
        xx = xy([coord, baseline])[0]
        add_line([[xx, axis_top], [xx, axis_bottom]], kind="axes", dashed=True, width=WIDTH["axis"])
        for yy in (axis_top, axis_bottom):
            primitives.append(dict(kind="circle", center=[xx, yy], radius=axis_radius, layer="axes"))
            text([xx, yy], chr(65 + i) if name == "front" else str(i + 1), size=FONT["axis"], kind="axes")

    # 底部两道尺寸链：细部（轴距/柱距）在内，总尺寸在外，间距收紧到 30。
    lane1, lane2 = axis_bottom + 30, axis_bottom + 58
    for i, (a, b) in enumerate(zip(horizontal, horizontal[1:])):
        key = "span" if name == "front" else "bay_spacing"
        if "layout" in sample:
            key = (f"transverse_spacing_{i}" if name == "front" and len(horizontal) > 2
                   else "span" if name == "front" else f"bay_spacing_{i}")
        dimension([a, baseline], [b, baseline], lane1, 0, key)
    if len(horizontal) > 2:
        dimension([horizontal[0], baseline], [horizontal[-1], baseline], lane2, 0,
                  "span" if name == "front" else "total_length")

    if name == "plan":
        dimension([xs[0], zs[0]], [xs[0], zs[-1]], left - 40, 1, "span")
        for z, label in zip(transverse_axes, (chr(65 + i) for i in range(len(transverse_axes)))):
            yy = xy([xs[0], z])[1]
            add_line([[left - 16, yy], [right + 14, yy]], kind="axes", dashed=True, width=WIDTH["axis"])
            primitives.append(dict(kind="circle", center=[left - 21, yy], radius=axis_radius, layer="axes"))
            text([left - 21, yy], label, size=FONT["axis"], kind="axes")
    else:
        heights = {0.0, eave, ridge}
        heights.update(float(m["start"][1]) for m in source.values() if m["role"] == "wall_girt")
        ordered = sorted(heights)
        for a, b in zip(ordered, ordered[1:]):
            if b - a > 1e-6:
                dimension([horizontal[0], a], [horizontal[0], b], left - 30, 1, f"level_gap_{a:g}")
        dimension([horizontal[0], 0], [horizontal[0], eave], left - 62, 1, "eave_height")
        if not math.isclose(ridge, eave, abs_tol=1e-9):
            dimension([horizontal[0], 0], [horizontal[0], ridge], left - 94, 1, "ridge_height")

        # 右侧标高列：GB 等腰三角形 + 水平线，数值写线上方，纵向对齐。
        column_x = right + 20
        previous = -float("inf")
        for h in sorted(heights, reverse=True):
            original_y = xy([horizontal[-1], h])[1]
            yy = max(original_y, previous + 19)
            previous = yy
            # 折线：构件真实标高 → 竖转到符号所在行 → 接入符号，保证三者连成一体
            elbow_x = column_x - 20
            add_line([[right + 6, original_y], [elbow_x, original_y], [elbow_x, yy], [column_x, yy]],
                     width=WIDTH["leader"])
            add_line([[column_x, yy - 7], [column_x + 11, yy - 7], [column_x + 5.5, yy], [column_x, yy - 7]],
                     width=WIDTH["dimension"])
            add_line([[column_x, yy - 7], [column_x + 58, yy - 7]], width=WIDTH["dimension"])
            value = f"{h:+.3f}"
            text([column_x + 29, yy - 15], value)
            levels.append(dict(value_m=h, displayed_text=value, display_unit="m",
                               datum="model Y=0", point_view_m=[horizontal[-1], h],
                               text_position_sheet=[column_x + 29, yy - 15]))

    # 材料表：一个构件类型一行；同类型多截面时给代号加序号。
    grouped = {}
    for member in sorted(source.values(), key=lambda m: m["id"]):
        if member["role"] in ROLE_CODES:
            grouped.setdefault((member["role"], member["section"]), []).append(member["id"])
    by_role = {}
    for (role, section) in grouped:
        by_role.setdefault(role, []).append(section)
    structural, others = [], {}
    for (role, section), ids in sorted(grouped.items(), key=lambda kv: (ROLE_CODES[kv[0][0]][0], kv[0][1])):
        code, title = ROLE_CODES[role]
        if len(by_role[role]) > 1:
            code = f"{code}{sorted(by_role[role]).index(section) + 1}"
        structural.append(dict(code=code, name=title, section=section, count=len(ids),
                               role=role, member_ids=ids))
    for member in source.values():
        if member["role"] not in ROLE_CODES:
            key = (member["type"], member["section"])
            others[key] = others.get(key, 0) + 1

    schedule = [dict(code=row["code"], type=row["role"], section=row["section"],
                     name=row["name"], member_ids=row["member_ids"]) for row in structural]

    # 引出标注：只写代号（规格在材料表）。每个构件挑一个可见代表，选取时兼顾
    # "位置高"（引线短）与"锚点分散"（引线不扎堆），再按锚点 x 就近排列文字。
    low = int(FONT["anno"] * .3)
    chosen_x = []
    for row in structural:
        ids = set(row["member_ids"])
        candidates = []
        for m in projected:
            if m["member_id"] not in ids:
                continue
            for edge in m["edges"]:
                if edge["visibility"] != "visible":
                    continue
                pp = np.array([xy(p) for p in edge["points_m"]])
                length = float(np.linalg.norm(np.diff(pp, axis=0), axis=1).sum())
                anchor = (pp[0] + pp[-1]) / 2
                candidates.append((anchor[1], -length, anchor.tolist()))
        if not candidates:
            continue
        candidates.sort()
        pool = [c for c in candidates if c[0] <= candidates[0][0] + 45]

        def spread(candidate):
            return min((abs(candidate[2][0] - x) for x in chosen_x), default=1e9)

        pick = max(pool, key=lambda c: (round(spread(c), 1), -c[0]))
        chosen_x.append(pick[2][0])
        labels.append(dict(code=row["code"], section=row["section"], name=row["name"],
                           anchor_sheet=pick[2]))
    labels.sort(key=lambda item: item["anchor_sheet"][0])

    band_y = max(top - CALLOUT_OFFSET, BORDER[1] + 6)
    gap = 16.0
    cursor = None
    for label in labels:
        width = sum(FONT["anno"] * (1.0 if ord(ch) > 0x2E80 else 0.56) for ch in label["code"])
        ideal = label["anchor_sheet"][0] - width / 2
        slot = ideal if cursor is None else max(ideal, cursor)
        slot = min(slot, DRAW["x1"] - width)
        cursor = slot + width + gap
        center_x = slot + width / 2
        anchor = label["anchor_sheet"]
        elbow = band_y + 10
        add_line([anchor, [anchor[0], elbow], [center_x, elbow], [center_x, band_y + 6]],
                 width=WIDTH["leader"])
        primitives.append(dict(kind="circle", center=anchor, radius=1.6,
                               layer="annotation", filled=True))
        text([center_x, band_y], label["code"], size=FONT["anno"])
        label["text_position_sheet"] = [center_x, band_y]

    # 材料表：带框线的正式表格。构件类型较多时分两栏并排，避免行高压到字。
    cols, row_h, header_y = TABLE["cols"], 12.0, TABLE["header_y"]
    per_block = 7
    blocks = ((TABLE["x0"], structural[:per_block], 1),
              (TABLE["x1"] + 14, structural[per_block:], per_block + 1))
    for x0, rows, start in blocks:
        if not rows:
            continue
        edges_x = [x0]
        for width in cols:
            edges_x.append(edges_x[-1] + width)
        bottom_y = header_y + row_h * (len(rows) + 1)
        for i in range(len(rows) + 2):
            y = header_y + row_h * i
            add_line([[edges_x[0], y], [edges_x[-1], y]], width=WIDTH["table"])
        for x in edges_x:
            add_line([[x, header_y], [x, bottom_y]], width=WIDTH["table"])
        for index, header in enumerate(("序号", "代号", "名称", "规格", "数量")):
            text([(edges_x[index] + edges_x[index + 1]) / 2, header_y + row_h / 2], header,
                 size=FONT["cell"])
        for i, row in enumerate(rows):
            y = header_y + row_h * (i + 1) + row_h / 2
            cells = (str(start + i), row["code"], row["name"], row["section"], str(row["count"]))
            for index, value in enumerate(cells):
                text([(edges_x[index] + edges_x[index + 1]) / 2, y], value, size=FONT["cell"])
    note = "、".join(f"{CONNECTION_NAMES.get(t, t)} {s} {n} 件"
                    for (t, s), n in sorted(others.items()))
    note_y = header_y + row_h * (min(len(structural), per_block) + 1) + 16
    text([NOTE["x"], note_y], f"注：{note}。", size=FONT["cell"], anchor="left")

    # 图纸信息：右下角用小字标注视图类型、比例与单位，不画带框线的标题栏。
    info = TITLE_TEXT
    text([info["center"], info["name_y"]], TITLES[name], size=FONT["title"])
    text([info["center"], info["scale_y"]], f"比例  1:{scale_ratio}", size=FONT["subtitle"])
    text([info["center"], info["unit_y"]], "单位：mm（标高 m）", size=FONT["cell"])

    add_line([[BORDER[0], BORDER[1]], [BORDER[2], BORDER[1]], [BORDER[2], BORDER[3]],
              [BORDER[0], BORDER[3]], [BORDER[0], BORDER[1]]], width=WIDTH["border"])

    for primitive in primitives:
        if primitive["kind"] != "text":
            continue
        x, y = primitive["point"]
        if not (0 < x < SHEET_SIZE[0] and 0 < y < SHEET_SIZE[1]):
            raise ValueError(f"{name} 图纸文字越界：{primitive['text']!r} 位于 ({x:.1f}, {y:.1f})")
    return dict(view=name, sheet_size=list(SHEET_SIZE), image_size_px=list(PNG_SIZE),
                view_to_sheet=transform.tolist(),
                view_to_pixel=(np.diag([2, 2, 1]) @ transform).tolist(),
                dimensions=dimensions, levels=levels, labels=labels, schedule=schedule,
                primitives=primitives, source_ifc="model.ifc",
                dimension_reference="member_centrelines", style="professional",
                scale=f"1:{scale_ratio}")


def professional_font():
    """GB 要求汉字用长仿宋体；Windows 上是 simfang.ttf。"""
    from matplotlib.font_manager import FontProperties, findfont
    local = Path("C:/Windows/Fonts/simfang.ttf")
    if local.is_file():
        return FontProperties(fname=str(local))
    from portal_bim.drawing.draw_annotations import _font
    return _font()


def draw_professional_all(sample_dir, sample, out_dir):
    import json
    from portal_bim.drawing.draw_annotations import render_sheet
    sample_dir, output = Path(sample_dir), Path(out_dir)
    views = json.loads((sample_dir / "views.json").read_text(encoding="utf-8"))["views"]
    font = professional_font()
    sheets = {}
    for name in FILES:
        sheet = build_professional_sheet(views[name], sample)
        render_sheet(sheet, output / FILES[name], font=font)
        sheets[name] = sheet
    payload = dict(schema_version="1.0", style="professional",
                   sample_id=sample["sample_id"], sheets=sheets)
    (output / "annotations.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
