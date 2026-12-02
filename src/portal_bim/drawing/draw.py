# -*- coding: utf-8 -*-
"""从统一构件模型生成门式刚架三视图。

三个视图都直接投影 ``members`` 中的构件中心线。这样 IFC、元数据和二维
图纸共享同一份几何来源，不再为某个视图单独重建或硬编码结构轮廓。
"""

from math import hypot
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIGURE_SIZE = (8, 6)
DPI = 150
IMAGE_SIZE = (int(FIGURE_SIZE[0] * DPI), int(FIGURE_SIZE[1] * DPI))

_VIEW_CONFIG = {
    "plan": {
        "axes": (0, 2),
        "xlabel": "X (longitudinal, m)",
        "ylabel": "Z (transverse, m)",
        "title": "Plan View",
        "invert_y": True,
    },
    "front": {
        "axes": (2, 1),
        "xlabel": "Z (transverse, m)",
        "ylabel": "Y (elevation, m)",
        "title": "Front Elevation",
        "invert_y": False,
    },
    "side": {
        "axes": (0, 1),
        "xlabel": "X (longitudinal, m)",
        "ylabel": "Y (elevation, m)",
        "title": "Side Elevation",
        "invert_y": False,
    },
}

_MEMBER_STYLES = {
    "column": {"linewidth": 1.8, "zorder": 3},
    "rafter": {"linewidth": 1.5, "zorder": 2},
    "purlin": {"linewidth": 0.8, "zorder": 1},
}


def _project_member(member, view):
    """返回构件在指定视图中的两个二维端点。"""
    try:
        horizontal_axis, vertical_axis = _VIEW_CONFIG[view]["axes"]
    except KeyError as exc:
        raise ValueError("Unknown view: {!r}".format(view)) from exc

    start = (member.start[horizontal_axis], member.start[vertical_axis])
    end = (member.end[horizontal_axis], member.end[vertical_axis])
    return start, end


def _set_view_limits(ax, points):
    """按全部投影点设置等比例视口，并处理退化到直线/点的情况。"""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    width = xmax - xmin
    height = ymax - ymin
    reference = max(width, height, 1.0)
    x_margin = max(width * 0.05, reference * 0.02)
    y_margin = max(height * 0.05, reference * 0.02)

    ax.set_xlim(xmin - x_margin, xmax + x_margin)
    ax.set_ylim(ymin - y_margin, ymax + y_margin)


def _draw_view(members, path, view):
    """将全部构件投影到一个视图并输出固定为 1200×900 的 PNG。"""
    members = list(members)
    if not members:
        raise ValueError("members must not be empty")

    config = _VIEW_CONFIG[view]
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI, constrained_layout=True)
    projected_points = []
    try:
        ax.set_aspect("equal", adjustable="box")

        for member in members:
            start, end = _project_member(member, view)
            projected_points.extend((start, end))
            style = _MEMBER_STYLES.get(
                member.type, {"linewidth": 1.0, "zorder": 1}
            )

            if hypot(end[0] - start[0], end[1] - start[1]) < 1e-9:
                # 与观察方向平行的构件投影为点，必须显式绘制标记。
                ax.plot(
                    start[0],
                    start[1],
                    marker="o",
                    markersize=max(2.0, style["linewidth"] + 0.5),
                    color="black",
                    linestyle="None",
                    zorder=style["zorder"],
                )
            else:
                ax.plot(
                    [start[0], end[0]],
                    [start[1], end[1]],
                    color="black",
                    linewidth=style["linewidth"],
                    zorder=style["zorder"],
                )

        _set_view_limits(ax, projected_points)
        if config["invert_y"]:
            ax.invert_yaxis()
        ax.set_xlabel(config["xlabel"])
        ax.set_ylabel(config["ylabel"])
        ax.set_title(config["title"])
        ax.grid(True, linestyle=":", alpha=0.4)
        fig.savefig(output_path, dpi=DPI)
    finally:
        plt.close(fig)


def draw_plan(members, p, path):
    """平面图：X-Z 投影。参数 ``p`` 为向后兼容保留。"""
    _draw_view(members, path, "plan")


def draw_front(members, p, path):
    """正立面图：沿 X 方向观察的 Z-Y 投影。"""
    _draw_view(members, path, "front")


def draw_side(members, p, path):
    """侧立面图：沿 Z 方向观察的 X-Y 投影。"""
    _draw_view(members, path, "side")


def draw_all(members, p, out_dir):
    """生成固定尺寸的 plan/front/side 三张 PNG。"""
    members = list(members)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_plan(members, p, out_dir / "plan.png")
    draw_front(members, p, out_dir / "front_elevation.png")
    draw_side(members, p, out_dir / "side_elevation.png")
