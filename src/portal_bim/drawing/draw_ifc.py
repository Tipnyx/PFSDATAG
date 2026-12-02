# -*- coding: utf-8 -*-
"""Orthographic IFC solid drawings using OpenCASCADE exact hidden-line removal.

Geometry is read in world coordinates from the IFC B-reps, not re-created from
member centrelines. H/C profiles therefore keep their physical width and depth.
The HLR stage is analytic; curved output edges are sampled with a declared
deflection for SVG/PNG. No tessellation diagonals are drawn.

IFC coordinates: X longitudinal, Y transverse, Z up. Camera locations:
plan +Z, front +X, side -Y. Plan keeps the legacy +Y-down page convention;
both elevations show +Z upwards. This is a whole-model projection, not a cut.

pythonocc-core is required only for this optional exporter (Conda package).
"""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

IMAGE_SIZE = (1200, 900)
CURVE_DEFLECTION_M = 0.0001
EDGE_TOLERANCE_M = 1e-8
VIEW_CONFIG = {
    "plan": dict(u=(1, 0, 0), v=(0, 1, 0), back=(0, 0, 1),
                 page_y_sign=1, filename="plan", title="Plan - solid projection"),
    "front": dict(u=(0, 1, 0), v=(0, 0, 1), back=(1, 0, 0),
                  page_y_sign=-1, filename="front_elevation", title="Front elevation - solid projection"),
    "side": dict(u=(1, 0, 0), v=(0, 0, 1), back=(0, -1, 0),
                 page_y_sign=-1, filename="side_elevation", title="Side elevation - solid projection"),
}


@dataclass
class Solid:
    member_id: str
    ifc_guid: str
    role: str
    shape: object


def _require_occ():
    try:
        from OCC.Core.HLRBRep import HLRBRep_Algo  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Solid drawings require pythonocc-core. Install with "
            "'conda install -n bim -c conda-forge pythonocc-core', "
            "or select --drawing-mode centerline."
        ) from exc


def load_solids(ifc_path):
    """Load every represented IfcElement, applying its complete placement.

    A failed element is an error, never silently omitted from training images.
    IfcOpenShell converts geometry to metres; the sidecar declares that unit.
    """
    _require_occ()
    import ifcopenshell
    import ifcopenshell.geom as geom

    model = ifcopenshell.open(str(ifc_path))
    settings = geom.settings()
    settings.set("use-python-opencascade", True)
    settings.set("use-world-coords", True)
    solids = []
    for product in model.by_type("IfcElement"):
        if product.is_a("IfcOpeningElement") or not product.Representation:
            continue
        try:
            result = geom.create_shape(settings, product)
            shape = result.geometry
            if shape is None or shape.IsNull():
                raise ValueError("empty B-rep")
        except Exception as exc:
            raise RuntimeError(f"Cannot project IFC element {product.GlobalId}: {exc}") from exc
        solids.append(Solid(product.Tag or product.GlobalId, product.GlobalId,
                            product.ObjectType or "", shape))
    if not solids:
        raise ValueError("IFC contains no represented elements")
    return solids


def _edge_polylines(compound, deflection):
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.BRepLib import breplib
    from OCC.Core.GCPnts import GCPnts_QuasiUniformDeflection
    from OCC.Core.GeomAbs import GeomAbs_Line
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    if compound is None or compound.IsNull():
        return []
    if not breplib.BuildCurves3d(compound):
        raise RuntimeError("OpenCASCADE could not reconstruct projected edge curves")
    explorer = TopExp_Explorer(compound, TopAbs_EDGE)
    paths = []
    while explorer.More():
        curve = BRepAdaptor_Curve(topods.Edge(explorer.Current()))
        if curve.GetType() == GeomAbs_Line:
            points = [curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())]
        else:
            sampler = GCPnts_QuasiUniformDeflection(curve, deflection)
            if not sampler.IsDone() or sampler.NbPoints() < 2:
                raise RuntimeError("Unable to sample a projected curve")
            points = [sampler.Value(i) for i in range(1, sampler.NbPoints() + 1)]
        xy = [[p.X(), p.Y()] for p in points]
        if not np.isfinite(xy).all():
            raise ValueError("Non-finite projected coordinates")
        if any(math.dist(xy[0], p) > EDGE_TOLERANCE_M for p in xy[1:]):
            paths.append(xy)
        explorer.Next()
    return paths


def project_solids(solids, view, deflection=CURVE_DEFLECTION_M):
    """Compute global occlusion and return per-product visible/hidden edges.

    All solids participate in HLR together. Fully hidden members remain in the
    result with no visible edges, preserving the geometry-to-product contract.
    """
    _require_occ()
    if view not in VIEW_CONFIG:
        raise ValueError(f"Unknown view: {view!r}")
    if not solids:
        raise ValueError("solids must not be empty")
    if not math.isfinite(deflection) or deflection <= 0:
        raise ValueError("deflection must be finite and positive")
    from OCC.Core.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCC.Core.HLRAlgo import HLRAlgo_Projector
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

    config = VIEW_CONFIG[view]
    algorithm = HLRBRep_Algo()
    for solid in solids:
        algorithm.Add(solid.shape)
    algorithm.Projector(HLRAlgo_Projector(
        gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*config["back"]), gp_Dir(*config["u"]))
    ))
    algorithm.Update()
    algorithm.Hide()
    result = HLRBRep_HLRToShape(algorithm)
    members = []
    for solid in solids:
        edges = []
        for visibility, getters in (
            ("visible", (result.VCompound, result.OutLineVCompound)),
            ("hidden", (result.HCompound, result.OutLineHCompound)),
        ):
            seen = set()
            for getter in getters:
                for points in _edge_polylines(getter(solid.shape), deflection):
                    key = tuple(tuple(round(x, 8) for x in p) for p in points)
                    key = min(key, key[::-1])
                    if key in seen:
                        continue
                    seen.add(key)
                    edges.append(dict(visibility=visibility, points_m=points))
        members.append(dict(member_id=solid.member_id, ifc_guid=solid.ifc_guid,
                            role=solid.role, edges=edges))
    if not any(m["edges"] for m in members):
        raise ValueError(f"No projected edges in {view} view")
    return members


def view_metadata(members, view, size=IMAGE_SIZE, show_hidden=False,
                  deflection=CURVE_DEFLECTION_M):
    """Fit physical geometry without changing its aspect ratio.

    view_to_pixel maps [u_m, v_m, 1] to [x_px, y_px, 1]. world_to_pixel maps
    homogeneous IFC world points [X_m,Y_m,Z_m,1] to the same pixel coordinates.
    Scale is pixels/metre, NOT a claimed physical print scale.
    """
    width, height = size
    if not all(isinstance(value, int) and value >= 128 for value in size):
        raise ValueError("image width and height must be integers >= 128")
    config = VIEW_CONFIG[view]
    points = np.array([p for m in members for e in m["edges"] for p in e["points_m"]])
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = hi - lo
    margin = min(width, height) * 0.075
    scale = min((width - 2 * margin) / max(extent[0], 1e-6),
                (height - 2 * margin) / max(extent[1], 1e-6))
    center = (lo + hi) / 2
    sy = scale * config["page_y_sign"]
    transform = np.array([[scale, 0, width / 2 - scale * center[0]],
                          [0, sy, height / 2 - sy * center[1]], [0, 0, 1]])
    basis = np.array([config["u"], config["v"]], dtype=float)
    plane = np.zeros((3, 4))
    plane[:2, :3] = basis
    plane[2, 3] = 1
    return dict(schema_version="1.0", mode="solid", view=view, unit="m",
                image_size_px=list(size), camera_back=list(config["back"]),
                world_to_view=basis.tolist(), view_to_pixel=transform.tolist(),
                world_to_pixel=(transform @ plane).tolist(),
                projected_bounds_m=[lo.tolist(), hi.tolist()], pixels_per_metre=scale,
                hidden_edges_drawn=show_hidden, curve_deflection_m=deflection,
                members=members)


def _pixel_paths(data, visibility):
    matrix = np.array(data["view_to_pixel"])
    for member in data["members"]:
        for edge in member["edges"]:
            if edge["visibility"] == visibility:
                p = np.array(edge["points_m"])
                xy = np.column_stack((p, np.ones(len(p)))) @ matrix.T
                yield member, xy[:, :2]


def _write_svg(data, path):
    width, height = data["image_size_px"]
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width),
                      height=str(height), viewBox=f"0 0 {width} {height}")
    ET.SubElement(root, "title").text = VIEW_CONFIG[data["view"]]["title"]
    ET.SubElement(root, "rect", x="0", y="0", width=str(width), height=str(height), fill="white")
    for visibility in ("hidden", "visible"):
        if visibility == "hidden" and not data["hidden_edges_drawn"]:
            continue
        layer = ET.SubElement(root, "g", id=visibility, fill="none", stroke="#999" if visibility == "hidden" else "#111")
        layer.set("stroke-width", "0.65" if visibility == "hidden" else "1.0")
        layer.set("stroke-linecap", "round")
        if visibility == "hidden":
            layer.set("stroke-dasharray", "4 3")
        for member, xy in _pixel_paths(data, visibility):
            element = ET.SubElement(layer, "polyline", points=" ".join(f"{x:.6f},{y:.6f}" for x, y in xy))
            element.set("data-member-id", member["member_id"])
            element.set("data-ifc-guid", member["ifc_guid"])
    title = ET.SubElement(root, "text", x="24", y="30", fill="#333")
    title.set("font-family", "sans-serif")
    title.set("font-size", "16")
    title.text = VIEW_CONFIG[data["view"]]["title"]
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _write_png(data, path):
    # Matplotlib only rasterizes the computed vector lines; it is NOT used for
    # 3D geometry, visibility, section widths or model projection.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    width, height = data["image_size_px"]
    dpi = 150
    fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_axis_off()
    for visibility in ("hidden", "visible"):
        if visibility == "hidden" and not data["hidden_edges_drawn"]:
            continue
        paths = [xy for _, xy in _pixel_paths(data, visibility)]
        ax.add_collection(LineCollection(paths, colors="#999" if visibility == "hidden" else "#111",
                                        linewidths=(0.65 if visibility == "hidden" else 1) * 72 / dpi,
                                        linestyles=(0, (4 * 72 / dpi, 3 * 72 / dpi)) if visibility == "hidden" else "solid"))
    ax.text(24, 30, VIEW_CONFIG[data["view"]]["title"], color="#333", fontsize=16 * 72 / dpi)
    canvas.print_png(str(path))
    fig.clear()


def draw_ifc_all(ifc_path, out_dir, *, size=IMAGE_SIZE, show_hidden=False):
    """Write three SVG/PNG pairs and views.json; read the IFC only once."""
    solids = load_solids(ifc_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    views = {}
    for view, config in VIEW_CONFIG.items():
        members = project_solids(solids, view)
        data = view_metadata(members, view, size, show_hidden)
        _write_svg(data, out_dir / (config["filename"] + ".svg"))
        _write_png(data, out_dir / (config["filename"] + ".png"))
        views[view] = data
    sidecar = dict(schema_version="1.0", source_ifc=Path(ifc_path).name,
                   engine="OpenCASCADE HLRBRep", views=views)
    temporary = out_dir / "views.json.tmp"
    temporary.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(out_dir / "views.json")
    return sidecar


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ifc", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--show-hidden", action="store_true", help="draw hidden edges as dashed lines")
    args = parser.parse_args(argv)
    draw_ifc_all(args.ifc, args.output, show_hidden=args.show_hidden)
    print(f"Solid views written to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
