"""Check exported solid drawing geometry/identity without loading OpenCASCADE."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def validate_solid_views(sample_dir, metadata_members, show_hidden=None):
    """Return actionable errors for the solid SVG and coordinate sidecar.

    This checks data integrity; HLR visibility accuracy is covered separately by
    geometric regression tests. It does not claim structural design compliance.
    """
    sample_dir = Path(sample_dir)
    errors = []
    expected = {m["id"]: m["ifc_guid"] for m in metadata_members.values()}
    try:
        sidecar = json.loads((sample_dir / "views.json").read_text(encoding="utf-8"))
        if sidecar.get("schema_version") != "1.0" or sidecar.get("source_ifc") != "model.ifc":
            errors.append("invalid solid sidecar version or source IFC")
        views = sidecar["views"]
        if set(views) != {"plan", "front", "side"}:
            errors.append("solid sidecar must contain plan, front and side views")
        bases = {"plan": [[1, 0, 0], [0, 1, 0]],
                 "front": [[0, 1, 0], [0, 0, 1]],
                 "side": [[1, 0, 0], [0, 0, 1]]}
        for name, filename in (("plan", "plan"), ("front", "front_elevation"), ("side", "side_elevation")):
            data = views[name]
            if data["unit"] != "m" or data["image_size_px"] != [1200, 900] or data["view"] != name:
                errors.append(f"{name}: invalid unit, image size or view name")
            if show_hidden is not None and data["hidden_edges_drawn"] != show_hidden:
                errors.append(f"{name}: hidden-edge setting differs from metadata")
            members = data["members"]
            ids = [m["member_id"] for m in members]
            if len(ids) != len(set(ids)) or {m["member_id"]: m["ifc_guid"] for m in members} != expected:
                errors.append(f"{name}: member IDs/GUIDs differ from metadata")
            transform = np.asarray(data["view_to_pixel"], dtype=float)
            world = np.asarray(data["world_to_pixel"], dtype=float)
            scale = data["pixels_per_metre"]
            if transform.shape != (3, 3) or world.shape != (3, 4) or not np.isfinite(transform).all() or not np.isfinite(world).all():
                errors.append(f"{name}: invalid coordinate matrices")
                continue
            sign = 1 if name == "plan" else -1
            expected_linear = np.diag([scale, sign * scale, 1.0])
            expected_linear[:2, 2] = transform[:2, 2]
            if not np.isfinite(scale) or scale <= 0 or not np.allclose(transform, expected_linear):
                errors.append(f"{name}: projection scale/aspect/direction is incorrect")
            plane = np.zeros((3, 4))
            plane[:2, :3] = bases[name]
            plane[2, 3] = 1
            if not np.allclose(world, transform @ plane):
                errors.append(f"{name}: world/pixel transforms disagree")
            drawn_edges = []
            for member in members:
                for edge in member["edges"]:
                    xy = np.asarray(edge["points_m"], dtype=float)
                    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
                        errors.append(f"{name}: invalid edge coordinates")
                        continue
                    pixels = np.column_stack((xy, np.ones(len(xy)))) @ transform.T
                    if (pixels[:, :2] < -1e-4).any() or (pixels[:, 0] > 1200.0001).any() or (pixels[:, 1] > 900.0001).any():
                        errors.append(f"{name}: edge falls outside the page")
                    if edge["visibility"] not in ("visible", "hidden"):
                        errors.append(f"{name}: invalid visibility flag")
                    if edge["visibility"] == "visible" or data["hidden_edges_drawn"]:
                        drawn_edges.append((member["member_id"], pixels[:, :2]))
            svg = ET.parse(sample_dir / (filename + ".svg"))
            paths = svg.findall(".//{http://www.w3.org/2000/svg}polyline")
            # SVG layers put hidden first, so compare order-independent values.
            def key(member_id, xy):
                return (member_id, tuple(np.asarray(xy).round(5).flat))
            expected_paths = sorted(key(mid, xy) for mid, xy in drawn_edges)
            actual_paths = sorted(key(p.attrib["data-member-id"],
                                      [[float(x) for x in pair.split(",")] for pair in p.attrib["points"].split()])
                                  for p in paths)
            # Serialization is rounded to 6 decimals; compare with a tolerance.
            if len(expected_paths) != len(actual_paths) or not actual_paths:
                errors.append(f"{name}: missing or extra SVG edges")
            else:
                for a, b in zip(expected_paths, actual_paths):
                    if a[0] != b[0] or len(a[1]) != len(b[1]) or not np.allclose(a[1], b[1], atol=2e-5, rtol=0):
                        errors.append(f"{name}: SVG geometry differs from sidecar")
                        break
    except (OSError, ValueError, KeyError, TypeError, IndexError, ET.ParseError) as exc:
        errors.append(f"invalid or missing solid drawing files: {exc}")
    return errors
