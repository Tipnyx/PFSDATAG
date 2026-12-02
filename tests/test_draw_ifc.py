import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("OCC.Core.HLRBRep", reason="solid drawing tests require pythonocc-core")
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Pnt

from portal_bim.drawing.draw_ifc import Solid, project_solids, view_metadata, load_solids
from portal_bim.cli.generate_data import generate_dataset
from portal_bim.audit.audit_dataset import audit_dataset


def box(name, origin, size):
    return Solid(name, name, "test", BRepPrimAPI_MakeBox(gp_Pnt(*origin), *size).Shape())


def points(member, visibility=None):
    return np.array([p for edge in member["edges"]
                     if visibility is None or edge["visibility"] == visibility
                     for p in edge["points_m"]])


@pytest.mark.parametrize("view,expected_min,expected_max", [
    ("plan", (5, 7), (7, 10)),
    ("front", (7, 11), (10, 15)),
    ("side", (5, 11), (7, 15)),
])
def test_real_width_world_position_and_no_triangle_diagonals(view, expected_min, expected_max):
    projected = project_solids([box("one", (5, 7, 11), (2, 3, 4))], view)
    xy = points(projected[0], "visible")
    np.testing.assert_allclose(xy.min(0), expected_min, atol=1e-7)
    np.testing.assert_allclose(xy.max(0), expected_max, atol=1e-7)
    for edge in projected[0]["edges"]:
        a, b = np.array(edge["points_m"])[[0, -1]]
        assert abs(a[0]-b[0]) < 1e-7 or abs(a[1]-b[1]) < 1e-7
    data = view_metadata(projected, view)
    transform = np.array(data["world_to_pixel"])
    p = transform @ np.array([5, 7, 11, 1])
    # Increasing world Z must move up on both elevation pages.
    if view != "plan":
        q = transform @ np.array([5, 7, 12, 1])
        assert q[1] < p[1]
    inverse = np.linalg.inv(data["view_to_pixel"])
    recovered = inverse @ p
    np.testing.assert_allclose(recovered[:2], expected_min, atol=1e-7)


def test_occluded_product_keeps_identity_but_has_no_visible_edges():
    rear = box("rear", (0, 1, 1), (1, 1, 1))
    front = box("front", (2, 0, 0), (1, 3, 3))
    projected = project_solids([rear, front], "front")
    assert projected[0]["member_id"] == "rear"
    assert len(points(projected[0], "visible")) == 0
    assert len(points(projected[0], "hidden")) > 0
    assert len(points(projected[1], "visible")) > 0


def test_circular_outline_is_preserved():
    cylinder = Solid("cylinder", "guid", "test", BRepPrimAPI_MakeCylinder(2, 3).Shape())
    projected = project_solids([cylinder], "plan")
    xy = points(projected[0], "visible")
    assert len(xy) > 10
    np.testing.assert_allclose(np.linalg.norm(xy, axis=1), 2, atol=1e-6)


@pytest.fixture(scope="module")
def solid_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("solid") / "dataset"
    metadata = generate_dataset(1, root, seed=42, drawing_mode="both", show_hidden=True)
    return root, metadata


def test_solid_dataset_png_svg_and_product_mapping(solid_dataset):
    root, metadata = solid_dataset
    sample = root / "sample_0000"
    sidecar = json.loads((sample / "views.json").read_text(encoding="utf-8"))
    ids = {m["id"]: m["ifc_guid"] for m in metadata[0]["members"]}
    assert metadata[0]["drawing_mode"] == "both"
    for name, data in sidecar["views"].items():
        assert data["unit"] == "m"
        assert {m["member_id"]: m["ifc_guid"] for m in data["members"]} == ids
        assert data["hidden_edges_drawn"]
        filename = {"plan": "plan", "front": "front_elevation", "side": "side_elevation"}[name]
        for directory in (sample, sample / "centerline"):
            with Image.open(directory / (filename + ".png")) as image:
                assert image.size == (1200, 900)
                assert np.asarray(image.convert("L")).min() < 100
        svg = ET.parse(sample / (filename + ".svg"))
        ns = {"s": "http://www.w3.org/2000/svg"}
        assert not svg.findall(".//s:polygon", ns)
        assert svg.find(".//s:g[@id='hidden']", ns) is not None
        paths = svg.findall(".//s:polyline", ns)
        assert paths
        assert all(p.attrib["data-member-id"] in ids for p in paths)
    report = audit_dataset(root, expected_count=1)
    assert report.ok, report.errors


def test_ifc_placement_and_h_profile_end_view(solid_dataset):
    root, metadata = solid_dataset
    columns = [m for m in metadata[0]["members"] if m["role"] == "main_column"]
    target = columns[0]
    solid = next(s for s in load_solids(root / "sample_0000/model.ifc") if s.member_id == target["id"])
    plan = project_solids([solid], "plan")[0]
    xy = points(plan)
    # The IFC writer maps model XYZ to IFC XZY, not identity coordinates.
    center = (xy.min(0) + xy.max(0)) / 2
    np.testing.assert_allclose(center, [target["start"][0], target["start"][2]], atol=1e-6)
    assert len(points(plan, "visible")) >= 16  # H outline, not a centre point or a box.
    name = metadata[0]["params"]["column_section"]
    from portal_bim.config import H_SECTION_TABLE
    _, depth, width, _, _ = next(s for s in H_SECTION_TABLE if s[0] == name)
    np.testing.assert_allclose(xy.max(0)-xy.min(0), [width/1000, depth/1000], atol=1e-6)


def test_invalid_mode_does_not_write(tmp_path):
    target = tmp_path / "not-created"
    with pytest.raises(ValueError, match="drawing_mode"):
        generate_dataset(1, target, drawing_mode="invalid")
    assert not target.exists()


def test_audit_detects_missing_solid_svg(solid_dataset, tmp_path):
    import shutil
    root, _ = solid_dataset
    copy = tmp_path / "dataset"
    shutil.copytree(root, copy)
    (copy / "sample_0000/plan.svg").unlink()
    report = audit_dataset(copy)
    assert "solid_views" in {issue.code for issue in report.errors}


def test_audit_detects_wrong_projection_transform(solid_dataset, tmp_path):
    import shutil
    root, _ = solid_dataset
    copy = tmp_path / "dataset"
    shutil.copytree(root, copy)
    path = copy / "sample_0000/views.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["views"]["front"]["world_to_pixel"][0][3] += 100
    path.write_text(json.dumps(data), encoding="utf-8")
    report = audit_dataset(copy)
    assert "solid_views" in {issue.code for issue in report.errors}


def test_mode_change_rejects_existing_dataset(solid_dataset):
    root, _ = solid_dataset
    before = (root / "metadata.json").read_bytes()
    with pytest.raises(ValueError, match="Drawing mode differs"):
        generate_dataset(1, root, drawing_mode="centerline")
    assert (root / "metadata.json").read_bytes() == before
