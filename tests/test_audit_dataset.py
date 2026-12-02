import json
import shutil

import pytest
from PIL import Image

from portal_bim.audit.audit_dataset import audit_dataset
from portal_bim.cli.generate_data import generate_dataset


@pytest.fixture(scope="module")
def valid_dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("audit") / "dataset"
    generate_dataset(1, path, seed=321)
    return path


def test_valid_dataset_passes_full_audit(valid_dataset):
    report = audit_dataset(
        valid_dataset,
        expected_count=1,
        ifc_rules=True,
        ifc_rule_workers=1,
    )

    assert report.ok, report.errors
    assert report.sample_count == 1
    assert report.image_count == 3
    assert report.ifc_count == 1
    assert report.ifc_product_count == report.member_count


def test_audit_detects_metadata_corruption(valid_dataset, tmp_path):
    corrupted = tmp_path / "dataset"
    shutil.copytree(valid_dataset, corrupted)
    metadata_path = corrupted / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata[0]["params"]["roof_slope"] += 0.01
    metadata[0]["members"].append(dict(metadata[0]["members"][0]))
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = audit_dataset(corrupted, expected_count=1)
    codes = {issue.code for issue in report.errors}

    assert "slope_mismatch" in codes
    assert "duplicate_member" in codes
    assert "ifc_composition" in codes


def test_audit_detects_wrong_image_size(valid_dataset, tmp_path):
    corrupted = tmp_path / "dataset"
    shutil.copytree(valid_dataset, corrupted)
    image_path = corrupted / "sample_0000" / "plan.png"
    Image.new("RGB", (64, 64), "white").save(image_path)

    report = audit_dataset(corrupted, expected_count=1)

    assert "image_size" in {issue.code for issue in report.errors}
