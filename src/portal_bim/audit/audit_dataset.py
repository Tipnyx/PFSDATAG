# -*- coding: utf-8 -*-
"""Validate a generated portal-frame dataset as a complete deliverable."""

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import ifcopenshell
import ifcopenshell.validate
from ifcopenshell.util.element import get_material, get_psets, get_type
from PIL import Image

from portal_bim.drawing.draw import IMAGE_SIZE
from portal_bim.core.ifc_writer import MEMBER_PSET, TYPE_PSET
from portal_bim.audit.solid_audit import validate_solid_views


REQUIRED_SAMPLE_FILES = (
    "plan.png",
    "front_elevation.png",
    "side_elevation.png",
    "model.ifc",
)

IMAGE_FILES = REQUIRED_SAMPLE_FILES[:3]
IFC_CLASS_BY_MEMBER_TYPE = {
    "column": "IfcColumn",
    "rafter": "IfcBeam",
    "purlin": "IfcMember",
}
MEMBER_TYPE_BY_ROLE = {
    "main_column": "column",
    "rafter": "rafter",
    "eave_purlin": "purlin",
    "roof_purlin": "purlin",
    "ridge_purlin": "purlin",
    "wall_girt": "purlin",
    "gable_girt": "purlin",
    "door_jamb": "column",
    "door_header": "rafter",
}


@dataclass(frozen=True)
class AuditIssue:
    code: str
    message: str
    sample_id: int | None = None


@dataclass
class AuditReport:
    dataset: str
    expected_count: int | None
    ifc_rules: bool
    ifc_rule_workers: int
    sample_count: int = 0
    member_count: int = 0
    image_count: int = 0
    ifc_count: int = 0
    ifc_product_count: int = 0
    elapsed_seconds: float = 0.0
    errors: list[AuditIssue] = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors

    def add_error(self, code, message, sample_id=None):
        self.errors.append(AuditIssue(code, message, sample_id))

    def to_dict(self):
        result = asdict(self)
        result["ok"] = self.ok
        return result


def _member_key(member, precision=9):
    start = tuple(round(float(value), precision) for value in member["start"])
    end = tuple(round(float(value), precision) for value in member["end"])
    first, second = sorted((start, end))
    return member["type"], member["section"], first, second


def _validate_members(report, sample_id, members):
    if not isinstance(members, list):
        report.add_error("members_type", "members must be a list", sample_id)
        return Counter(), {}

    composition = Counter()
    members_by_id = {}
    seen = {}
    for index, member in enumerate(members):
        if not isinstance(member, dict):
            report.add_error(
                "member_type", "member {} must be an object".format(index), sample_id
            )
            continue

        member_type = member.get("type")
        member_id = member.get("id")
        role = member.get("role")
        ifc_guid = member.get("ifc_guid")
        section = member.get("section")
        start = member.get("start")
        end = member.get("end")
        if member_type not in IFC_CLASS_BY_MEMBER_TYPE:
            report.add_error(
                "member_category",
                "member {} has unknown type {!r}".format(index, member_type),
                sample_id,
            )
            continue
        if role not in MEMBER_TYPE_BY_ROLE:
            report.add_error(
                "member_role",
                "member {} has unknown role {!r}".format(index, role),
                sample_id,
            )
            continue
        if MEMBER_TYPE_BY_ROLE[role] != member_type:
            report.add_error(
                "member_role_type",
                "member {} role {!r} is incompatible with type {!r}".format(
                    index, role, member_type
                ),
                sample_id,
            )
        if not isinstance(member_id, str) or not member_id:
            report.add_error(
                "member_id",
                "member {} has invalid stable ID".format(index),
                sample_id,
            )
            continue
        if member_id in members_by_id:
            report.add_error(
                "duplicate_member_id",
                "member ID {!r} appears more than once".format(member_id),
                sample_id,
            )
        if not isinstance(ifc_guid, str) or not ifc_guid:
            report.add_error(
                "member_ifc_guid",
                "member {} has invalid IFC GUID".format(index),
                sample_id,
            )
        if not isinstance(section, str) or not section:
            report.add_error(
                "member_section",
                "member {} has invalid section".format(index),
                sample_id,
            )
            continue
        if not (
            isinstance(start, list)
            and isinstance(end, list)
            and len(start) == 3
            and len(end) == 3
        ):
            report.add_error(
                "member_points",
                "member {} must have two 3D points".format(index),
                sample_id,
            )
            continue

        try:
            coordinates = [float(value) for value in start + end]
        except (TypeError, ValueError):
            report.add_error(
                "member_points",
                "member {} contains non-numeric coordinates".format(index),
                sample_id,
            )
            continue
        if not all(math.isfinite(value) for value in coordinates):
            report.add_error(
                "member_points",
                "member {} contains non-finite coordinates".format(index),
                sample_id,
            )
            continue
        if math.dist(coordinates[:3], coordinates[3:]) <= 1e-12:
            report.add_error(
                "zero_length_member",
                "member {} has zero length".format(index),
                sample_id,
            )

        key = _member_key(member)
        if key in seen:
            report.add_error(
                "duplicate_member",
                "members {} and {} have identical geometry".format(seen[key], index),
                sample_id,
            )
        else:
            seen[key] = index
        composition[(member_type, section)] += 1
        members_by_id[member_id] = member

    report.member_count += len(members)
    return composition, members_by_id


def _validate_slope(report, sample_id, params, tolerance):
    if not isinstance(params, dict):
        report.add_error("params_type", "params must be an object", sample_id)
        return
    try:
        span = float(params["span"])
        eave_height = float(params["eave_height"])
        ridge_height = float(params["ridge_height"])
        roof_slope = float(params["roof_slope"])
    except (KeyError, TypeError, ValueError):
        report.add_error(
            "slope_params", "span/eave/ridge/slope parameters are invalid", sample_id
        )
        return
    if span <= 0:
        report.add_error("span", "span must be positive", sample_id)
        return

    actual_slope = (ridge_height - eave_height) / (span / 2)
    error = abs(actual_slope - roof_slope)
    if error > tolerance:
        report.add_error(
            "slope_mismatch",
            "recorded slope {} differs from geometry {} (error {:.3g})".format(
                roof_slope, actual_slope, error
            ),
            sample_id,
        )


def _validate_images(report, sample_id, sample_dir):
    for filename in IMAGE_FILES:
        path = sample_dir / filename
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                size = image.size
        except Exception as exc:
            report.add_error(
                "image_invalid", "{} cannot be read: {}".format(filename, exc), sample_id
            )
            continue
        report.image_count += 1
        if size != IMAGE_SIZE:
            report.add_error(
                "image_size",
                "{} is {}, expected {}".format(filename, size, IMAGE_SIZE),
                sample_id,
            )


def _run_ifc_validation(ifc_path, express_rules):
    """Run IfcOpenShell validation in the current or a worker process."""
    try:
        model = ifcopenshell.open(str(ifc_path))
        logger = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(
            model, logger, express_rules=express_rules
        )
        return [
            statement.get("message", str(statement))
            for statement in logger.statements
        ], None
    except Exception as exc:
        return [], str(exc)


def _ifc_rule_worker(job):
    sample_id, ifc_path = job
    messages, exception = _run_ifc_validation(ifc_path, True)
    return sample_id, messages, exception


def _validate_ifc_units(report, sample_id, model):
    projects = model.by_type("IfcProject")
    if len(projects) != 1 or projects[0].UnitsInContext is None:
        report.add_error(
            "ifc_units", "IFC must contain one project with assigned units", sample_id
        )
        return
    length_units = [
        unit
        for unit in projects[0].UnitsInContext.Units
        if unit.UnitType == "LENGTHUNIT"
    ]
    if not (
        len(length_units) == 1
        and length_units[0].is_a("IfcSIUnit")
        and length_units[0].Name == "METRE"
        and length_units[0].Prefix is None
    ):
        report.add_error(
            "ifc_length_unit",
            "IFC length unit must be unprefixed SI metre",
            sample_id,
        )


def _validate_ifc_semantics(report, sample_id, model, metadata_members_by_id):
    products = []
    for ifc_class in IFC_CLASS_BY_MEMBER_TYPE.values():
        products.extend(model.by_type(ifc_class))

    products_by_tag = {}
    for product in products:
        if not product.Tag:
            report.add_error(
                "ifc_member_tag", "{} has no stable Tag".format(product), sample_id
            )
            continue
        if product.Tag in products_by_tag:
            report.add_error(
                "ifc_duplicate_tag",
                "IFC Tag {!r} appears more than once".format(product.Tag),
                sample_id,
            )
        products_by_tag[product.Tag] = product

    metadata_ids = set(metadata_members_by_id)
    ifc_ids = set(products_by_tag)
    if metadata_ids != ifc_ids:
        report.add_error(
            "ifc_member_mapping",
            "metadata and IFC stable IDs differ: missing={}, extra={}".format(
                sorted(metadata_ids - ifc_ids), sorted(ifc_ids - metadata_ids)
            ),
            sample_id,
        )

    type_entities_by_key = defaultdict(set)
    for member_id in sorted(metadata_ids & ifc_ids):
        member = metadata_members_by_id[member_id]
        product = products_by_tag[member_id]
        expected_class = IFC_CLASS_BY_MEMBER_TYPE[member["type"]]
        if not product.is_a(expected_class):
            report.add_error(
                "ifc_member_class",
                "{} is {}, expected {}".format(
                    member_id, product.is_a(), expected_class
                ),
                sample_id,
            )
        if product.GlobalId != member["ifc_guid"]:
            report.add_error(
                "ifc_guid_mapping",
                "{} GUID differs between metadata and IFC".format(member_id),
                sample_id,
            )

        pset = get_psets(product).get(MEMBER_PSET, {})
        expected_pset = {
            "MemberId": member_id,
            "Role": member["role"],
            "SectionName": member["section"],
        }
        if any(pset.get(key) != value for key, value in expected_pset.items()):
            report.add_error(
                "ifc_member_pset",
                "{} has incorrect {}".format(member_id, MEMBER_PSET),
                sample_id,
            )

        type_object = get_type(product)
        if type_object is None:
            report.add_error(
                "ifc_member_type",
                "{} has no IFC type assignment".format(member_id),
                sample_id,
            )
        else:
            type_key = (
                member["type"],
                member["role"],
                member["section"],
            )
            type_entities_by_key[type_key].add(type_object.id())
            type_pset = get_psets(type_object).get(TYPE_PSET, {})
            if (
                type_pset.get("Role") != member["role"]
                or type_pset.get("SectionName") != member["section"]
            ):
                report.add_error(
                    "ifc_type_pset",
                    "{} has incorrect type properties".format(member_id),
                    sample_id,
                )

        material = get_material(product)
        if material is None or material.Name != "Structural Steel":
            report.add_error(
                "ifc_material",
                "{} has no Structural Steel material".format(member_id),
                sample_id,
            )

    for type_key, entity_ids in type_entities_by_key.items():
        if len(entity_ids) != 1:
            report.add_error(
                "ifc_type_reuse",
                "{} maps to {} IFC type objects".format(type_key, len(entity_ids)),
                sample_id,
            )

    connections = model.by_type("IfcRelConnectsElements")
    connected_ids = set()
    for connection in connections:
        first_id = connection.RelatingElement.Tag
        second_id = connection.RelatedElement.Tag
        if first_id not in ifc_ids or second_id not in ifc_ids:
            report.add_error(
                "ifc_connection_mapping",
                "connection references an unmapped element",
                sample_id,
            )
            continue
        connected_ids.update((first_id, second_id))
    unconnected = sorted(ifc_ids - connected_ids)
    if unconnected:
        report.add_error(
            "ifc_unconnected_members",
            "{} IFC members have no connection relationship".format(
                len(unconnected)
            ),
            sample_id,
        )


def _validate_ifc(
    report,
    sample_id,
    ifc_path,
    metadata_composition,
    metadata_members_by_id,
    defer_rules,
):
    if not ifc_path.is_file():
        return
    try:
        model = ifcopenshell.open(str(ifc_path))
    except Exception as exc:
        report.add_error("ifc_open", "IFC cannot be opened: {}".format(exc), sample_id)
        return

    report.ifc_count += 1
    if model.schema != "IFC4":
        report.add_error(
            "ifc_schema", "IFC schema is {}, expected IFC4".format(model.schema), sample_id
        )

    _validate_ifc_units(report, sample_id, model)
    _validate_ifc_semantics(
        report, sample_id, model, metadata_members_by_id
    )

    ifc_composition = Counter()
    for member_type, ifc_class in IFC_CLASS_BY_MEMBER_TYPE.items():
        for product in model.by_type(ifc_class):
            ifc_composition[(member_type, product.Name or "")] += 1
    report.ifc_product_count += sum(ifc_composition.values())

    if ifc_composition != metadata_composition:
        report.add_error(
            "ifc_composition",
            "IFC type/section counts differ from metadata: IFC={}, metadata={}".format(
                dict(ifc_composition), dict(metadata_composition)
            ),
            sample_id,
        )

    if defer_rules:
        return True

    messages, exception = _run_ifc_validation(ifc_path, False)
    if exception:
        report.add_error(
            "ifc_validation_exception",
            "IFC validation raised: {}".format(exception),
            sample_id,
        )
        return False
    for message in messages:
        report.add_error(
            "ifc_validation",
            message,
            sample_id,
        )
    return True


def _validate_ifc_rules(report, jobs, workers):
    if not jobs:
        return
    if workers == 1:
        results = map(_ifc_rule_worker, jobs)
        for sample_id, messages, exception in results:
            if exception:
                report.add_error(
                    "ifc_validation_exception",
                    "IFC rule validation raised: {}".format(exception),
                    sample_id,
                )
            for message in messages:
                report.add_error("ifc_validation", message, sample_id)
        return

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for sample_id, messages, exception in executor.map(
            _ifc_rule_worker, jobs
        ):
            if exception:
                report.add_error(
                    "ifc_validation_exception",
                    "IFC rule validation raised: {}".format(exception),
                    sample_id,
                )
            for message in messages:
                report.add_error("ifc_validation", message, sample_id)


def audit_dataset(
    dataset,
    expected_count=None,
    *,
    slope_tolerance=1e-12,
    ifc_rules=False,
    ifc_rule_workers=None,
):
    """Audit every sample and return an :class:`AuditReport`."""
    started = time.perf_counter()
    root = Path(dataset)
    if ifc_rule_workers is None:
        ifc_rule_workers = min(12, os.cpu_count() or 1)
    if ifc_rule_workers < 1:
        raise ValueError("ifc_rule_workers must be at least 1")
    report = AuditReport(
        str(root.resolve()), expected_count, ifc_rules, ifc_rule_workers
    )

    if not root.is_dir():
        report.add_error("dataset_missing", "dataset directory does not exist")
        report.elapsed_seconds = time.perf_counter() - started
        return report

    metadata_path = root / "metadata.json"
    if not metadata_path.is_file():
        report.add_error("metadata_missing", "metadata.json does not exist")
        report.elapsed_seconds = time.perf_counter() - started
        return report
    try:
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
    except Exception as exc:
        report.add_error("metadata_invalid", "metadata.json is invalid: {}".format(exc))
        report.elapsed_seconds = time.perf_counter() - started
        return report
    if not isinstance(metadata, list):
        report.add_error("metadata_type", "metadata.json root must be a list")
        report.elapsed_seconds = time.perf_counter() - started
        return report

    report.sample_count = len(metadata)
    if expected_count is not None and len(metadata) != expected_count:
        report.add_error(
            "sample_count",
            "metadata has {} samples, expected {}".format(
                len(metadata), expected_count
            ),
        )

    expected_directories = set()
    if any(isinstance(s, dict) and s.get("structure_mode") == "detailed" for s in metadata):
        from portal_bim.audit.detailed_audit import audit_detailed_dataset
        return audit_detailed_dataset(root, metadata, expected_count, ifc_rules, ifc_rule_workers)

    seen_sample_ids = set()
    ifc_rule_jobs = []
    for metadata_index, sample in enumerate(metadata):
        if not isinstance(sample, dict):
            report.add_error(
                "sample_type",
                "metadata entry {} must be an object".format(metadata_index),
            )
            continue
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, int) or sample_id < 0:
            report.add_error(
                "sample_id",
                "metadata entry {} has invalid sample_id".format(metadata_index),
            )
            continue
        if sample_id in seen_sample_ids:
            report.add_error(
                "duplicate_sample_id",
                "sample_id {} appears more than once".format(sample_id),
                sample_id,
            )
        seen_sample_ids.add(sample_id)
        if sample_id != metadata_index:
            report.add_error(
                "sample_order",
                "metadata index {} contains sample_id {}".format(
                    metadata_index, sample_id
                ),
                sample_id,
            )

        directory_name = "sample_{:04d}".format(sample_id)
        expected_directories.add(directory_name)
        sample_dir = root / directory_name
        if not sample_dir.is_dir():
            report.add_error(
                "sample_directory", "{} does not exist".format(directory_name), sample_id
            )
            continue

        for filename in REQUIRED_SAMPLE_FILES:
            if not (sample_dir / filename).is_file():
                report.add_error(
                    "sample_file",
                    "{} is missing".format(filename),
                    sample_id,
                )

        _validate_slope(
            report, sample_id, sample.get("params"), slope_tolerance
        )
        metadata_composition, metadata_members_by_id = _validate_members(
            report, sample_id, sample.get("members")
        )
        _validate_images(report, sample_id, sample_dir)
        drawing_mode = sample.get("drawing_mode", "centerline")
        if drawing_mode not in ("centerline", "solid", "both"):
            report.add_error("drawing_mode", "unknown drawing mode", sample_id)
        if drawing_mode in ("solid", "both"):
            for message in validate_solid_views(sample_dir, metadata_members_by_id, sample.get("show_hidden")):
                report.add_error("solid_views", message, sample_id)
        if drawing_mode == "both":
            for filename in IMAGE_FILES:
                if not (sample_dir / "centerline" / filename).is_file():
                    report.add_error("sample_file", "centerline/{} is missing".format(filename), sample_id)
            _validate_images(report, sample_id, sample_dir / "centerline")
        if sample.get("annotated", False) or (sample_dir / "annotated").exists():
            from portal_bim.audit.annotation_audit import validate_annotations
            for message in validate_annotations(sample_dir, sample):
                report.add_error("annotation_invalid", message, sample_id)

        ifc_opened = _validate_ifc(
            report,
            sample_id,
            sample_dir / "model.ifc",
            metadata_composition,
            metadata_members_by_id,
            ifc_rules,
        )
        if ifc_rules and ifc_opened:
            ifc_rule_jobs.append(
                (sample_id, str(sample_dir / "model.ifc"))
            )

    actual_directories = {
        path.name
        for path in root.glob("sample_*")
        if path.is_dir()
    }
    for directory_name in sorted(actual_directories - expected_directories):
        report.add_error(
            "unexpected_sample_directory",
            "{} is not represented in metadata".format(directory_name),
        )

    if ifc_rules:
        _validate_ifc_rules(report, ifc_rule_jobs, ifc_rule_workers)

    report.elapsed_seconds = time.perf_counter() - started
    return report


def build_parser():
    parser = argparse.ArgumentParser(
        description="Audit a generated portal-frame dataset."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path("dataset"),
        help="dataset directory (default: ./dataset)",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        help="require an exact number of metadata samples",
    )
    parser.add_argument(
        "--ifc-rules",
        action="store_true",
        help="also execute IFC EXPRESS rules (substantially slower)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 1),
        help="IFC rule validation workers (default: up to 12)",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        help="write the full audit report as JSON",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=50,
        help="maximum errors printed to the console (default: 50)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = audit_dataset(
        args.dataset,
        expected_count=args.expected_count,
        ifc_rules=args.ifc_rules,
        ifc_rule_workers=args.workers,
    )

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        with args.json_report.open("w", encoding="utf-8") as file:
            json.dump(report.to_dict(), file, ensure_ascii=False, indent=2)

    status = "PASS" if report.ok else "FAIL"
    print(
        "{}: {} samples, {} members, {} images, {} IFC files, "
        "{} IFC products, {:.2f}s".format(
            status,
            report.sample_count,
            report.member_count,
            report.image_count,
            report.ifc_count,
            report.ifc_product_count,
            report.elapsed_seconds,
        )
    )
    for issue in report.errors[: args.max_errors]:
        location = (
            " sample_{:04d}".format(issue.sample_id)
            if issue.sample_id is not None
            else ""
        )
        print("[{}]{} {}".format(issue.code, location, issue.message))
    hidden_error_count = len(report.errors) - args.max_errors
    if hidden_error_count > 0:
        print(
            "... {} additional errors omitted from console output".format(
                hidden_error_count
            )
        )
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
