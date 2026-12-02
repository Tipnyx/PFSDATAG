# -*- coding: utf-8 -*-
"""Generate semantically mapped IFC4 portal-frame models."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import ifcopenshell
from ifcopenshell.api import run
from ifcopenshell.api.material import add_material, assign_material
from ifcopenshell.api.pset import add_pset, edit_pset
from ifcopenshell.api.root import create_entity
from ifcopenshell.api.type import assign_type
from ifcopenshell.api.unit import add_si_unit, assign_unit


IFC_CLASS_BY_MEMBER_TYPE = {
    "column": "IfcColumn",
    "rafter": "IfcBeam",
    "purlin": "IfcMember",
}
IFC_TYPE_CLASS_BY_MEMBER_TYPE = {
    "column": "IfcColumnType",
    "rafter": "IfcBeamType",
    "purlin": "IfcMemberType",
}
MEMBER_PSET = "Pset_PortalFrameMember"
TYPE_PSET = "Pset_PortalFrameMemberType"


def _build_placement(direction_ifc, origin_ifc):
    """Build a right-handed placement whose local Z follows the member."""
    local_z = np.array(direction_ifc, dtype=np.float64)
    norm = np.linalg.norm(local_z)
    if norm < 1e-12:
        local_z = np.array([0.0, 0.0, 1.0])
    else:
        local_z /= norm

    if abs(local_z[0]) < 0.999:
        local_x = np.array([1.0, 0.0, 0.0])
    else:
        local_x = np.array([0.0, 1.0, 0.0])
    local_x = local_x - np.dot(local_x, local_z) * local_z
    local_x /= np.linalg.norm(local_x)

    local_y = np.cross(local_z, local_x)
    local_y /= np.linalg.norm(local_y)

    matrix = np.eye(4)
    matrix[:, 0] = [local_x[0], local_x[1], local_x[2], 0.0]
    matrix[:, 1] = [local_y[0], local_y[1], local_y[2], 0.0]
    matrix[:, 2] = [local_z[0], local_z[1], local_z[2], 0.0]
    matrix[0, 3] = origin_ifc[0]
    matrix[1, 3] = origin_ifc[1]
    matrix[2, 3] = origin_ifc[2]
    return matrix


def _create_profile(model, member, params):
    """Create the profile definition used by a member section."""
    if member.type == "purlin":
        name, height_mm, width_mm, lip_mm, thickness_mm = (
            params.purlin_section
        )
        return model.create_entity(
            "IfcCShapeProfileDef",
            ProfileType="AREA",
            ProfileName=name,
            Depth=height_mm / 1000.0,
            Width=width_mm / 1000.0,
            Girth=lip_mm / 1000.0,
            WallThickness=thickness_mm / 1000.0,
        )

    section = (
        params.column_section
        if member.type == "column"
        else params.rafter_section
    )
    name, height_mm, width_mm, web_mm, flange_mm = section
    return model.create_entity(
        "IfcIShapeProfileDef",
        ProfileType="AREA",
        ProfileName=name,
        OverallDepth=height_mm / 1000.0,
        OverallWidth=width_mm / 1000.0,
        WebThickness=web_mm / 1000.0,
        FlangeThickness=flange_mm / 1000.0,
    )


def _section_properties(member, params):
    """Return explicitly unit-labelled section properties for IFC types."""
    if member.type == "purlin":
        name, height, width, lip, thickness = params.purlin_section
        return {
            "SectionName": name,
            "ProfileKind": "C",
            "DepthMm": float(height),
            "WidthMm": float(width),
            "GirthMm": float(lip),
            "WallThicknessMm": float(thickness),
        }

    section = (
        params.column_section
        if member.type == "column"
        else params.rafter_section
    )
    name, height, width, web, flange = section
    return {
        "SectionName": name,
        "ProfileKind": "I",
        "OverallDepthMm": float(height),
        "OverallWidthMm": float(width),
        "WebThicknessMm": float(web),
        "FlangeThicknessMm": float(flange),
    }


def _point_on_segment(point, start, end, tolerance=1e-8):
    point = np.asarray(point, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    segment = end - start
    squared_length = float(np.dot(segment, segment))
    if squared_length <= tolerance * tolerance:
        return np.linalg.norm(point - start) <= tolerance
    position = float(np.dot(point - start, segment) / squared_length)
    if position < -tolerance or position > 1.0 + tolerance:
        return False
    closest = start + position * segment
    return np.linalg.norm(point - closest) <= tolerance


def _members_touch(first, second, tolerance=1e-8):
    """Return whether either member endpoint lies on the other centreline."""
    return any(
        (
            _point_on_segment(first.start, second.start, second.end, tolerance),
            _point_on_segment(first.end, second.start, second.end, tolerance),
            _point_on_segment(second.start, first.start, first.end, tolerance),
            _point_on_segment(second.end, first.start, first.end, tolerance),
        )
    )


def _add_connections(model, members, products):
    """Create one IfcRelConnectsElements for every touching member pair."""
    count = 0
    for first_index, second_index in combinations(range(len(members)), 2):
        first_member = members[first_index]
        second_member = members[second_index]
        if not _members_touch(first_member, second_member):
            continue

        first_product = products[first_index]
        second_product = products[second_index]
        model.create_entity(
            "IfcRelConnectsElements",
            GlobalId=ifcopenshell.guid.new(),
            Name="{}__{}".format(
                first_member.member_id, second_member.member_id
            ),
            RelatingElement=first_product,
            RelatedElement=second_product,
        )
        count += 1
    return count


def _assign_units(model):
    metre = add_si_unit(model, unit_type="LENGTHUNIT")
    square_metre = add_si_unit(model, unit_type="AREAUNIT")
    cubic_metre = add_si_unit(model, unit_type="VOLUMEUNIT")
    assign_unit(model, units=[metre, square_metre, cubic_metre])


def write_ifc(params, members, path):
    """Write IFC4 and return a ``member_id -> GlobalId`` mapping."""
    members = list(members)
    model = run("project.create_file", version="IFC4")

    project = create_entity(
        model, ifc_class="IfcProject", name="PortalFrame"
    )
    site = create_entity(model, ifc_class="IfcSite", name="Site")
    building = create_entity(
        model, ifc_class="IfcBuilding", name="Building"
    )
    storey = create_entity(
        model, ifc_class="IfcBuildingStorey", name="GroundFloor"
    )
    _assign_units(model)

    run(
        "aggregate.assign_object",
        model,
        products=[site],
        relating_object=project,
    )
    run(
        "aggregate.assign_object",
        model,
        products=[building],
        relating_object=site,
    )
    run(
        "aggregate.assign_object",
        model,
        products=[storey],
        relating_object=building,
    )

    model_context = run(
        "context.add_context", model, context_type="Model"
    )
    body_context = run(
        "context.add_context",
        model,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model_context,
    )

    profile_cache = {}
    products = []
    products_by_type = defaultdict(list)
    representative_by_type = {}
    guid_by_member_id = {}

    for member in members:
        x0, y0, z0 = member.start
        x1, y1, z1 = member.end
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        length = float(np.sqrt(dx * dx + dy * dy + dz * dz))
        direction_ifc = (dx, dz, dy)
        origin_ifc = (x0, z0, y0)

        profile_key = (member.type, member.section_name)
        profile = profile_cache.get(profile_key)
        if profile is None:
            profile = _create_profile(model, member, params)
            profile_cache[profile_key] = profile

        product = create_entity(
            model,
            ifc_class=IFC_CLASS_BY_MEMBER_TYPE[member.type],
            name=member.section_name,
        )
        product.Description = member.role
        product.ObjectType = member.role
        product.Tag = member.member_id

        representation = run(
            "geometry.add_profile_representation",
            model,
            context=body_context,
            profile=profile,
            depth=length,
        )
        run(
            "geometry.assign_representation",
            model,
            product=product,
            representation=representation,
        )
        run(
            "geometry.edit_object_placement",
            model,
            product=product,
            matrix=_build_placement(direction_ifc, origin_ifc),
        )

        member_pset = add_pset(
            model, product=product, name=MEMBER_PSET
        )
        edit_pset(
            model,
            pset=member_pset,
            properties={
                "MemberId": member.member_id,
                "Role": member.role,
                "SectionName": member.section_name,
            },
        )

        type_key = (member.type, member.role, member.section_name)
        products_by_type[type_key].append(product)
        representative_by_type[type_key] = member
        products.append(product)
        guid_by_member_id[member.member_id] = product.GlobalId

    type_objects = []
    for type_key, related_products in products_by_type.items():
        member_type, role, section_name = type_key
        type_object = create_entity(
            model,
            ifc_class=IFC_TYPE_CLASS_BY_MEMBER_TYPE[member_type],
            name="{}:{}".format(role, section_name),
        )
        type_object.ElementType = role
        type_pset = add_pset(
            model, product=type_object, name=TYPE_PSET
        )
        type_properties = _section_properties(
            representative_by_type[type_key], params
        )
        type_properties["Role"] = role
        edit_pset(
            model,
            pset=type_pset,
            properties=type_properties,
        )
        assign_type(
            model,
            related_objects=related_products,
            relating_type=type_object,
            should_map_representations=False,
        )
        type_objects.append(type_object)

    steel = add_material(
        model,
        name="Structural Steel",
        category="Steel",
        description="Generic structural steel; grade not specified",
    )
    assign_material(
        model,
        products=products + type_objects,
        type="IfcMaterial",
        material=steel,
    )

    run(
        "spatial.assign_container",
        model,
        products=products,
        relating_structure=storey,
    )
    _add_connections(model, members, products)

    model.write(path)
    return guid_by_member_id
