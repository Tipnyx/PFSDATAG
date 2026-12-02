# -*- coding: utf-8 -*-
"""
generator.py — 门式刚架随机参数生成 + 构件三维坐标计算

不依赖 matplotlib / ifcopenshell，只依赖 numpy + config。
"""

import hashlib
import random
from portal_bim.config import (
    H_SECTION_TABLE, C_SECTION_TABLE,
    PortalFrameParams, Member,
)


# ============================================================================
# 随机参数生成
# ============================================================================

def random_h_section():
    """从 H 型钢截面库中随机选取一个"""
    return random.choice(H_SECTION_TABLE)

def random_c_section():
    """从 C 型钢截面库中随机选取一个"""
    return random.choice(C_SECTION_TABLE)

def generate_params():
    """
    随机生成一组门式刚架参数。
    要改参数范围就在这里改各 range / uniform 的边界。
    """
    span = round(random.uniform(12, 36), 1)
    slope = round(random.uniform(0.05, 0.15), 3)  # 5%~15%，与开题报告 3.2 的采样区间一致
    eave_h = round(random.uniform(4.5, 10), 1)   # detailed 模板下界为 4.5 m
    # span 最多 1 位小数，slope 最多 3 位小数；保留 5 位足以避免破坏坡度真值。
    ridge_h = round(eave_h + span / 2 * slope, 5)
    bay = round(random.uniform(4.0, 8.0), 1)
    n_bays = random.randint(3, 8)                 # 3~8 柱间 → 4~9 榀，与报告一致
    n_purlins = random.randint(4, 10)
    return PortalFrameParams(
        span=span, eave_height=eave_h, ridge_height=ridge_h,
        roof_slope=slope, bay_spacing=bay, n_bays=n_bays,
        column_section=random_h_section(),
        rafter_section=random_h_section(),
        purlin_section=random_c_section(),
        n_purlins_per_slope=n_purlins,
    )


# ============================================================================
# 构件几何计算 —— 这部分决定了所有构件的 3D 坐标
# ============================================================================

def compute_members(p):
    """
    根据参数 p 计算所有构件的起止点坐标。
    返回 Member 列表，后续的图纸和 IFC 都基于这个列表生成。

    坐标系约定（内部模型）：
      X = 纵向（建筑长度方向）
      Y = 高度方向（竖向，地面 Y=0）
      Z = 横向（跨度方向）
    """
    members = []
    half_span = p.span / 2
    ridge_h = p.ridge_height

    # --- 柱（Columns）---
    # 每列（纵向）有两根柱：左侧 (z < 0) 和右侧 (z > 0)
    # 柱从地面 (y=0) 到檐口高度 (y=eave_height)
    for row in range(p.n_bays + 1):
        x = row * p.bay_spacing
        for z_sign in (-1, 1):
            z = z_sign * half_span
            members.append(Member(
                type="column",
                start=[x, 0.0, z],
                end=[x, p.eave_height, z],
                section_name=p.column_section[0],
                role="main_column",
            ))

    # --- 梁（Rafters）---
    # 每列有两根梁，从檐口斜向上到屋脊
    for row in range(p.n_bays + 1):
        x = row * p.bay_spacing
        for z_sign in (-1, 1):
            z_eave = z_sign * half_span
            members.append(Member(
                type="rafter",
                start=[x, p.eave_height, z_eave],
                end=[x, ridge_h, 0.0],               # 屋脊处 z=0
                section_name=p.rafter_section[0],
                role="rafter",
            ))

    # --- 屋面檩条 ---
    # 沿屋面斜坡均匀分布，每跨之间水平放置
    # i=0 是屋檐处；左右坡面循环不含屋脊，屋脊檩条随后单独生成一次。
    for z_sign in (-1, 1):
        for i in range(0, p.n_purlins_per_slope):
            frac = i / p.n_purlins_per_slope
            y = p.eave_height + frac * (ridge_h - p.eave_height)
            z = z_sign * half_span * (1 - frac)
            for row in range(p.n_bays):
                x0 = row * p.bay_spacing
                x1 = (row + 1) * p.bay_spacing
                members.append(Member(
                    type="purlin",
                    start=[x0, y, z],
                    end=[x1, y, z],
                    section_name=p.purlin_section[0],
                    role="eave_purlin" if i == 0 else "roof_purlin",
                ))

    # 两个坡面在屋脊处汇合，因此每跨只能有一根屋脊檩条。
    for row in range(p.n_bays):
        x0 = row * p.bay_spacing
        x1 = (row + 1) * p.bay_spacing
        members.append(Member(
            type="purlin",
            start=[x0, ridge_h, 0.0],
            end=[x1, ridge_h, 0.0],
            section_name=p.purlin_section[0],
            role="ridge_purlin",
        ))

    # --- 墙面檩条（侧立面，沿 X 方向，柱间连接）---
    # 左右两侧各一排。檐口位置已由屋面檩条占用，不再重复生成墙面顶部檩条。
    n_wall_purlins = 3
    wall_heights = [
        p.eave_height * i / n_wall_purlins
        for i in range(1, n_wall_purlins)
    ]
    for z_sign in (-1, 1):
        z = z_sign * half_span
        for y in wall_heights:
            for row in range(p.n_bays):
                x0 = row * p.bay_spacing
                x1 = (row + 1) * p.bay_spacing
                members.append(Member(
                    type="purlin",
                    start=[x0, y, z],
                    end=[x1, y, z],
                    section_name=p.purlin_section[0],
                    role="wall_girt",
                ))

    # --- 正/背立面横檩 ---
    # 端墙需要额外保留一根檐口高度的全宽顶部横檩。它沿 Z 方向放置，
    # 不会与沿 X 方向的屋面边檩重叠。
    gable_heights = [*wall_heights, p.eave_height]
    # 横跨 -half_span 到 +half_span，但如果横檩在门框高度范围内则断开门洞
    door_width = min(4.0, half_span * 0.6)
    door_top = p.eave_height * 0.9
    for x_end in (0.0, p.n_bays * p.bay_spacing):
        for y in gable_heights:
            if y <= door_top:
                # 横檩高度在门框内 → 分成左右两段，绕过门洞
                for (z0, z1) in [(-half_span, -door_width/2), (door_width/2, half_span)]:
                    members.append(Member(
                        type="purlin",
                        start=[x_end, y, z0],
                        end=[x_end, y, z1],
                        section_name=p.purlin_section[0],
                        role="gable_girt",
                    ))
            else:
                # 横檩高于门框 → 直接贯穿
                members.append(Member(
                    type="purlin",
                    start=[x_end, y, -half_span],
                    end=[x_end, y, half_span],
                    section_name=p.purlin_section[0],
                    role="gable_girt",
                ))

    # --- 门框（正立面 + 背立面）---
    door_width = min(4.0, half_span * 0.6)
    door_top = p.eave_height * 0.9   # 门梁拉到柱高的 90%
    for x_end in (0.0, p.n_bays * p.bay_spacing):
        for dz in (-door_width/2, door_width/2):
            members.append(Member(
                type="column",
                start=[x_end, 0.0, dz],
                end=[x_end, door_top, dz],
                section_name=p.column_section[0],
                role="door_jamb",
            ))
            members.append(Member(
                type="column",
                start=[x_end, door_top, dz],
                end=[x_end, p.eave_height, dz],
                section_name=p.column_section[0],
                role="door_jamb",
            ))
        members.append(Member(
            type="rafter",
            start=[x_end, door_top, -door_width/2],
            end=[x_end, door_top, door_width/2],
            section_name=p.rafter_section[0],
            role="door_header",
        ))

    _assign_member_ids(members)
    _validate_unique_members(members)
    return members


def _member_geometry_key(member, precision=9):
    """构造与端点方向无关的构件几何键。"""
    start = tuple(round(float(value), precision) for value in member.start)
    end = tuple(round(float(value), precision) for value in member.end)
    first, second = sorted((start, end))
    return member.type, member.section_name, first, second


def _validate_unique_members(members):
    """发现完全重叠的同类同截面构件时立即失败。"""
    seen = {}
    duplicates = []
    for index, member in enumerate(members):
        key = _member_geometry_key(member)
        if key in seen:
            duplicates.append((seen[key], index))
        else:
            seen[key] = index

    if duplicates:
        raise ValueError(
            "duplicate members detected at index pairs: {}".format(duplicates)
        )


def _assign_member_ids(members):
    """根据角色、截面和规范化几何生成不受列表顺序影响的稳定 ID。"""
    seen_ids = set()
    for member in members:
        geometry_key = _member_geometry_key(member)
        identity = repr((member.role, geometry_key)).encode("utf-8")
        digest = hashlib.sha1(identity).hexdigest()[:12]
        member.member_id = "{}_{}".format(member.role, digest)
        if member.member_id in seen_ids:
            raise ValueError("duplicate member ID: {}".format(member.member_id))
        seen_ids.add(member.member_id)
