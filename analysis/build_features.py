#!/usr/bin/env python3
"""把 dataset 扫成一张特征表。

只读每个样本的 ``detail_model.json`` / ``engineering/annotations.json`` /
``geometry_check.json`` 和目录里的文件体积，不碰 628 MB 的 ``metadata.json``。

输出（默认写到 ``analysis/``）：

* ``features.csv``      每个样本一行，约 120 列
* ``members.csv.gz``    每个构件一行（role / 截面 / 长度 / 质量），供长度分布类图使用
* ``columns.json``      列名到中文说明的映射，报告里用

用法::

    python analysis/build_features.py dataset_500
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

RHO_STEEL = 7850.0  # kg/m3

# 有截面的杆件 role（这些的 "长度" 是沿轴线的真实长度）
PROFILE_ROLES = {
    'main_column', 'rafter', 'roof_purlin', 'wall_girt', 'gable_post',
    'gable_girt', 'door_jamb', 'door_header', 'eave_strut', 'ridge_strut',
    'fly_brace', 'wall_brace', 'roof_brace',
}
# 主要 role，其余归入 other
MAJOR_ROLES = [
    'main_column', 'rafter', 'roof_purlin', 'wall_girt', 'gable_post',
    'gable_girt', 'door_jamb', 'door_header', 'base_plate', 'column_stiffener',
    'purlin_cleat', 'wall_cleat', 'eaves_end_plate', 'apex_end_plate',
    'bolt', 'brace_gusset', 'eave_strut', 'ridge_strut', 'fly_brace',
    'wall_brace', 'roof_brace', 'gable_top_tie',
]
MAJOR_CONN_KINDS = [
    'column_base', 'eaves_column_face', 'eaves_rafter_end', 'apex_rafter_end',
    'apex_plate_pair', 'purlin_seat', 'rafter_seat', 'wall_rail_seat',
    'column_wall_seat', 'gable_post_top', 'gable_roof_tie', 'gable_base',
    'door_header_face', 'gable_rail_face', 'fitted_stiffener',
    'bolt_bearing_face', 'shared_corner_base', 'bracing_fitted_face',
]
MAJOR_JOINT_KINDS = ['roof_web_cleat', 'wall_web_cleat', 'eaves_end_plate',
                     'ridge_end_plate', 'gable_post_top']
MAJOR_BRACE_KINDS = ['wall_x_diagonal', 'roof_x_diagonal', 'fly_brace']
ARTIFACTS = ['model.ifc', 'detail_model.json', 'geometry_check.json',
             'views.json', 'plan.png', 'plan.svg', 'front_elevation.png',
             'front_elevation.svg', 'side_elevation.png', 'side_elevation.svg',
             'axonometric.png', 'axonometric.svg']


def profile_area(p: dict) -> float:
    """截面（或任意多边形）面积，m^2。"""
    kind = p['kind']
    if kind == 'I':
        d, b, tw, tf = p['dimensions']
        return 2 * b * tf + (d - 2 * tf) * tw
    if kind == 'RHS':
        d, b, t = p['dimensions']
        return 2 * t * (d + b) - 4 * t * t
    if kind == 'C':
        d, b, c, t = p['dimensions']
        return t * (d + 2 * b - 2 * t + 2 * c)
    if kind == 'CHS':
        r, w = p['radius'], p['wall']
        return math.pi * (r * r - (r - w) ** 2)
    if kind == 'circle':
        return math.pi * p['radius'] ** 2
    if kind == 'polygon':
        q = p['polygon']
        s = 0.0
        for i in range(len(q)):
            x1, y1 = q[i]
            x2, y2 = q[(i + 1) % len(q)]
            s += x1 * y2 - x2 * y1
        return abs(s) / 2.0
    raise ValueError(f'未知 primitive kind: {kind}')


def dist(a, b) -> float:
    return math.dist(a, b)


def scan_dirs(sample_dir: Path):
    """返回 (文件数, 总字节, 各扩展名字节数, 缺失的关键产物)。"""
    n_files = 0
    total = 0
    by_ext = Counter()
    by_dir = Counter()
    for root, _dirs, files in os.walk(sample_dir):
        rel = Path(root).relative_to(sample_dir)
        for name in files:
            n_files += 1
            try:
                size = (Path(root) / name).stat().st_size
            except OSError:
                size = 0
            total += size
            by_ext[Path(name).suffix.lower()] += size
            by_dir[str(rel)] += size
    return n_files, total, by_ext, by_dir


def features_one(sample_dir: Path) -> tuple[dict, list] | None:
    model_path = sample_dir / 'detail_model.json'
    if not model_path.is_file():
        return None
    model = json.loads(model_path.read_text(encoding='utf-8'))
    params = model['params']
    layout = model.get('layout', {}) or {}
    rules = model.get('detail_rules', {}) or {}
    rows: dict[str, object] = {'sample_id': int(model.get('sample_id', 0))}

    # ---- 参数 ----
    span = float(params['span'])
    eave = float(params['eave_height'])
    slope = float(params['roof_slope'])
    length = float(params['length_m'])
    ridge = float(params['ridge_height'])
    n_bays = int(params['n_bays'])
    rows.update(
        span=span, eave_height=eave, ridge_height=ridge, roof_slope=slope,
        bay_spacing=float(params['bay_spacing']), n_bays=n_bays,
        n_frames=n_bays + 1, length_m=length,
        n_purlins_per_slope=int(params['n_purlins_per_slope']),
        roof_rows_per_slope=int(rules.get('roof_rows_per_slope', 0)),
        span_over_eave=span / eave,
        footprint_m2=span * length,
        roof_area_m2=span * length * math.sqrt(1 + slope * slope),
        ridge_residual_m=ridge - (eave + span / 2 * slope),
        column_section=params['column_section'],
        rafter_section=params['rafter_section'],
        purlin_section=params['purlin_section'],
    )

    # ---- 构件 / 连接 / 节点组 / 支撑 ----
    members = model['members']
    role_cnt: Counter = Counter()
    type_cnt: Counter = Counter()
    mass_role: Counter = Counter()
    # 优先用 IFC 实体体积（geometry_check.json 里逐构件给出），
    # 拿不到时退化成"截面面积 x 挤出长度"的估算。
    gc_path = sample_dir / 'geometry_check.json'
    gc = json.loads(gc_path.read_text(encoding='utf-8')) if gc_path.is_file() else {}
    volumes = {k: float(v.get('volume_m3', 0.0))
               for k, v in (gc.get('parts') or {}).items()}
    n_prims = 0
    member_rows = []
    n_volume_based = 0
    for m in members:
        role_cnt[m['role']] += 1
        type_cnt[m['type']] += 1
        n_prims += len(m['primitives'])
        vol = volumes.get(m['id'])
        if vol is not None:
            n_volume_based += 1
        else:
            vol = sum(profile_area(p) * p['depth'] for p in m['primitives'])
        kg = vol * RHO_STEEL
        mass_role[m['role']] += kg
        member_rows.append((rows['sample_id'], m['role'], m['type'],
                            m['section'], dist(m['start'], m['end']), kg,
                            vol, len(m['primitives'])))
    rows['mass_source_volume_share'] = (
        round(n_volume_based / len(members), 4) if members else 0.0)
    rows['members_total'] = len(members)
    rows['primitives_total'] = n_prims
    for r in MAJOR_ROLES:
        rows[f'n_{r}'] = role_cnt.get(r, 0)
        rows[f'mass_{r}'] = round(mass_role.get(r, 0.0), 3)
    rows['n_other_roles'] = sum(v for k, v in role_cnt.items() if k not in MAJOR_ROLES)
    rows['n_roles'] = len(role_cnt)
    for t in ('column', 'rafter', 'purlin', 'plate', 'fastener', 'brace'):
        rows[f'n_type_{t}'] = type_cnt.get(t, 0)

    conn_cnt: Counter = Counter()
    for c in model.get('connections', []):
        conn_cnt[c['kind']] += 1
    rows['connections_total'] = sum(conn_cnt.values())
    for k in MAJOR_CONN_KINDS:
        rows[f'nconn_{k}'] = conn_cnt.get(k, 0)

    joint_cnt: Counter = Counter()
    for g in model.get('joint_groups', []):
        joint_cnt[g['kind']] += 1
    rows['joint_groups_total'] = sum(joint_cnt.values())
    for k in MAJOR_JOINT_KINDS:
        rows[f'njoint_{k}'] = joint_cnt.get(k, 0)

    bracing = model.get('bracing', {}) or {}
    brace_cnt: Counter = Counter()
    for g in bracing.get('groups', []):
        brace_cnt[g['kind']] += 1
    rows['bracing_groups'] = sum(brace_cnt.values())
    for k in MAJOR_BRACE_KINDS:
        rows[f'nbrace_{k}'] = brace_cnt.get(k, 0)
    rows['bracing_members'] = len(bracing.get('member_ids', []) or [])

    # ---- 布局 ----
    doors = layout.get('doors', []) or []
    rows['n_doors'] = len(doors)
    rows['door_width_mean'] = (
        sum(d['width_m'] for d in doors) / len(doors) if doors else 0.0)
    rows['door_width_max'] = max((d['width_m'] for d in doors), default=0.0)
    rows['n_gable_posts'] = sum(len(v) for v in (layout.get('gable_posts_m') or {}).values())
    girt = layout.get('wall_girt_levels_m') or {}
    rows['wall_girt_levels'] = len(girt.get('left', []))
    rows['n_transverse_axes'] = len(layout.get('transverse_axes_m', []))
    sec = layout.get('sections', {}) or {}
    gable_post_sec = sec.get('gable_post')
    rows['gable_post_width_mm'] = float(gable_post_sec[1]) if gable_post_sec else 0.0

    # ---- 工程量 ----
    total = sum(mass_role.values())
    rows['mass_total_kg'] = round(total, 3)
    rows['mass_per_m2_footprint'] = round(total / rows['footprint_m2'], 3)
    rows['mass_per_m2_roof'] = round(total / rows['roof_area_m2'], 3)
    rows['mass_per_frame_kg'] = round(total / rows['n_frames'], 3)
    profile_mass = sum(v for k, v in mass_role.items() if k in PROFILE_ROLES)
    rows['mass_profile_share'] = round(profile_mass / total, 4) if total else 0.0
    rows['mass_per_members_kg'] = round(total / len(members), 3)

    # ---- 几何检查 ----
    if gc:
        parts = gc.get('parts') or {}
        joint_check = gc.get('joint_check') or {}
        rows['gc_parts'] = len(parts)
        rows['gc_pairs_tested'] = int(gc.get('primary_boolean_pairs_tested', 0) or 0)
        rows['gc_clashes'] = len(gc.get('primary_clashes') or [])
        rows['gc_invalid_parts'] = sum(1 for v in parts.values() if not v.get('valid', True))
        rows['gc_joint_pairs'] = int(joint_check.get('boolean_pairs_tested', 0) or 0)
        rows['gc_joint_overlaps'] = len(joint_check.get('overlaps') or [])
        rows['gc_connection_gaps'] = len(joint_check.get('connection_gaps') or [])
        rows['gc_unrooted'] = len(joint_check.get('unrooted_member_ids') or [])
        rows['gc_roof_clearance_errors'] = len(joint_check.get('roof_clearance_errors') or [])
        rows['gc_ok'] = int(bool(joint_check.get('ok', False)))
    else:
        for k in ('gc_parts', 'gc_pairs_tested', 'gc_clashes', 'gc_invalid_parts',
                  'gc_joint_pairs', 'gc_joint_overlaps', 'gc_connection_gaps',
                  'gc_unrooted', 'gc_roof_clearance_errors', 'gc_ok'):
            rows[k] = 0

    # ---- 标注 ----
    ann_path = sample_dir / 'engineering' / 'annotations.json'
    if ann_path.is_file():
        ann = json.loads(ann_path.read_text(encoding='utf-8'))
        checks = ann.get('checks', {}) or {}
        sheets = ann.get('sheets', {}) or {}
        rows['ann_sheets'] = len(sheets)
        for key in ('dimension_count', 'level_count', 'text_count',
                    'text_collisions', 'text_geometry_collisions', 'outside_page'):
            rows[f'ann_{key}'] = sum(int(c.get(key, 0)) for c in checks.values())
        for view in ('front', 'side', 'plan', 'front_endwall'):
            c = checks.get(view, {}) or {}
            rows[f'ann_{view}_text'] = int(c.get('text_count', 0))
            rows[f'ann_{view}_dim'] = int(c.get('dimension_count', 0))
            rows[f'ann_{view}_level'] = int(c.get('level_count', 0))
            rows[f'ann_{view}_collide'] = int(c.get('text_collisions', 0))
            rows[f'ann_{view}_outside'] = int(c.get('outside_page', 0))
            rows[f'ann_{view}_primitives'] = len((sheets.get(view) or {}).get('primitives') or [])
    # 缺 annotations.json 时这些键直接不写；CSV 里留空 = 无此产物（不是 0）

    # ---- 文件体积 / 完整性 ----
    n_files, total_bytes, by_ext, by_dir = scan_dirs(sample_dir)
    rows['n_files'] = n_files
    rows['bytes_total'] = total_bytes
    rows['bytes_svg'] = by_ext.get('.svg', 0)
    rows['bytes_png'] = by_ext.get('.png', 0)
    rows['bytes_json'] = by_ext.get('.json', 0)
    rows['bytes_ifc'] = by_ext.get('.ifc', 0)
    rows['bytes_engineering'] = by_dir.get('engineering', 0)
    rows['bytes_joints'] = by_dir.get('joints', 0)
    rows['bytes_bracing'] = by_dir.get('bracing', 0)
    rows['bytes_endwalls'] = by_dir.get('endwalls', 0)
    rows['bytes_single_frame'] = by_dir.get('single_frame', 0)
    missing = [a for a in ARTIFACTS if not (sample_dir / a).is_file()]
    for name in ('engineering', 'joints', 'endwalls', 'single_frame', 'bracing'):
        if not (sample_dir / name).is_dir():
            missing.append(name + '/')
    rows['n_missing'] = len(missing)
    rows['missing'] = ';'.join(missing)
    return rows, member_rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset', type=Path)
    ap.add_argument('-o', '--out', type=Path, default=Path('analysis'))
    ap.add_argument('--limit', type=int, help='只扫前 N 个样本（调试用）')
    args = ap.parse_args(argv)

    sample_dirs = sorted(p for p in args.dataset.iterdir()
                         if p.is_dir() and p.name.startswith('sample_'))
    if args.limit:
        sample_dirs = sample_dirs[:args.limit]
    if not sample_dirs:
        ap.error(f'{args.dataset} 里没有 sample_XXXX')

    args.out.mkdir(parents=True, exist_ok=True)
    rows_all, member_rows_all = [], []
    for i, sd in enumerate(sample_dirs, 1):
        got = features_one(sd)
        if got is None:
            print(f'  跳过 {sd.name}（缺 detail_model.json）', file=sys.stderr)
            continue
        rows_all.append(got[0])
        member_rows_all.extend(got[1])
        if i % 50 == 0 or i == len(sample_dirs):
            print(f'  {i}/{len(sample_dirs)}', flush=True)

    # 列顺序：固定列在前，新增列按出现顺序追加，方便肉眼对比
    cols: list[str] = []
    for r in rows_all:
        for k in r:
            if k not in cols:
                cols.append(k)
    with (args.out / 'features.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore', restval='')
        w.writeheader()
        w.writerows(rows_all)

    with gzip.open(args.out / 'members.csv.gz', 'wt', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['sample_id', 'role', 'type', 'section', 'length_m',
                    'mass_kg', 'volume_m3', 'n_primitives'])
        w.writerows(member_rows_all)

    print(f'\\n样本 {len(rows_all)} 行 x {len(cols)} 列 -> {args.out/"features.csv"}')
    print(f'构件 {len(member_rows_all)} 行 -> {args.out/"members.csv.gz"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
