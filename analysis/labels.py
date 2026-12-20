#!/usr/bin/env python3
"""检测标签（COCO）的描述性分析，F 模块。

读 ``dataset_500/training_labels/`` 下的 ``manifest.json`` / ``categories.json`` /
``coco_instances.json`` 与逐样本 ``samples/*.json``，出 4 张图并写
``labels_summary.json``。

用法::

    python analysis/labels.py [training_labels 目录]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plots import PALETTE, ROOT, annotate_n, save, setup_font

VIEW_ORDER = ['clean_plan', 'clean_front', 'clean_side',
              'engineering_plan', 'engineering_front', 'engineering_side']
VIEW_LABEL = {'clean_plan': '平面', 'clean_front': '正立面', 'clean_side': '侧立面',
              'engineering_plan': '平面', 'engineering_front': '正立面',
              'engineering_side': '侧立面'}
REASON_ZH = {'no_visible_edges': '无可见边',
             'below_min_visible_length': '可见长度过短',
             'below_min_box_side': '包围盒过小'}
STATE_ZH = {'visible': '有可见边', 'hidden_only': '仅隐藏边',
            'no_projected_edges': '无投影边'}


def load(tl: Path):
    manifest = json.loads((tl / 'manifest.json').read_text(encoding='utf-8'))
    cats = json.loads((tl / 'categories.json').read_text(encoding='utf-8'))
    coco = json.loads((tl / 'coco_instances.json').read_text(encoding='utf-8'))
    return manifest, cats, coco


def scan_samples(tl: Path, limit: int | None = None):
    """逐样本读 components，累计可见性/忽略原因/边长。"""
    files = sorted((tl / 'samples').glob('*.json'))
    if limit:
        files = files[:limit]
    state = Counter()
    reason = Counter()
    edge_len = defaultdict(list)   # role -> visible edge length (px)
    for f in files:
        d = json.loads(f.read_text(encoding='utf-8'))
        for view in d['views']:
            for c in view['components']:
                state[c['visibility']] += 1
                if not c['detection_eligible']:
                    reason[c['ignore_reason']] += 1
                if c['visibility'] == 'visible':
                    edge_len[c['role']].append(c['visible_edge_length_px'])
    return state, reason, edge_len, len(files)


def fig17_categories(coco, cats, manifest):
    inst = Counter(a['category_id'] for a in coco['annotations'])
    zh = {c['id']: c['name_zh'] for c in cats}
    order = [cid for cid, _ in inst.most_common()]
    top = order[:15]
    other = sum(inst[c] for c in order[15:])
    names = [zh[c] for c in top] + (['其余类别'] if other else [])
    vals = [inst[c] for c in top] + ([other] if other else [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.6),
                                   gridspec_kw={'width_ratios': [1.15, 1]})
    y = np.arange(len(vals))[::-1]
    colors = (PALETTE * 3)[:len(vals) - 1] + ['#BBBBBB']
    ax1.barh(y, vals, color=colors, height=0.68, edgecolor='white', linewidth=0.6)
    total = sum(vals)
    for yi, v in zip(y, vals):
        ax1.text(v + total * 0.012, yi, f'{v:,}  ({v / total * 100:.1f}%)',
                 va='center', fontsize=7.5, color='#333333')
    ax1.set_yticks(y, names)
    ax1.set_xlabel('检测实例数（可见包围盒）')
    ax1.set_xlim(0, max(vals) * 1.30)
    ax1.grid(axis='y', visible=False)
    ax1.set_title(f'(a) 类别分布（共 {total:,} 个实例）', fontsize=9.5)

    # (b) 两种渲染（干净 / 标注图纸）的实例数差异
    img_df = pd.DataFrame(coco['images'])
    ann_df = pd.DataFrame(coco['annotations'])
    per_img = ann_df.groupby('image_id').size()
    img_df['n'] = img_df['id'].map(per_img).fillna(0).astype(int)
    wide = img_df.pivot(index='sample_key', columns='view', values='n')
    edges = [0, 1, 5, 10, 20, 10 ** 9]
    labs = ['0', '1–4', '5–9', '10–19', '≥20']
    x = np.arange(len(labs))
    width = 0.26
    zero_frac = {}
    for i, (fam, zh) in enumerate((('plan', '平面'), ('front', '正立面'), ('side', '侧立面'))):
        d = (wide[f'engineering_{fam}'] - wide[f'clean_{fam}']).dropna()
        zero_frac[zh] = int((d == 0).sum())
        counts = np.histogram(d, bins=edges)[0]
        ax2.bar(x + (i - 1) * width, counts, width, label=zh, color=PALETTE[i],
                edgecolor='white', linewidth=0.6)
    ax2.set_xticks(x, labs)
    ax2.set_xlabel('每样本实例数差（标注图纸 - 干净视图）')
    ax2.set_ylabel('样本数')
    ax2.legend(title='视图', ncol=3, loc='upper right', fontsize=7.5, title_fontsize=7.5)
    ax2.set_title('(b) 两种渲染的实例数差异', fontsize=9.5)
    fig.suptitle(f'图 17  检测标签规模（{manifest["image_count"]:,} 幅图 · '
                 f'{manifest["detection_count"]:,} 个实例）', y=1.02, fontsize=11)
    fig.text(0.5, -0.02, '注：标签由构件投影边生成，两种渲染的标签集合几乎相同；'
             '差 = 0 的样本：' + '，'.join(f'{k} {v}/500' for k, v in zero_frac.items()) +
             '。差异来自像素尺度不同导致 2 px 阈值附近的构件翻转',
             ha='center', fontsize=7, color='#666666')
    fig.tight_layout()
    return save(fig, 'fig17_label_categories.png')


def fig18_reasons(state, reason, n_samples):
    from matplotlib.ticker import FuncFormatter
    thousands = FuncFormatter(lambda v, pos: f'{v:,.0f}')
    vis = state.get('visible', 0)
    hidden = state.get('hidden_only', 0)
    noedge = state.get('no_projected_edges', 0)
    tot = vis + hidden + noedge
    short = reason.get('below_min_visible_length', 0)
    small = reason.get('below_min_box_side', 0)
    eligible = tot - hidden - short - small

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 4.6),
                                   gridspec_kw={'height_ratios': [1, 1]})
    items = [(lab, v) for lab, v in
             (('有可见边', vis), ('仅隐藏边', hidden), ('无投影边', noedge)) if v > 0]
    ax1.barh(range(len(items)), [v for _, v in items],
             color=[PALETTE[2], PALETTE[4], PALETTE[7]][:len(items)], height=0.5)
    ax1.set_yticks(range(len(items)), [k for k, _ in items])
    for i, (_, v) in enumerate(items):
        ax1.text(v + tot * 0.008, i, f'{v:,}  ({v / tot * 100:.1f}%)', va='center', fontsize=8)
    ax1.set_xlim(0, tot * 1.30)
    ax1.xaxis.set_major_formatter(thousands)
    ax1.grid(axis='y', visible=False)
    ax1.set_xlabel('构件 × 视图 记录数')
    ax1.set_title(f'(a) 投影可见性（{n_samples} 个样本 × 6 个视图，共 {tot:,} 条记录）',
                  fontsize=9.5)

    segs = [('可用检测实例', eligible, PALETTE[2]),
            ('可见但过短', short, PALETTE[4]),
            ('仅隐藏边（无可见边）', hidden, '#BBBBBB')]
    left = 0.0
    for lab, v, color in segs:
        ax2.barh([0], [v], left=left, color=color, height=0.42, edgecolor='white', linewidth=0.8)
        if v / tot > 0.02:
            ax2.text(left + v / 2, 0, f'{v:,}\n{v / tot * 100:.1f}%', ha='center', va='center',
                     fontsize=8, color='white' if color not in ('#BBBBBB', PALETTE[4]) else '#333333')
        left += v
    ax2.set_yticks([])
    ax2.set_xlim(0, tot)
    ax2.xaxis.set_major_formatter(thousands)
    ax2.set_xlabel('构件 × 视图 记录数')
    ax2.set_title(f'(b) 检测可用性拆分：阈值 {2} px 可见长度 / {1} px 最小边长', fontsize=9.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec='white') for _, _, c in segs]
    ax2.legend(handles, [lab for lab, _, _ in segs], ncol=3, loc='upper center',
               bbox_to_anchor=(0.5, -0.42), fontsize=7.5)
    for ax in (ax1, ax2):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle('图 18  可见性与检测可用性', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig18_label_visibility.png')


def fig19_bbox(coco, cats):
    ann = coco['annotations']
    w = np.array([a['bbox'][2] for a in ann], float)
    h = np.array([a['bbox'][3] for a in ann], float)
    cfg_max = 20000.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0),
                                   gridspec_kw={'width_ratios': [1.1, 1]})
    from matplotlib.colors import LogNorm
    hb = ax1.hexbin(w, h, gridsize=45, cmap='Blues', xscale='log', yscale='log',
                    mincnt=1, norm=LogNorm(vmin=1, vmax=cfg_max), linewidths=0.15, edgecolors='white')
    ax1.set_xlabel('包围盒宽 (px，对数轴)')
    ax1.set_ylabel('包围盒高 (px，对数轴)')
    ax1.set_title('(a) 包围盒尺寸分布（可见边）', fontsize=9.5)
    cb = fig.colorbar(hb, ax=ax1, pad=0.02)
    cb.set_label('实例数 / 网格')

    area = w * h
    zh = {c['id']: c['name_zh'] for c in cats}
    by_cat = defaultdict(list)
    for a in ann:
        by_cat[a['category_id']].append(a['bbox'][2] * a['bbox'][3])
    order = sorted(by_cat, key=lambda c: -len(by_cat[c]))[:12]
    med = [float(np.median(by_cat[c])) for c in order]
    y = np.arange(len(order))[::-1]
    colors = (PALETTE * 2)[:len(order) - 1] + ['#BBBBBB']
    ax2.barh(y, med, color=colors, height=0.66, edgecolor='white', linewidth=0.6)
    ax2.set_xscale('log')
    ax2.set_yticks(y, [zh[c] for c in order])
    ax2.set_xlabel('包围盒面积中位数 (px²，对数轴)')
    ax2.grid(axis='y', visible=False)
    ax2.set_title('(b) 各类别实例的包围盒大小', fontsize=9.5)
    fig.suptitle(f'图 19  包围盒几何：中位面积 {np.median(area):.0f} px²，'
                 f'P95 {np.percentile(area, 95):.0f} px²', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig19_label_bbox.png')


def fig20_edges(edge_len):
    roles = [('roof_purlin', '屋面檩条'), ('bolt', '螺栓'), ('purlin_cleat', '檩托板'),
             ('main_column', '主柱'), ('rafter', '屋面梁'), ('wall_girt', '墙梁')]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    data, labels = [], []
    for role, zh in roles:
        v = np.asarray(edge_len.get(role, []), float)
        if len(v) < 50:
            continue
        data.append(v)
        labels.append(f'{zh}\n(n={len(v):,})')
    bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                    medianprops=dict(color='#222222', lw=1.1))
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor('#333333')
        patch.set_linewidth(0.7)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7.5)
    ax.set_yscale('log')
    ax.set_ylabel('可见边总长 (px，对数轴)')
    ax.set_title('图 20  主要类别的可见边长度分布', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig20_label_edge_length.png')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('training_labels', nargs='?', type=Path,
                    default=ROOT.parent / 'dataset_500' / 'training_labels')
    args = ap.parse_args(argv)
    setup_font()
    tl = args.training_labels
    manifest, cats, coco = load(tl)
    print(f'图像 {manifest["image_count"]:,} · 实例 {manifest["detection_count"]:,} · '
          f'类别 {manifest["category_count"]}')

    state, reason, edge_len, n_samples = scan_samples(tl)
    print(f'扫描 {n_samples} 个 samples/*.json')

    fig17_categories(coco, cats, manifest)
    fig18_reasons(state, reason, n_samples)
    fig19_bbox(coco, cats)
    fig20_edges(edge_len)

    zh = {c['id']: c['name_zh'] for c in cats}
    inst = Counter(a['category_id'] for a in coco['annotations'])
    per_img = Counter(a['image_id'] for a in coco['annotations'])
    area_by_cat = defaultdict(list)
    for a in coco['annotations']:
        area_by_cat[a['category_id']].append(a['bbox'][2] * a['bbox'][3])
    summary = {
        'n_images': manifest['image_count'],
        'n_instances': manifest['detection_count'],
        'n_categories_used': len(inst),
        'n_categories_defined': len(cats),
        'n_samples': n_samples,
        'thresholds': manifest['thresholds'],
        'views_per_sample': int(np.mean(list(Counter(i['sample_key'] for i in coco['images']).values()))),
        'instances_per_image': {'median': float(np.median(list(per_img.values()))),
                                'p5': float(np.percentile(list(per_img.values()), 5)),
                                'p95': float(np.percentile(list(per_img.values()), 95)),
                                'max': int(max(per_img.values()))},
        'category_counts': {zh[c]: int(n) for c, n in inst.most_common()},
        'category_median_area': {zh[c]: float(np.median(area_by_cat[c])) for c in inst},
        'visibility': {k: int(state.get(k, 0)) for k in
                       ('visible', 'hidden_only', 'no_projected_edges')},
        'ignore_reasons': dict(reason),
        'eligible_total': int(sum(state.values()) - sum(reason.values())),
        'total_component_view_records': int(sum(state.values())),
        'median_edge_length_px': {r: float(np.median(v)) for r, v in edge_len.items() if v},
    }
    (ROOT / 'labels_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('汇总 -> labels_summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
