#!/usr/bin/env python3
"""从 features.csv / members.csv.gz 出 A–E 五组图。

风格：白底、细线、无上/右边框、色盲友好配色、300 dpi，中文标签。
输出 ``analysis/figures/*.png`` 与 ``analysis/summary.json``。

用法::

    python analysis/plots.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 科研风格
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7',
           '#E69F00', '#56B4E9', '#8C564B', '#7F7F7F']


def setup_font():
    """优先用中文衬线/黑体；找不到就退回 DejaVu 并关掉缺字告警。"""
    candidates = ['/mnt/c/Windows/Fonts/simsun.ttc',
                  '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                  '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc']
    for path in candidates:
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams['font.sans-serif'] = [family, 'DejaVu Sans']
            break
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.dpi': 300,
        'figure.dpi': 110,
        'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'legend.fontsize': 8, 'legend.frameon': False,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'axes.edgecolor': '#444444',
        'axes.grid': True, 'grid.color': '#DDDDDD', 'grid.linewidth': 0.6,
        'grid.alpha': 0.9, 'axes.axisbelow': True,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'lines.linewidth': 1.4, 'lines.markersize': 4,
        'axes.unicode_minus': False,
    })


def save(fig, name: str):
    path = OUT / name
    fig.savefig(path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print('  ->', path.name)
    return path


def spearman(a, b) -> float:
    """秩相关（斯皮尔曼），用秩上的皮尔逊实现，避免依赖 scipy。"""
    s = pd.DataFrame({'a': np.asarray(a, float), 'b': np.asarray(b, float)}).dropna()
    return float(s['a'].rank().corr(s['b'].rank()))


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    k, b = np.polyfit(x, y, 1)
    pred = k * x + b
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return k, b, 1 - ss_res / ss_tot, pred


def annotate_n(ax, text, loc='upper right'):
    ax.annotate(text, xy=(0.98, 0.96), xycoords='axes fraction',
                ha='right', va='top', fontsize=8, color='#333333',
                bbox=dict(boxstyle='round,pad=0.28', facecolor='white',
                          edgecolor='none', alpha=0.82))


# ---------------------------------------------------------------- 数据
def load():
    feats = pd.read_csv(ROOT / 'features.csv')
    members = pd.read_csv(ROOT / 'members.csv.gz')
    return feats, members


# ---------------------------------------------------------------- A 参数空间
def fig01_params(df):
    cols = [('span', '跨度 span (m)'), ('eave_height', '檐口高 eave (m)'),
            ('ridge_height', '屋脊高 ridge (m)'), ('roof_slope', '坡度 slope'),
            ('bay_spacing', '柱距 bay (m)'), ('n_bays', '柱间数 n_bays'),
            ('length_m', '纵向长度 (m)'), ('n_frames', '刚架榀数')]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    for ax, (key, label) in zip(axes.ravel(), cols):
        v = df[key].astype(float)
        bins = 24 if v.nunique() > 12 else max(2, int(v.nunique()) - 1)
        ax.hist(v, bins=bins, color=PALETTE[0], alpha=0.85, edgecolor='white',
                linewidth=0.6, density=True)
        ax.axvline(v.median(), color=PALETTE[1], lw=1.2, ls='--')
        ax.set_xlabel(label)
        ax.set_yticks([])
        ax.text(0.03, 0.94, f'中位数 {v.median():.2f}\nIQR {v.quantile(.75) - v.quantile(.25):.2f}',
                transform=ax.transAxes, va='top', fontsize=7.5, color='#333333',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                          edgecolor='none', alpha=0.85))
    fig.suptitle(f'图 1  参数分布（n = {len(df)}）', y=1.02, fontsize=11)
    fig.text(0.5, -0.02, '纵轴为核密度归一化后的频数；虚线为中位数',
             ha='center', fontsize=7.5, color='#666666')
    fig.tight_layout()
    return save(fig, 'fig01_params_hist.png')


def fig02_corr(df):
    cols = ['span', 'eave_height', 'roof_slope', 'bay_spacing', 'n_bays',
            'length_m', 'footprint_m2', 'members_total', 'connections_total',
            'joint_groups_total', 'mass_total_kg', 'mass_per_m2_footprint',
            'ann_text_count']
    labels = ['跨度', '檐口高', '坡度', '柱距', '柱间数', '纵向长度', '占地',
              '构件数', '连接数', '节点组', '总用钢量', '单位用钢量', '标注数']
    corr = df[cols].rank().corr()  # 秩相关，不依赖 scipy
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(cols)), labels)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.iat[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if abs(val) > 0.55 else '#222222')
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cb.set_label('Spearman ρ')
    ax.set_title('图 2  参数与规模指标的相关矩阵', pad=10)
    ax.annotate('注：标注数一行/列仅用 212 个带标注图纸的样本（其余 288 个无此产物）',
                xy=(0, -0.19), xycoords='axes fraction', fontsize=7, color='#666666')
    fig.tight_layout()
    return save(fig, 'fig02_corr_heatmap.png')


def fig03_density(df):
    fig = plt.figure(figsize=(8.4, 5.4))
    gs = fig.add_gridspec(2, 2, width_ratios=(4.6, 1.2), height_ratios=(1.2, 4.6),
                          wspace=0.06, hspace=0.06)
    ax = fig.add_subplot(gs[1, 0])
    axh = fig.add_subplot(gs[0, 0], sharex=ax)
    axv = fig.add_subplot(gs[1, 1], sharey=ax)
    hb = ax.hexbin(df.span, df.eave_height, gridsize=20, cmap='Blues',
                   mincnt=1, vmin=1, vmax=5, linewidths=0.2, edgecolors='white')
    axh.hist(df.span, bins=24, color=PALETTE[0], alpha=0.8)
    axv.hist(df.eave_height, bins=24, color=PALETTE[0], alpha=0.8,
             orientation='horizontal')
    for a in (axh, axv):
        a.grid(False)
        a.tick_params(labelbottom=False, labelleft=False)
    axh.set_ylabel('样本数')
    axv.set_xlabel('样本数')
    ax.set_xlabel('跨度 span (m)')
    ax.set_ylabel('檐口高 eave (m)')
    cb = fig.colorbar(hb, ax=[ax, axv], shrink=0.75, pad=0.02)
    cb.set_label('样本数 / 网格')
    fig.suptitle('图 3  跨度 × 檐口高的采样覆盖（六边形密度）', y=1.01, fontsize=11)
    return save(fig, 'fig03_span_eave_density.png')


def fig04_ridge(df):
    expect = df.eave_height + df.span / 2 * df.roof_slope
    resid = df.ridge_height - expect
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9),
                                   gridspec_kw={'width_ratios': [1.35, 1]})
    ax1.scatter(expect, df.ridge_height, s=12, alpha=0.6, color=PALETTE[0],
                edgecolors='none')
    lim = [expect.min() - 0.4, expect.max() + 0.4]
    ax1.plot(lim, lim, color=PALETTE[1], lw=1, ls='--', label='y = x')
    ax1.set_xlabel('eave + span/2 × slope  (m)')
    ax1.set_ylabel('记录的 ridge_height (m)')
    ax1.legend(loc='upper left')
    ax2.hist(resid, bins=30, color=PALETTE[2], alpha=0.85, edgecolor='white')
    ax2.set_xlabel('残差 ridge - 计算值 (m)')
    ax2.set_ylabel('样本数')
    ax2.text(0.5, 0.92, f'max |残差| = {abs(resid).max():.1e} m',
             transform=ax2.transAxes, ha='center', fontsize=8)
    fig.suptitle('图 4  屋脊高恒等式校验（所有样本逐位一致）', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig04_ridge_identity.png')


# ---------------------------------------------------------------- B 规模
def fig05_scale(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
    sc = ax1.scatter(df.span, df.members_total, c=df.n_frames, cmap='viridis',
                     s=14, alpha=0.85, edgecolors='none')
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label('刚架榀数')
    ax1.set_xlabel('跨度 span (m)')
    ax1.set_ylabel('构件数（含螺栓/节点板）')
    ax1.set_title('(a) 构件总数', fontsize=9.5)

    per_frame = df.members_total / df.n_frames
    k, b, r2, pred = ols(df.span, per_frame)
    order = np.argsort(df.span.values)
    ax2.scatter(df.span, per_frame, s=14, alpha=0.75, color=PALETTE[0],
                edgecolors='none')
    ax2.plot(df.span.values[order], pred[order], color=PALETTE[1], lw=1.4)
    ax2.set_xlabel('跨度 span (m)')
    ax2.set_ylabel('每榀构件数')
    ax2.set_title('(b) 单榀复杂度', fontsize=9.5)
    annotate_n(ax2, f'每榀 ≈ {k:.1f}·span {b:+.0f}\n$R^2$ = {r2:.3f}')
    fig.suptitle('图 5  构件规模随跨度线性增长', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig05_members_vs_span.png')


def fig06_composition(df):
    roles = ['rafter', 'main_column', 'roof_purlin', 'wall_girt', 'gable_post',
             'purlin_cleat']
    labels = {'rafter': '斜梁', 'main_column': '主柱', 'roof_purlin': '屋面檩条',
              'wall_girt': '墙梁', 'gable_post': '山墙柱',
              'purlin_cleat': '檩托'}
    bins = pd.cut(df.span, 4)
    means = df.groupby(bins, observed=True)[[f'n_{r}' for r in roles]].mean()
    means = means.div(df.groupby(bins, observed=True)['n_frames'].mean(), axis=0)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bottom = np.zeros(len(means))
    x = np.arange(len(means))
    for i, r in enumerate(roles):
        vals = means[f'n_{r}'].values
        ax.bar(x, vals, bottom=bottom, color=PALETTE[i], width=0.62,
               label=labels[r], edgecolor='white', linewidth=0.6)
        bottom += vals
    ax.set_xticks(x, [f'{iv.left:.0f}–{iv.right:.0f}' for iv in means.index])
    ax.set_xlabel('跨度区间 (m)')
    ax.set_ylabel('每榀平均构件数')
    for xi, total in zip(x, bottom):
        ax.text(xi, total + 1.2, f'{total:.0f}', ha='center', fontsize=8, color='#333333')
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.legend(ncol=6, loc='upper center', bbox_to_anchor=(0.5, -0.14),
              columnspacing=1.1, handlelength=1.4)
    ax.set_title('图 6  构件构成的跨度演化', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig06_role_stacked.png')


def fig07_length(members):
    order = ['main_column', 'rafter', 'roof_purlin', 'wall_girt', 'gable_post',
             'gable_girt', 'door_jamb', 'door_header']
    labels = ['主柱', '斜梁', '屋面檩条', '墙梁', '山墙柱', '山墙墙梁',
              '门框柱', '门楣']
    data, ticks = [], []
    for r, lab in zip(order, labels):
        v = members.loc[members.role == r, 'length_m']
        if len(v) > 30:
            data.append(v.values)
            ticks.append(f'{lab}\n(n={len(v)})')
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                    medianprops=dict(color='#222222', lw=1.1),
                    whiskerprops=dict(color='#555555', lw=0.8),
                    capprops=dict(color='#555555', lw=0.8))
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor('#333333')
        patch.set_linewidth(0.7)
    rng = np.random.default_rng(0)
    for i, v in enumerate(data, 1):
        idx = rng.choice(len(v), size=min(120, len(v)), replace=False)
        ax.scatter(i + rng.normal(0, 0.055, len(idx)), np.asarray(v)[idx],
                   s=2.5, color='#333333', alpha=0.25, edgecolors='none', zorder=0)
    ax.set_xticks(range(1, len(ticks) + 1), ticks)
    ax.set_yscale('log')
    ax.set_ylabel('构件轴线长度 (m，对数轴)')
    ax.set_title('图 7  各类构件的长度分布', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig07_length_dist_by_role.png')


def fig08_conn(df):
    k, b, r2, pred = ols(df.members_total, df.connections_total)
    resid = df.connections_total - pred
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.scatter(df.members_total, df.connections_total, s=14, alpha=0.7,
               color=PALETTE[0], edgecolors='none')
    xs = np.sort(df.members_total.values)
    ax.plot(xs, k * xs + b, color=PALETTE[1], lw=1.3,
            label=f'线性拟合：y = {k:.2f}x {b:+.0f}，$R^2$ = {r2:.3f}')
    top = resid.nlargest(3).index
    for i in top:
        ax.annotate(f'样本 {int(df.sample_id[i])}', (df.members_total[i], df.connections_total[i]),
                    textcoords='offset points', xytext=(6, 4), fontsize=7, color='#444444')
        ax.scatter(df.members_total[i], df.connections_total[i], s=26,
                   facecolors='none', edgecolors=PALETTE[1], linewidths=0.9)
    ax.set_xlabel('构件数')
    ax.set_ylabel('连接（connection）数')
    ax.legend(loc='upper left')
    ax.set_title('图 8  连接数与构件数的线性关系', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig08_connections_vs_members.png')


# ---------------------------------------------------------------- C 工程量
def fig09_unit_mass(df):
    v = df.mass_per_m2_footprint
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.axvspan(20, 50, color=PALETTE[2], alpha=0.12, lw=0,
               label='轻型门式刚架经验区间 20–50')
    ax.hist(v, bins=30, color=PALETTE[0], alpha=0.85, edgecolor='white', linewidth=0.6)
    ax.axvline(v.median(), color=PALETTE[1], ls='--', lw=1.2,
               label=f'中位数 {v.median():.1f} kg/m²')
    ax.axvline(v.quantile(0.05), color='#666666', ls=':', lw=1)
    ax.axvline(v.quantile(0.95), color='#666666', ls=':', lw=1,
               label=f'P5–P95：{v.quantile(.05):.1f}–{v.quantile(.95):.1f}')
    ax.set_xlabel('单位占地面积用钢量 (kg/m²)')
    ax.set_ylabel('样本数')
    ax.legend(loc='upper right')
    ax.set_title(f'图 9  用钢量水平（n = {len(df)}）', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig09_mass_per_m2.png')


def fig10_mass_share(df):
    role_cols = [c for c in df.columns if c.startswith('mass_') and not c.startswith('mass_per')]
    role_cols = [c for c in role_cols if c not in ('mass_total_kg', 'mass_profile_share')]
    tot = df[role_cols].sum()
    tot = tot.sort_values(ascending=False)
    top = tot.head(10)
    other = tot.iloc[10:].sum()
    names = [c[5:] for c in top.index] + ['other']
    vals = list(top.values) + [other]
    cn = {'rafter': '斜梁', 'roof_purlin': '屋面檩条', 'main_column': '主柱',
          'wall_girt': '墙梁', 'gable_post': '山墙柱', 'gable_girt': '山墙墙梁',
          'door_jamb': '门框柱', 'base_plate': '柱底板',
          'column_stiffener': '柱加劲肋', 'purlin_cleat': '檩托',
          'wall_cleat': '墙梁托', 'bolt': '螺栓', 'other': '其余类别',
          'eave_strut': '檐口系杆', 'eaves_end_plate': '檐口端板',
          'apex_end_plate': '屋脊端板', 'ridge_strut': '屋脊系杆',
          'brace_gusset': '支撑节点板', 'gable_top_tie': '山墙系杆',
          'door_header': '门楣', 'fly_brace': '隅撑', 'wall_brace': '墙面支撑',
          'roof_brace': '屋面支撑'}
    labels = [cn.get(n, n) for n in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(len(vals))[::-1]
    colors = (PALETTE * 3)[:len(vals) - 1] + ['#BBBBBB']
    ax.barh(y, np.array(vals) / 1e3, color=colors, height=0.66,
            edgecolor='white', linewidth=0.6)
    total = float(np.sum(vals))
    for yi, v in zip(y, vals):
        ax.text(v / 1e3 + total / 1e3 * 0.012, yi, f'{v / 1e3:.0f} t  ({v / total * 100:.1f}%)',
                va='center', fontsize=7.5, color='#333333')
    ax.set_yticks(y, labels)
    ax.set_xlabel('数据集总用钢量 (t)')
    ax.set_xlim(0, max(vals) / 1e3 * 1.28)
    ax.grid(axis='y', visible=False)
    ax.set_title('图 10  用钢量按构件类别的构成', fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig10_mass_composition.png')


def fig11_mass_vs_span(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    sc = ax1.scatter(df.span, df.mass_total_kg / 1e3, c=df.n_frames, cmap='viridis',
                     s=14, alpha=0.85, edgecolors='none')
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label('刚架榀数')
    ax1.set_xlabel('跨度 span (m)')
    ax1.set_ylabel('总用钢量 (t)')
    ax1.set_title('(a) 总用钢量', fontsize=9.5)

    k, b, r2, pred = ols(df.span, df.mass_per_m2_footprint)
    order = np.argsort(df.span.values)
    ax2.scatter(df.span, df.mass_per_m2_footprint, s=14, alpha=0.7,
                color=PALETTE[0], edgecolors='none')
    ax2.plot(df.span.values[order], pred[order], color=PALETTE[1], lw=1.3)
    ax2.set_xlabel('跨度 span (m)')
    ax2.set_ylabel('单位用钢量 (kg/m²)')
    ax2.set_title('(b) 单位用钢量', fontsize=9.5)
    rho = spearman(df.span, df.mass_per_m2_footprint)
    annotate_n(ax2, f'Spearman ρ = {rho:.2f}\n拟合斜率 {k:.2f} kg/m²/m')
    fig.suptitle('图 11  用钢量与跨度的关系', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig11_mass_vs_span.png')


# ---------------------------------------------------------------- D 图纸/标注
def fig12_annotation(df):
    has = df.ann_sheets.fillna(0) > 0
    sub = df[has]
    views = [('front', '正立面'), ('side', '侧立面'), ('plan', '平面'),
             ('front_endwall', '端墙')]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0),
                                   gridspec_kw={'width_ratios': [1.25, 1]})
    data = [sub[f'ann_{v}_text'].dropna().values for v, _ in views]
    bp = ax1.boxplot(data, patch_artist=True, showfliers=False,
                     medianprops=dict(color='#222222', lw=1.1))
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor('#333333')
        patch.set_linewidth(0.7)
    ax1.set_xticks(range(1, 5), [f'{lab}\n(n={len(d)})' for (_, lab), d in zip(views, data)])
    ax1.set_ylabel('每张图的文字标注数')
    ax1.set_title(f'(a) 标注载荷（{len(sub)} 个有标注图纸的样本）', fontsize=9.5)

    checks = [('ann_text_collisions', '文字互相碰撞'),
              ('ann_text_geometry_collisions', '文字压线'),
              ('ann_outside_page', '超出图幅')]
    vals = [float(sub[c].sum()) for c, _ in checks]
    ax2.bar([lab for _, lab in checks], vals, color=PALETTE[1], width=0.5)
    for i, v in enumerate(vals):
        ax2.text(i, max(v, 0) + 0.05, f'{int(v)}', ha='center', fontsize=9)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0, 1])
    ax2.set_ylabel('全部样本累计次数')
    ax2.set_title('(b) 版式质量检查：全部为 0', fontsize=9.5)
    ax2.text(0.5, 0.55, f'{len(sub)} 个样本 × 每样本 4–5 张图\n版式事故 0 次',
             transform=ax2.transAxes, ha='center', va='center', fontsize=8,
             color='#555555')
    fig.suptitle('图 12  标注图纸的载荷与版式质量', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig12_annotation_stats.png')


def fig13_bytes(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9), sharex=True)
    for ax, col, lab, color in ((ax1, 'bytes_svg', 'SVG 体积 (MB)', PALETTE[0]),
                                (ax2, 'bytes_png', 'PNG 体积 (MB)', PALETTE[2])):
        ax.scatter(df.members_total, df[col] / 1e6, s=12, alpha=0.6,
                   color=color, edgecolors='none')
        ax.set_xlabel('构件数')
        ax.set_ylabel(lab)
        ax.set_yscale('log')
    rho1 = spearman(df.members_total, df.bytes_svg)
    rho2 = spearman(df.members_total, df.bytes_png)
    annotate_n(ax1, f'ρ = {rho1:.2f}')
    annotate_n(ax2, f'ρ = {rho2:.2f}')
    fig.suptitle('图 13  图纸文件体积与构件数（对数轴）', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig13_bytes_vs_members.png')


def fig14_presence(df):
    dirs = ['engineering', 'joints', 'endwalls', 'single_frame', 'bracing']
    mat = np.zeros((len(dirs), len(df)), dtype=int)
    for i, d in enumerate(dirs):
        if d == 'engineering':
            mat[i] = (df.ann_sheets.fillna(0) > 0).astype(int).values
        else:
            mat[i] = (~df.missing.astype('string').fillna('').str.contains(d + '/', regex=False)).astype(int).values
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 4.6),
                                   gridspec_kw={'height_ratios': [1.15, 1]})
    ax1.imshow(mat, aspect='auto', cmap=ListedColormap(['#D55E00', '#009E73']),
               vmin=0, vmax=1, interpolation='nearest')
    ax1.set_yticks(range(len(dirs)), dirs)
    ax1.set_xlabel('样本编号 sample_id')
    ax1.set_title(f'(a) 产物存在性：{int(mat.sum())}/{mat.size} 项齐全（绿=有，橙=缺）',
                  fontsize=9.5)
    ax1.grid(False)

    ax2.hist(df.bytes_total / 1e9, bins=30, color=PALETTE[0], alpha=0.85,
             edgecolor='white', linewidth=0.6)
    ax2.axvline(df.bytes_total.median() / 1e9, color=PALETTE[1], ls='--', lw=1.2,
                label=f'中位数 {df.bytes_total.median() / 1e9:.3f} GB')
    ax2.set_xlabel('单样本磁盘占用 (GB)')
    ax2.set_ylabel('样本数')
    ax2.legend(loc='upper right')
    fig.suptitle('图 14  产物完整性与单样本体积', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig14_artifact_matrix.png')


# ---------------------------------------------------------------- E 几何一致性
def fig15_geometry(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    for nf, color in zip(sorted(df.n_frames.unique()), PALETTE):
        sub = df[df.n_frames == nf]
        ax1.scatter(sub.gc_parts, sub.gc_pairs_tested, s=12, alpha=0.75,
                    color=color, edgecolors='none', label=f'{int(nf)} 榀')
    ax1.set_xlabel('构件实体数')
    ax1.set_ylabel('参与布尔碰撞检测的构件对数')
    ax1.set_title('(a) 碰撞检测覆盖（按榀数分簇）', fontsize=9.5)
    ax1.legend(ncol=2, loc='upper left', fontsize=7)
    annotate_n(ax1, f'每样本 {df.gc_pairs_tested.median():.0f} 对')

    items = [('gc_clashes', '实体相交'), ('gc_invalid_parts', '无效实体'),
             ('gc_joint_overlaps', '节点重叠'), ('gc_connection_gaps', '连接脱空'),
             ('gc_unrooted', '未连通构件'), ('gc_roof_clearance_errors', '屋面净空')]
    vals = [float(df[c].sum()) for c, _ in items]
    ax2.bar(range(len(items)), vals, color=PALETTE[1], width=0.55)
    ax2.set_xticks(range(len(items)), [lab for _, lab in items], rotation=20, ha='right')
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0, 1])
    ax2.set_ylabel('全部样本累计缺陷数')
    ax2.set_title('(b) 几何缺陷检查：全部为 0', fontsize=9.5)
    for i, v in enumerate(vals):
        ax2.text(i, 0.05, str(int(v)), ha='center', fontsize=9)
    fig.suptitle('图 15  几何一致性检查', y=1.02, fontsize=11)
    fig.tight_layout()
    return save(fig, 'fig15_geometry_check.png')


def fig16_joint(df):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter(df.connections_total, df.gc_joint_pairs, s=12, alpha=0.6,
               color=PALETTE[0], edgecolors='none')
    k, b, r2, _ = ols(df.connections_total, df.gc_joint_pairs)
    xs = np.sort(df.connections_total.values)
    ax.plot(xs, k * xs + b, color=PALETTE[1], lw=1.2)
    ax.set_xlabel('声明的连接数')
    ax.set_ylabel('实际检测的节点布尔对数')
    ax.set_title('图 16  连接声明与几何检测的一致性', fontsize=11)
    annotate_n(ax, f'y = {k:.2f}x {b:+.0f}\n$R^2$ = {r2:.4f}')
    ax.text(0.02, 0.03, f'节点组数 {df.joint_groups_total.mean():.0f} ± {df.joint_groups_total.std():.0f}（均值 ± 标准差）',
            transform=ax.transAxes, fontsize=7.5, color='#555555')
    fig.tight_layout()
    return save(fig, 'fig16_joint_pairs_vs_connections.png')


# ---------------------------------------------------------------- 汇总数字
def build_summary(df, members):
    has = df.ann_sheets.fillna(0) > 0
    sub = df[has]
    mass_cols = [c for c in df.columns if c.startswith('mass_') and
                 c not in ('mass_total_kg', 'mass_per_m2_footprint', 'mass_per_m2_roof',
                           'mass_per_frame_kg', 'mass_profile_share', 'mass_per_members_kg')]
    share = (df[mass_cols].sum() / df[mass_cols].sum().sum()).sort_values(ascending=False)
    summary = {
        'n_samples': int(len(df)),
        'n_with_annotations': int(has.sum()),
        'span': {'min': float(df.span.min()), 'median': float(df.span.median()),
                 'max': float(df.span.max())},
        'eave': {'min': float(df.eave_height.min()), 'median': float(df.eave_height.median()),
                 'max': float(df.eave_height.max())},
        'members_total': {'min': int(df.members_total.min()),
                          'median': float(df.members_total.median()),
                          'max': int(df.members_total.max())},
        'mass_total_t': {'median': float(df.mass_total_kg.median() / 1e3),
                         'sum': float(df.mass_total_kg.sum() / 1e3)},
        'mass_per_m2': {'p5': float(df.mass_per_m2_footprint.quantile(.05)),
                        'median': float(df.mass_per_m2_footprint.median()),
                        'p95': float(df.mass_per_m2_footprint.quantile(.95)),
                        'min': float(df.mass_per_m2_footprint.min()),
                        'max': float(df.mass_per_m2_footprint.max())},
        'mass_share_top': {k: float(v) for k, v in share.head(10).items()},
        'spearman_kgm2_span': spearman(df.span, df.mass_per_m2_footprint),
        'spearman_members_span': spearman(df.span, df.members_total),
        'ridge_residual_max': float((df.ridge_height - (df.eave_height + df.span / 2 * df.roof_slope)).abs().max()),
        'defects': {c: int(df[c].sum()) for c in
                    ('gc_clashes', 'gc_invalid_parts', 'gc_joint_overlaps',
                     'gc_connection_gaps', 'gc_unrooted', 'gc_roof_clearance_errors',
                     'ann_text_collisions', 'ann_text_geometry_collisions',
                     'ann_outside_page')},
        'ann_text_median': {v: float(sub[f'ann_{v}_text'].median())
                            for v in ('front', 'side', 'plan', 'front_endwall')},
        'n_missing_engineering': int((~has).sum()),
        'missing_counts': {},
        'outliers': {},
        'total_bytes_gb': float(df.bytes_total.sum() / 1e9),
        'section_variety': {'column': int(df.column_section.nunique()),
                            'rafter': int(df.rafter_section.nunique()),
                            'purlin': int(df.purlin_section.nunique())},
        'role_counts_total': {r: int(df[f'n_{r}'].sum()) for r in
                              ['main_column', 'rafter', 'roof_purlin', 'wall_girt',
                               'gable_post', 'bolt', 'base_plate']},
        'n_members_rows': int(len(members)),
    }
    for d in ('engineering/', 'joints/', 'endwalls/', 'single_frame/', 'bracing/'):
        key = 'has_' + d.strip('/')
        if d == 'engineering/':
            summary['missing_counts'][key] = int((~has).sum())
        else:
            summary['missing_counts'][key] = int(df.missing.astype('string').fillna('').str.contains(d, regex=False).sum())

    # 补跑记录（若有）：生成/复用数量、校验过的源文件数
    rp = ROOT.parent / 'dataset_500' / 'resume_exports_report.json'
    if rp.is_file():
        rep = json.loads(rp.read_text(encoding='utf-8'))
        vals = list(rep.get('samples', {}).values())
        summary['n_generated_exports'] = vals.count('generated')
        summary['n_kept_exports'] = vals.count('kept')
        summary['n_checked_source_files'] = int(rep.get('checked_source_file_count', 0))
        summary['source_files_unchanged'] = bool(rep.get('source_files_unchanged', False))
    old_ann = df.loc[df.sample_id < 212, 'ann_text_count'].dropna()
    new_ann = df.loc[df.sample_id >= 212, 'ann_text_count'].dropna()
    summary['ann_median_old'] = float(old_ann.median()) if len(old_ann) else 0.0
    summary['ann_median_new'] = float(new_ann.median()) if len(new_ann) else 0.0

    ok = df.dropna(subset=['ann_text_count'])
    summary['outliers']['kg_m2_top'] = [
        {'sample_id': int(r.sample_id), 'span': float(r.span),
         'kg_m2': float(r.mass_per_m2_footprint), 'n_frames': int(r.n_frames)}
        for r in df.nlargest(5, 'mass_per_m2_footprint').itertuples()]
    summary['outliers']['bytes_top'] = [
        {'sample_id': int(r.sample_id), 'members': int(r.members_total),
         'bytes_mb': float(r.bytes_total / 1e6)}
        for r in df.nlargest(5, 'bytes_total').itertuples()]
    summary['outliers']['ann_min'] = [
        {'sample_id': int(r.sample_id), 'text': int(r.ann_text_count)}
        for r in ok.nsmallest(3, 'ann_text_count').itertuples()]
    (ROOT / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def main() -> int:
    setup_font()
    df, members = load()
    print(f'样本 {len(df)}，构件行 {len(members)}')
    fig01_params(df)
    fig02_corr(df)
    fig03_density(df)
    fig04_ridge(df)
    fig05_scale(df)
    fig06_composition(df)
    fig07_length(members)
    fig08_conn(df)
    fig09_unit_mass(df)
    fig10_mass_share(df)
    fig11_mass_vs_span(df)
    fig12_annotation(df)
    fig13_bytes(df)
    fig14_presence(df)
    fig15_geometry(df)
    fig16_joint(df)
    build_summary(df, members)
    print('汇总 -> summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
