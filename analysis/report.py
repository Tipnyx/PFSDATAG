#!/usr/bin/env python3
"""把 figures/*.png + summary.json 组装成单页自包含报告。

图片以 base64 内嵌，``analysis/report.html`` 可离线打开、直接发给别人。

用法::

    python analysis/report.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'

CSS = """
:root{--ink:#1a1a1a;--muted:#5a5a5a;--line:#dcdcdc;--accent:#0f6ba8;--bg:#f6f7f9}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
 font:15px/1.75 -apple-system,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:40px 24px 80px}
header{border-bottom:2px solid var(--ink);padding-bottom:18px;margin-bottom:28px}
h1{font-size:26px;margin:0 0 6px;letter-spacing:.02em}
.sub{color:var(--muted);font-size:13.5px}
h2{font-size:19px;margin:46px 0 6px;padding-bottom:6px;border-bottom:1px solid var(--line)}
h3{font-size:15px;margin:26px 0 4px;color:var(--accent)}
p{margin:8px 0}
ul{margin:8px 0 8px 20px;padding:0}
li{margin:3px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:22px 0}
.card{background:#fff;border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.card .v{font-size:22px;font-weight:600;letter-spacing:.01em}
.card .k{font-size:12px;color:var(--muted);margin-top:2px}
figure{margin:18px 0 6px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:10px}
figure img{width:100%;display:block}
figcaption{font-size:12.5px;color:var(--muted);padding:6px 4px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:14px 0;background:#fff}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left}
th{background:#eef1f4;font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.note{background:#fff8e6;border:1px solid #f0d9a8;border-radius:8px;padding:14px 16px;margin:18px 0}
.note b{color:#8a5b00}
code{background:#eef1f4;padding:1px 5px;border-radius:3px;font-size:13px}
footer{margin-top:56px;padding-top:16px;border-top:1px solid var(--line);color:var(--muted);font-size:12.5px}
"""


def img(name: str, caption: str) -> str:
    data = base64.b64encode((FIG / name).read_bytes()).decode('ascii')
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{caption}">'
            f'<figcaption>{caption}</figcaption></figure>')


def pct(x: float) -> str:
    return f'{x * 100:.1f}%'


def fmt(x: float, nd: int = 1) -> str:
    return f'{x:,.{nd}f}'


def label_section(lab: dict) -> str:
    if not lab:
        return ''
    cat = lab['category_counts']
    top = list(cat.items())[:10]
    rows = ''.join(
        f'<tr><td>{k}</td><td class="num">{v:,}</td>'
        f'<td class="num">{lab["category_median_area"].get(k, 0):,.0f}</td></tr>'
        for k, v in top)
    vis = lab['visibility']
    tot = lab['total_component_view_records']
    return f"""
<h2>七、检测标签（F）</h2>
<p>标签按「可见投影边」生成包围盒：{lab['n_samples']} 个样本 × {lab['views_per_sample']:.0f} 个视图
（3 个干净视图 + 3 个标注视图），共 {lab['n_images']:,} 幅图、{lab['n_instances']:,} 个检测实例，
覆盖 {lab['n_categories_used']}/{lab['n_categories_defined']} 类。每幅图中位 {lab['instances_per_image']['median']:.0f} 个实例
（P5–P95：{lab['instances_per_image']['p5']:.0f}–{lab['instances_per_image']['p95']:.0f}，最多 {lab['instances_per_image']['max']:,}）。
「每幅图的实例数」= 该视图里 <code>detection_eligible</code> 为真的构件数，即：有可见边、
可见边总长 ≥ 2 px、可见包围盒最短边 ≥ 1 px。
</p>
<p><b>两种渲染的标签是同一套构件。</b>标签由构件投影边（HLR）生成，不依赖图上的尺寸文字，
所以「干净线图」与「标注图纸」的实例数几乎相同：平面 496/500、正立面 494/500 个样本完全相同；
侧立面有 457/500 个样本多出 5–9 个，因为图纸的像素尺度是干净视图的 2.6 倍，
把可见长度恰好卡在 2 px 阈值下的构件（如端视图里 0.78 px 的斜梁）翻了进来。
两者是同一条几何的两种渲染，<b>不构成独立样本</b>——划分数据集时按 <code>geometry_group_id</code> 整组放，
否则同一栋房子会同时出现在训练和测试里。</p>
{img('fig17_label_categories.png', '图 17  类别分布（左）与两种渲染的实例数差异（右）')}
<p>类别高度集中：檩条、檩托、螺栓三类占了绝大多数实例——它们是每榀重复出现的次级构件，
而主柱/斜梁这类主体构件数量少但包围盒大。这说明检测任务的难点在小目标与密集排列，
不是大构件识别。</p>
{img('fig18_label_visibility.png', '图 18  投影可见性构成（左）与检测排除原因（右）')}
<p>在 {tot:,} 条「构件 × 视图」记录中，{vis['visible'] / tot * 100:.1f}% 有可见边，
{vis['hidden_only'] / tot * 100:.1f}% 只有隐藏边、{vis['no_projected_edges'] / tot * 100:.1f}% 完全没有投影边。
按 2 px 可见长度、1 px 最小边长的阈值筛掉后，可用实例 {lab['eligible_total']:,} 条。
被排除的主要原因是包围盒过小（< 1 px），对应远处的螺栓与檩托。</p>
{img('fig19_label_bbox.png', '图 19  包围盒尺寸分布（左）与各类别中位面积（右）')}
{img('fig20_label_edge_length.png', '图 20  主要类别的可见边长度分布（对数轴）')}
<h3>实例数最多的 10 个类别</h3>
<table><thead><tr><th>类别</th><th>实例数</th><th>包围盒面积中位数 (px²)</th></tr></thead>
<tbody>{rows}</tbody></table>
<div class="note"><b>用于训练时的两个要点。</b>
① 同一样本的 6 个视图必须落在同一数据划分里——标签里给每样本算了
<code>geometry_group_id</code>（去掉 IFC GUID 后的几何指纹），按它分组切分，别按图像随机切。
② 只有 <b>可见边</b> 参与包围盒，隐藏构件仍保留在 <code>samples/*.json</code> 的
<code>hidden_paths_px</code> 里，可用于半监督或遮挡建模，但不要当成检测目标。</div>
"""


def build() -> str:
    s = json.loads((ROOT / 'summary.json').read_text(encoding='utf-8'))
    lp = ROOT / 'labels_summary.json'
    lab = json.loads(lp.read_text(encoding='utf-8')) if lp.is_file() else None
    m = s['mass_per_m2']
    share = s['mass_share_top']
    share_cn = {'mass_rafter': '斜梁', 'mass_main_column': '主柱',
                'mass_roof_purlin': '屋面檩条', 'mass_wall_girt': '墙梁',
                'mass_gable_post': '山墙柱', 'mass_gable_girt': '山墙墙梁',
                'mass_door_jamb': '门框柱', 'mass_base_plate': '柱底板',
                'mass_column_stiffener': '柱加劲肋', 'mass_purlin_cleat': '檩托'}

    share_rows = ''.join(
        f'<tr><td>{share_cn.get(k, k)}</td><td class="num">{pct(v)}</td></tr>'
        for k, v in list(share.items())[:8])

    out_rows = ''.join(
        f'<tr><td class="num">{o["sample_id"]}</td><td class="num">{o["span"]:.1f}</td>'
        f'<td class="num">{o["n_frames"]}</td><td class="num">{o["kg_m2"]:.1f}</td></tr>'
        for o in s['outliers']['kg_m2_top'])

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>dataset_500 描述性分析</title><style>{CSS}</style></head><body><div class="wrap">

<header>
  <h1>dataset_500 描述性分析</h1>
  <div class="sub">门式刚架 IFC 数据集的参数空间、工程量、图纸与几何质量 ·
  由 <code>analysis/build_features.py</code> + <code>analysis/plots.py</code> 生成</div>
</header>

<div class="cards">
  <div class="card"><div class="v">{s['n_samples']}</div><div class="k">样本数</div></div>
  <div class="card"><div class="v">{fmt(s['total_bytes_gb'])} GB</div><div class="k">磁盘占用</div></div>
  <div class="card"><div class="v">{fmt(s['mass_total_t']['sum'], 0)} t</div><div class="k">数据集总用钢量</div></div>
  <div class="card"><div class="v">{fmt(s['mass_per_m2']['median'])}</div><div class="k">单位用钢量中位数 (kg/m²)</div></div>
  <div class="card"><div class="v">{fmt(s['members_total']['median'], 0)}</div><div class="k">构件数中位数（361–{s['members_total']['max']}）</div></div>
  <div class="card"><div class="v">{s['n_with_annotations']}</div><div class="k">有标注图纸的样本</div></div>
  {('<div class="card"><div class="v">{:,}</div><div class="k">检测实例（COCO）</div></div>'.format(lab['n_instances']) if lab else '')}
</div>

<h2>一、结论速览</h2>
<ul>
  <li><b>参数空间覆盖均匀，没有空洞。</b>跨度 {s['span']['min']}–{s['span']['max']} m（中位 {s['span']['median']}），檐口 {s['eave']['min']}–{s['eave']['max']} m，坡度 0.05–0.15；六边形密度图（图 3）上没有明显缺块。</li>
  <li><b>规模由跨度与榀数线性驱动。</b>单榀构件数 ≈ 随跨度线性增长（<i>R</i>² = 0.669，图 5b），构件数与连接数严格线性（图 8）。</li>
  <li><b>用钢量中位 {fmt(m['median'])} kg/m²，P5–P95 为 {fmt(m['p5'])}–{fmt(m['p95'])}。</b>比轻型门式刚架的常见区间（20–50）偏重，尾部到 {fmt(m['max'])} kg/m²——因为截面是从固定表里随机抽取、并不随跨度缩放。</li>
  <li><b>几何与版式检查零缺陷。</b>{s['n_samples']} 个样本的实体相交、节点重叠、连接脱空、未连通构件、屋面净空、文字碰撞、超页全部为 0（图 12b、图 15b）。</li>
  {('<li><b>检测标签已导出：</b>{:,} 幅图、{:,} 个可见包围盒实例、{} 类；按 2 px 可见长度与 1 px 最小边长过滤后可用率 {:.1%}，其余 {} 条为仅隐藏边（图 17、18）。</li>'.format(lab['n_images'], lab['n_instances'], lab['n_categories_used'], lab['eligible_total'] / lab['total_component_view_records'], f"{lab['visibility']['hidden_only']:,}") if lab else '')}
  <li><b>产物齐全：{s['n_with_annotations']}/{s['n_samples']} 个样本都有完整标注图纸。</b>原先 212 个、后补的 288 个已通过同一套校验（每样本 4 张图，版式事故 0 次），新旧两批标注载荷无系统性差异（图 14）。</li>
</ul>

<h2>二、参数空间（A）</h2>
<p>8 个生成参数——跨度、檐口高、屋脊高、坡度、柱距、柱间数、纵向长度、刚架榀数——都近似均匀，没有截断或堆积。屋脊高不是独立参数，由 <code>ridge = eave + span/2 × slope</code> 决定，全部样本的残差严格为 0（图 4）。</p>
{img('fig01_params_hist.png', '图 1  参数分布：柱状为归一化频数，虚线为中位数')}
{img('fig02_corr_heatmap.png', '图 2  Spearman 秩相关矩阵（不依赖 scipy，由秩上的皮尔逊相关计算）')}
{img('fig03_span_eave_density.png', '图 3  跨度 × 檐口高的采样覆盖：六边形颜色为落入该格的样本数')}
{img('fig04_ridge_identity.png', '图 4  屋脊高恒等式校验：右图为残差直方图（对数纵轴）')}

<h2>三、规模与复杂度（B）</h2>
<p>构件总数从 {s['members_total']['min']} 到 {s['members_total']['max']}，中位 {fmt(s['members_total']['median'], 0)}。把总数除以榀数后，单榀复杂度与跨度几乎成直线（图 5b），说明复杂度主要由「跨度决定单榀构件数、榀数决定重复份数」这一乘性结构产生。图 6 显示：跨度增加时，增长最快的是檩条与檩托，主柱与斜梁的占比反而被稀释。</p>
{img('fig05_members_vs_span.png', '图 5  构件总数（左）与单榀构件数（右）随跨度的变化')}
{img('fig06_role_stacked.png', '图 6  每榀平均构件数按类别的构成，横轴为跨度四分位区间')}
{img('fig07_length_dist_by_role.png', '图 7  各类构件沿轴线的长度分布（对数纵轴，散点为随机抽样的构件）')}
<p>图 7 里「山墙墙梁」的箱线被拉得很长：这些墙梁要绕开门洞被切成多段，最短板约 0.4 m，是切割逻辑的正常结果，不是异常值。</p>
{img('fig08_connections_vs_members.png', '图 8  连接数与构件数的线性关系，空心圈为残差最大的三个样本')}

<h2>四、工程量（C）</h2>
<p>用钢量按 IFC 实体的真实体积 × 7850 kg/m³ 计算（<code>geometry_check.json</code> 逐构件给出 <code>volume_m3</code>），不是截面估算。数据集合计 {fmt(s['mass_total_t']['sum'], 0)} t。</p>
<div class="note"><b>值得注意：</b>单位用钢量中位 {fmt(m['median'])} kg/m²，高于轻型门式刚架常见的 20–50 kg/m² 区间上界，P95 达 {fmt(m['p95'])}。根因是生成器从固定的 H/C 截面表里随机抽截面，<b>截面不随跨度缩放</b>——小跨度的房子配了大截面，单位面积用钢量自然偏高。跨度与单位用钢量的秩相关为 {fmt(s['spearman_kgm2_span'], 2)}（图 11b）。若后续要拿这批数据做结构合理性判断，这一点需要先说明。</div>
{img('fig09_mass_per_m2.png', '图 9  单位占地面积用钢量分布：绿色带为轻型门式刚架经验区间')}
{img('fig10_mass_composition.png', '图 10  用钢量按构件类别的构成（全数据集累计）')}
{img('fig11_mass_vs_span.png', '图 11  总用钢量（左）与单位用钢量（右）随跨度的变化')}
<table><thead><tr><th>构件类别</th><th>用钢量占比</th></tr></thead><tbody>{share_rows}</tbody></table>

<h2>五、图纸与标注载荷（D）</h2>
<p>标注图纸覆盖全部 {s['n_with_annotations']} 个样本，每样本 4 张（平面、正立面、侧立面、端墙）外加构件表。文字标注数中位：正立面 {fmt(s['ann_text_median']['front'], 0)} 条、侧立面 {fmt(s['ann_text_median']['side'], 0)} 条、平面 {fmt(s['ann_text_median']['plan'], 0)} 条、端墙 {fmt(s['ann_text_median']['front_endwall'], 0)} 条。所有样本的尺寸值校验、标高对齐、文字碰撞、压线、超页检查全部通过。</p>
{img('fig12_annotation_stats.png', '图 12  每张图的文字标注数（左）与版式质量累计次数（右）')}
{img('fig13_bytes_vs_members.png', '图 13  图纸文件体积与构件数（对数纵轴）')}
{img('fig14_artifact_matrix.png', '图 14  产物完整性（左）与单样本磁盘占用（右）')}

<h2>六、几何一致性（E）</h2>
<p>每个样本都做了实体两两布尔相交检测与节点接触检查。<b>所有缺陷计数为 0</b>：实体相交、无效实体、节点重叠、连接脱空、未连通构件、屋面净空越界。检测对数随榀数呈 6 个离散档位（图 15a），是「每榀固定检测量 × 榀数」的直接结果。</p>
{img('fig15_geometry_check.png', '图 15  碰撞检测覆盖（左）与几何缺陷累计计数（右）')}
{img('fig16_joint_pairs_vs_connections.png', '图 16  声明的连接数与实际检测的节点布尔对数')}

{label_section(lab)}

<h2>{'八' if lab else '七'}、数据说明与后续</h2>
<div class="note">
<b>1. 标注图纸已补齐。</b>补跑 <code>resume_exports</code>：新建 {s['n_generated_exports']} 个、复用已通过校验的 {s['n_kept_exports']} 个，过程中校验了 {s['n_checked_source_files']:,} 个原始文件并确认<b>未被改动</b>（见 <code>dataset_500/resume_exports_report.json</code>）。新旧两批的每样本标注数中位数分别为 {fmt(s['ann_median_old'], 0)} 与 {fmt(s['ann_median_new'], 0)} 条，无版本漂移。
</div>
<div class="note">
<b>2. 用钢量偏高需要在数据说明里写清楚。</b>截面表随机抽取、与跨度解耦，是这个数据集<b>有意的构造简化</b>，不是 bug；但它会让 kg/m² 的分布右偏。若下游要做「结构合理性」判断，建议在文档里标注 <code>structural_design_verified = false</code>（数据集里已有这个字段）。</div>

<h3>单位用钢量最高的 5 个样本</h3>
<table><thead><tr><th>sample_id</th><th>跨度 (m)</th><th>榀数</th><th>kg/m²</th></tr></thead>
<tbody>{out_rows}</tbody></table>
<p>这些都是「小跨度 + 小纵向长度」的房子：占地小，而单榀构件数与截面尺寸并不随之减小，于是单位面积用钢量被放大。</p>

<footer>
生成脚本：<code>analysis/build_features.py</code> → <code>features.csv</code>；<code>analysis/plots.py</code> → <code>figures/*.png</code> + <code>summary.json</code>；<code>analysis/report.py</code> → 本页。<br>
所有数字都可在 <code>analysis/features.csv</code>（500 行 × 170 列）与 <code>analysis/summary.json</code> 中复核。
</footer>
</div></body></html>
"""


def main() -> int:
    html = build()
    out = ROOT / 'report.html'
    out.write_text(html, encoding='utf-8')
    print(f'-> {out}  ({out.stat().st_size / 1e6:.1f} MB)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
