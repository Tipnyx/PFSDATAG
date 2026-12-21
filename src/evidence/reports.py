"""Local, self-contained Chinese reports. Every chart is backed by a table."""
from __future__ import annotations
from html import escape

from . import project
from .experiments import NAMES
from .figures import charts, preview

TITLES={"summary":"汇总","runs":"逐次结果","breakdown":"分组统计","settings":"实验参数","weights":"特征权重",
        "validation":"验证选参","history":"训练记录","errors":"错误清单","changes":"跨图变化"}
LABELS=dict(method="方法",accuracy="平均关联准确率",coverage="候选覆盖率",candidates="平均候选数",
            micro="微平均准确率",edge_f1="配对 F1",shared_accuracy="共标子集准确率",multi_accuracy="多候选准确率",
            e2e_f1="端到端 F1",empty_rate="空候选率",single_rate="单候选率",multi_rate="多候选率",
            fixed="纠正",regressed="变差",N="标注数",seed="种子",view="视图",noise="扰动",
            level="强度",delta_pp="变化（百分点）",category="类别",group="分组",weight="权重",
            available="可用率",feature="特征",eta="跨图系数",lam="冲突罚分",beta="拒配得分")
PCTS={"accuracy","coverage","micro","edge_f1","shared_accuracy","e2e_f1","multi_accuracy","multi_rate","empty_rate","single_rate"}
MODES={"elements":"给定要素","png":"PNG 读图"}
VIEWS={"plan":"屋面平面图","side":"纵向立面图","front":"正立面图"}
STYLE="""body{margin:0;background:#f4f7fa;color:#172f45;font-family:'Microsoft YaHei','PingFang SC',sans-serif;line-height:1.7}
main{max-width:1090px;margin:auto;padding:38px 5% 64px}h1{font-size:30px;letter-spacing:1px;margin:8px 0}h2{margin:25px 0 8px;font-size:20px}
a{color:#135c93;text-decoration:none;font-weight:600}a:hover{text-decoration:underline}nav{color:#176960;font-weight:700;border-bottom:2px solid #1c7976;padding-bottom:15px}
p{max-width:950px}small{color:#5c6876}strong{color:#8c3e0c}section{background:white;border:1px solid #dce5eb;border-radius:8px;padding:14px 20px;margin:16px 0;overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:8px 13px;border-bottom:1px solid #e3eaef}th{color:#415a6e;background:#f1f6f9}td:first-child,th:first-child{text-align:left}
figure{margin:8px 0}img{width:100%;height:auto}figcaption{font-size:14px;color:#5c6876}
.links{display:flex;flex-wrap:wrap;gap:16px}.action{display:inline-block;padding:8px 17px;background:#12567f;color:white;border-radius:5px;margin-right:10px}"""
def page(title,conf,body):
    s=conf["split"]
    kind="调试结果 · 仅验证流程" if conf["smoke"] else "按建筑独立划分"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}</style><main><nav>结构图纸研究　 /　多视图尺寸标注关联</nav>
<h1>{title}</h1><strong>{kind}</strong>　训练 {len(s['train'])} 栋　验证 {len(s['val'])} 栋　测试 {len(s['test'])} 栋
{body}</main></html>"""


def index(conf,latest):
    records=list(conf["ids"].values())
    total=lambda k:sum(r[k] for r in records)
    body=f"""<p><a href="report.html">查看全部实验图表（可单独保存）</a></p><section><h2>本批数据</h2><p>{len(records)} 栋建筑，共 {sum(total(k) for k in VIEWS)} 条线性尺寸，
其中 {total('valid')} 条有明确对象真值，跨视图真值连接 {total('edges')} 对。</p>
<a href="dataset_summary.csv">查看逐建筑数据统计 CSV</a></section>"""
    for mode,label in MODES.items():
        body+=f"<h2>{label}</h2><section><table><tr><th>实验</th><th>报告</th><th>数据表</th></tr>"
        for g,title in NAMES.items():
            p=f"{mode}/{g}"
            body+=f"<tr><td>{g}　{title}</td>"
            if (latest/p/"done.json").is_file():
                body+=f'<td><a href="{p}/index.html">查看结果</a></td><td><a href="{p}/results.xlsx">Excel</a></td>'
            else:
                body+='<td>尚未运行</td><td>—</td>'
            body+="</tr>"
        body+="</table></section>"
    body+="<small>给定要素模式使用预先提供的几何基准与尺寸区间。图像模式从 PNG 独立识别轴间尺寸，两个模式分别评价。</small>"
    project.write(latest/"index.html",page("实验总览",conf,body))
    overview(conf,latest)


def overview(conf, latest):
    """Embed the plotted results so the report travels as one file."""
    from base64 import b64encode
    import re
    split = conf["split"]
    total = sum(r["valid"] for r in conf["ids"].values())
    shared = sum(r["edges"] for r in conf["ids"].values())
    description = ("调试结果，仅用于检验流程。" if conf["smoke"] else "按建筑划分数据。")
    sections = [f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>多视图尺寸标注关联实验</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f6f7f9;color:#1a1a1a;font:15px/1.75 "Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif}}
main{{max-width:1080px;margin:auto;padding:40px 24px 80px}}header{{padding-bottom:18px;border-bottom:2px solid #1a1a1a}}
h1{{font-size:26px;margin:0 0 6px}}header p,figcaption{{font-size:13px;color:#5a5a5a;margin:0}}
h2{{font-size:19px;margin:36px 0 6px;padding-bottom:6px;border-bottom:1px solid #dcdcdc}}
h3{{font-size:15px;color:#0f6ba8;margin:26px 0 4px}}p{{margin:8px 0}}
figure{{background:white;margin:16px 0;border:1px solid #dcdcdc;border-radius:8px;padding:10px;break-inside:avoid}}
img{{display:block;width:100%}}figcaption{{padding:6px 4px 0}}@media print{{body{{background:white}} main{{padding:0}} h2,h3{{break-after:avoid}}}}
</style></head><body><main><header><h1>多视图尺寸标注关联实验</h1>
<p>{description}训练 {len(split['train'])} 栋，验证 {len(split['val'])} 栋，测试 {len(split['test'])} 栋。
全批次共有 {total} 条有效尺寸，跨视图对应 {shared} 对。</p></header>"""]
    for mode, label in MODES.items():
        first = True
        for g, title in NAMES.items():
            folder = latest / mode / g
            if not (folder/"done.json").is_file():
                continue
            if first:
                premise = ("使用已成组的尺寸标注和几何基准，单独考察对象关联。"
                           if mode == "elements" else "从三张合成图提取定位轴及尺寸。未提取的门洞、墙梁和标高尺寸仍计入评价分母。")
                sections.append(f"<h2>{label}</h2><p>{premise} 各模式独立编号。</p>")
                first = False
            sections.append(f"<h3>{title}</h3>")
            html = (folder/"index.html").read_text(encoding="utf8")
            note = re.search(r"<p>([^<]+)</p>", html)
            if note:
                sections.append(f"<p>{escape(note[1])}</p>")
            for caption, name in re.findall(r'<img alt="([^"]+)" src="figures/(\w+)\.png">', html):
                encoded = b64encode((folder/"figures"/(name+".png")).read_bytes()).decode("ascii")
                sections.append(f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(caption)}">'
                                f'<figcaption>{escape(caption)}</figcaption></figure>')
    project.write(latest/"report.html", "".join(sections) + "</main></body></html>")


def fmt(k,v):
    if v is None:
        return "—"
    if k in PCTS:
        return f"{v:.2%}"
    if isinstance(v,float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    return escape(str(v))


def html_table(rows,cols):
    return ("<section><table><tr>"+"".join(f"<th>{LABELS.get(k,k)}</th>" for k in cols)+"</tr>"+
            "".join("<tr>"+"".join("<td>"+fmt(k,r.get(k))+"</td>" for k in cols)+"</tr>" for r in rows)+
            "</table></section>")


def exports(out,tables):
    import openpyxl
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font,PatternFill
    from openpyxl.utils import get_column_letter
    book=openpyxl.Workbook(write_only=True)
    font=Font(color="FFFFFF",bold=True)
    fill=PatternFill("solid",fgColor="155780")
    links=[]
    for k,rows in tables.items():
        if not rows:
            continue
        cols=list(dict.fromkeys(c for r in rows for c in r))
        project.table(out/"tables"/(k+".csv"),rows)
        links.append(f'<a href="tables/{k}.csv">{TITLES[k]} CSV</a>')
        ws=book.create_sheet(TITLES[k])
        ws.freeze_panes="B2"
        ws.auto_filter.ref=f"A1:{get_column_letter(len(cols))}{len(rows)+1}"
        header=[]
        for j,col in enumerate(cols,1):
            label=LABELS.get(col,col)
            ws.column_dimensions[get_column_letter(j)].width=max(17,min(32,len(label)*2+3))
            c=WriteOnlyCell(ws,value=label)
            c.font,c.fill=font,fill
            header.append(c)
        ws.append(header)
        for r in rows:
            ws.append([str(r[key]) if isinstance(r.get(key),(list,dict,tuple)) else r.get(key) for key in cols])
    book.save(out/"results.xlsx")
    project.write(out/"metrics.json",tables["summary"])
    return '<section class="links">'+"".join(links)+'</section>'


def render(conf,mode,g,folder,tables,test,models):
    out=folder/"report"
    out.mkdir(parents=True,exist_ok=True)
    links=exports(out,tables)
    rows=tables["summary"]
    cols=["method","accuracy","coverage","shared_accuracy","edge_f1","e2e_f1"]
    if mode=="elements":
        cols.remove("e2e_f1")
    if g=="exp1":
        cols=["method","coverage","candidates","empty_rate","single_rate","multi_rate"]
        main=next(r for r in rows if r["radius"]==2)
        note=f"默认半径 2h 的覆盖率为 {main['coverage']:.2%}，平均 {main['candidates']:.2f} 个候选。"
    elif g=="exp5":
        cols=["view","noise","level","method","accuracy","delta_pp"]
        note="变化量相对于同一受损视图、同一方法的无扰动结果。主表按视图、扰动类型和强度展开。"
    else:
        main=next((r for r in rows if r["method"]=="完整模型"),rows[-1])
        baseline=rows[0]
        delta=100*(main["accuracy"]-baseline["accuracy"])
        note=f"{main['method']}的对象关联准确率为 {main['accuracy']:.2%}，相比{baseline['method']}变化 {delta:+.2f} 个百分点。"
        if g=="exp4":
            cols+=["fixed","regressed"]
            note+=" 纠正与变差均相对于关闭跨图评分，按种子取平均。"
        if g=="exp3":
            note+=" 适应度相同时，权重可能不唯一。"
    print(note,flush=True)
    notice=("给定已成组标注图元和几何基准，不含 OCR。理想输入可能使准确率饱和。"
            if mode=="elements" else "合成图模板 OCR，当前仅识别定位轴基准。门洞、墙梁和标高基准尚未提取，仍计入全体真值分母。")
    if g in ("exp2","exp4","exp5") and any(m["eta"]==0 for m in models):
        notice+=" 验证集至少一次选到跨图系数 0，正系数对照仅用于敏感性分析。"
    if g=="exp5":
        notice+=" 缩放条件以分辨率损失比例记录。读数扰动可能不影响对象匹配，请同时查阅端到端指标。"
        cols.append("e2e_f1")
    body=f"""<p>{note}</p><p><small>{notice} 未标定图纸比例时自动停用尺寸数值特征。关联准确率按建筑平均，覆盖率按标注统计。缺失项为 —。</small></p>
<a class="action" href="results.xlsx">下载 Excel</a><a href="../../index.html">返回总览</a>"""
    pictures=charts(out,g,tables)
    if g=="exp5":
        body+=pictures+html_table(rows,cols)
    else:
        body+=html_table(rows,cols)+pictures+preview(conf,out,g,test,models,tables)
    body+="<h2>源数据</h2>"+links
    project.write(out/"index.html",page(g+"　"+NAMES[g]+" · "+MODES[mode],conf,body))
