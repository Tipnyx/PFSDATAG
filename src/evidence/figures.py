"""Publication figures. Captions and interpretation belong to the HTML / manuscript."""
from __future__ import annotations
from pathlib import Path
from statistics import mean
import os
import numpy as np

# Same visual parameters as analysis/plots.py. Keep evidence portable without pandas.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#7F7F7F")
BLUE, RED, TEAL, PINK, AMBER = PALETTE[:5]
INK = "#333333"
VIEWS = {"plan": "屋面平面图", "front": "正立面图", "side": "纵向立面图"}
TYPES = {"bay_spacing": "纵向柱距", "total_length": "纵向总长", "span": "横向跨度",
         "transverse_spacing": "横向轴距", "front_post_spacing": "正立面柱间距",
         "eave_height": "檐口高度", "girt_level_gap": "墙梁间距", "clear_width": "门洞净宽",
         "clear_height": "门洞净高"}


def configure():
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import font_manager as fm
    custom = os.environ.get("EVIDENCE_FONT")
    if custom:
        fm.fontManager.addfont(custom)
        cn = fm.FontProperties(fname=custom).get_name()
    else:
        fonts = {f.name for f in fm.fontManager.ttflist}
        choices = ("SimSun", "Noto Serif CJK SC", "Source Han Serif SC", "STSong", "Noto Sans CJK SC",
                   "Microsoft YaHei", "WenQuanYi Micro Hei", "Source Han Sans SC", "PingFang SC",
                   "SimHei", "Noto Sans CJK JP")
        cn = next((n for n in choices if n in fonts), None)
    if not cn:
        raise RuntimeError("未找到中文字体，请安装思源宋体或设置 EVIDENCE_FONT 指向中文字体文件。")
    mpl.rcParams.update({
        "font.family": [cn, "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 300, "figure.dpi": 110, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .8, "axes.edgecolor": "#444444",
        "axes.grid": True, "grid.color": "#DDDDDD", "grid.linewidth": .6, "grid.alpha": .9,
        "axes.axisbelow": True, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": .8, "ytick.major.width": .8, "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.4, "lines.markersize": 4, "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    })
    import matplotlib.pyplot as plt
    return plt


def savefig(fig, out, name, caption):
    import matplotlib.pyplot as plt
    path = out / "figures"
    path.mkdir(exist_ok=True)
    for suf in ("png", "svg", "pdf"):
        fig.savefig(path / f"{name}.{suf}", bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    links = "　".join(f'<a href="figures/{name}.{s}">{s.upper()}</a>' for s in ("png", "pdf", "svg"))
    return f'<section><figure><img alt="{caption}" src="figures/{name}.png"><figcaption>{caption}　{links}</figcaption></figure></section>'


def pair(plt, title, titles, width=9.8):
    fig, axes = plt.subplots(1, 2, figsize=(width, 4.0))
    fig.suptitle(title, y=1.02, fontsize=11)
    for ax, letter, subtitle in zip(axes, "ab", titles):
        ax.set_title(f"({letter}) {subtitle}", fontsize=9.5)
    return fig, axes


def bars(ax, ticks, series, ylabel="对象关联准确率（%）", *, rotate=0):
    """Each series gives name, height, and optional standard deviations in percentage points."""
    x = np.arange(len(ticks))
    width = .74 / len(series)
    upper = 100.
    for j, (name, vals, err) in enumerate(series):
        vals = np.array(vals, dtype=float)
        err = np.zeros_like(vals) if err is None else np.array(err)
        pos = x + (j - (len(series)-1)/2)*width
        ax.bar(pos, vals, width, label=name, color=PALETTE[j], alpha=.85, edgecolor="white",
               linewidth=.6, yerr=err if np.any(err > 1e-7) else None,
               error_kw={"elinewidth": .8, "capsize": 2, "ecolor": INK})
        for p, v, e in zip(pos, vals, err):
            if np.isfinite(v):
                upper = max(upper, v + e)
                ax.text(p, v + e + 1.4, f"{v:.1f}".removesuffix(".0"), ha="center",
                        va="bottom", fontsize=7.2, color=INK)
            else:
                ax.text(p, 1.4, "—", ha="center", fontsize=8, color=INK)
    ax.set_ylim(0, upper + 10)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, ticks, rotation=rotate, ha="right" if rotate else "center")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.22 if rotate else -.1),
              handlelength=1.4, columnspacing=1.6)


def comparison(plt, rows, tables, g):
    names = {"等权": "等权评分", "文字最近邻": "最近邻", "端点几何": "端点几何", "学习权重": "学习权重",
             "单图尺寸链": "单图尺寸链", "关闭跨图": "无跨图评分", "关闭链约束": "无尺寸链",
             "去掉 f1": "端点位置", "去掉 f2": "界线延伸", "去掉 f3": "基准方向",
             "去掉 f4": "尺寸数值", "去掉 f5": "量测语义"}
    def method_bars(ax, subset):
        series = []
        for k, label in [("accuracy", "全部尺寸"), ("shared_accuracy", "跨视图共标尺寸")]:
            series.append((label, [100*r[k] if r[k] is not None else np.nan for r in subset],
                           [100*(r[k+"_sd"] or 0.) for r in subset]))
        bars(ax, [names.get(r["method"], r["method"]) for r in subset], series, rotate=25)

    if g == "exp2":
        fig, (a, b) = pair(plt, "图 3  不同方法的尺寸关联准确率",
                           ("不同关联方法的比较", "最近邻与完整模型在各视图中的表现"), 10.4)
        method_bars(a, rows)
        groups = [r for r in tables["breakdown"] if r["group"] == "view"]
        views = [v for v in VIEWS if any(r["category"] == v for r in groups)]
        series = []
        for m in ("文字最近邻", "完整模型"):
            values = [np.array([r["accuracy"] * 100 for r in groups
                                if r["category"] == v and r["method"] == m]) for v in views]
            series.append((m, [arr.mean() for arr in values],
                           [arr.std(ddof=1) if len(arr)>1 else 0 for arr in values]))
        bars(b, [VIEWS[v] for v in views], series, rotate=25)
    else:
        fig, (a, b) = pair(plt, "图 7  跨视图关联与特征消融实验",
                           ("不同模型设置", "逐项去除特征后的关联准确率"), 10.4)
        method_bars(a, [r for r in rows if not r["method"].startswith("去掉")])
        method_bars(b, [r for r in rows if r["method"].startswith("去掉")])
    return fig


def by_type(plt, rows, tables):
    seq = [r for r in tables["breakdown"] if r["group"] == "type"]
    present = {r["category"] for r in seq}
    keys = [k for k in TYPES if k in present] + sorted(present - TYPES.keys())
    methods = [r["method"] for r in rows]
    vals = np.array([[mean(r["accuracy"] for r in seq if r["category"] == k and r["method"] == m)
                      for k in keys] for m in methods])
    f, ax = plt.subplots(figsize=(7.4, 4.65))
    mesh = ax.imshow(vals * 100, cmap="RdBu_r", vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    ax.set_title("图 4  各类尺寸的对象关联准确率", pad=10, fontsize=11)
    ax.set_xticks(range(len(keys)), [TYPES.get(k, k) for k in keys], rotation=45, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    for i, j in np.ndindex(vals.shape):
        v = vals[i, j]
        ax.text(j, i, f"{100*v:.1f}", ha="center", va="center", fontsize=7.6,
                color="white" if abs(v-.5) > .275 else "#222222")
    f.colorbar(mesh, ax=ax, shrink=.82, pad=.02).set_label("关联准确率（%）")
    f.tight_layout()
    return f


def series(ax, x, y, j, label):
    sizes = (5, 3.5, 2.7)
    return ax.plot(x, y, color=PALETTE[j], ls=("-", "--", ":")[j], marker=("o", "s", "^")[j],
                   ms=sizes[j], mew=.45, mec="white", label=label)[0]


def charts(out, g, tables):
    plt = configure()
    rows = tables["summary"]
    extra = ""
    if g == "exp1":
        fig, (a, b) = pair(plt, "图 1  搜索半径对候选对象生成的影响",
                           ("候选覆盖率与多候选率", "每条尺寸的平均候选数"))
        radii = [r["radius"] for r in rows]
        for j, (key, title) in enumerate([("coverage", "候选覆盖率"), ("multi_rate", "多候选率")]):
            series(a, radii, [100*r[key] for r in rows], j, title)
        a.set_ylim(-4, 108)
        a.set_ylabel("占标注总数的比例（%）")
        a.legend(loc="best", ncol=2)
        val = [r["candidates"] for r in rows]
        b.bar(radii, val, .32, color=BLUE, alpha=.85, edgecolor="white", linewidth=.6)
        for x, n in zip(radii, val):
            b.annotate(f"{n:.2f}", (x, n), xytext=(0, 3), textcoords="offset points",
                       ha="center", fontsize=8, color=INK)
        b.set_ylabel("平均候选数（个）")
        b.set_ylim(0, max(max(val)*1.15, .2))
        for ax in (a, b):
            ax.set_xticks(radii)
            ax.set_xlabel("搜索半径与字高之比")
        caption = "覆盖率表示正确对象对进入候选集的比例。多候选率表示存在两个及以上候选对象对的比例。"
    elif g == "exp3":
        fig, (a, b) = pair(plt, "图 6  遗传算法训练过程与特征权重",
                           ("训练集关联准确率", "各项特征的权重及可用率"))
        history = tables["history"]
        gens = sorted({r["generation"] for r in history})
        for j, (key, name) in enumerate([("best", "当代最优"), ("mean", "种群均值")]):
            values = np.array([[r[key]*100 for r in history if r["generation"] == t] for t in gens])
            avg = values.mean(axis=1)
            line = series(a, gens, avg, j, name)
            line.set_markevery(max(1, len(gens)//10))
            if values.shape[1] > 1:
                dev = values.std(axis=1, ddof=1)
                a.fill_between(gens, avg-dev, avg+dev, alpha=.13, color=line.get_color())
        a.legend(loc="lower right")
        a.set_ylim(0, 107)
        if len(gens) < 8:
            a.set_xticks(gens)
        a.set(xlabel="迭代代数", ylabel="训练集平均关联准确率（%）")
        weights = tables["weights"]
        measures = []
        for k, title in (("weight", "学习权重"), ("available", "可用率")):
            vals = [100*mean(r[k] for r in weights if r["feature"] == f"f{i}") for i in range(1, 6)]
            measures.append((title, vals, None))
        bars(b, ["端点位置", "界线延伸", "基准方向", "尺寸数值", "量测语义"], measures, "权重及可用率（%）")
        caption = ("不同训练种子的结果取均值，阴影表示一个样本标准差。" if values.shape[1] > 1 else "本次调试使用一个训练种子。") + "可用率为零的特征不参与匹配。"
    elif g == "exp5":
        fig = robustness(plt, rows)
        caption = "按三个目标视图等权平均。不同方法的曲线重合时，表示该扰动条件下准确率相同。"
    else:
        fig = comparison(plt, rows, tables, g)
        caption = "各方法的关联准确率按建筑平均。非零误差线表示训练种子间的样本标准差。"
        if g == "exp2":
            extra = savefig(by_type(plt, rows, tables), out, "type", "各类尺寸的准确率按建筑平均，单元格数值以百分比表示。")
    fig.tight_layout()
    return savefig(fig, out, g, caption) + extra


def robustness(plt, rows):
    kinds = list(dict.fromkeys(r["noise"] for r in rows))
    cols = 4 if len(kinds) > 5 else 3
    fig, axes = plt.subplots(2, cols, figsize=(cols*3.23, 5.7))
    fig.suptitle("图 9  不同扰动条件下的尺寸关联准确率", y=1.02, fontsize=11)
    titles = {"平移": "文字平移", "端点": "端点定位偏差", "界线": "尺寸界线缺失", "读数": "读数替换",
              "缺图标注": "参考视图标注缺失", "缩放": "图像降采样", "遮挡": "局部遮挡"}
    for j, (ax, kind) in enumerate(zip(axes.flat, kinds)):
        factor = 1 if kind in ("平移", "端点") else 100
        for k, label in enumerate(dict.fromkeys(r["method"] for r in rows)):
            seq = [r for r in rows if r["noise"] == kind and r["method"] == label]
            levels = sorted({r["level"] for r in seq})
            vals = [mean(r["accuracy"] for r in seq if r["level"] == x)*100 for x in levels]
            series(ax, [x*factor for x in levels], vals, k, label)
        ax.set_xticks([x*factor for x in levels])
        ax.set_title(f"({chr(97+j)}) {titles[kind]}", fontsize=9.5)
        ax.set_ylim(-4, 108)
        ax.set_yticks(range(0, 101, 25))
        ax.set_ylabel("关联准确率（%）")
        ax.set_xlabel({"端点": "标准差与字高之比", "平移": "平移距离与字高之比",
                       "缩放": "分辨率损失比例（%）"}.get(kind, "扰动比例（%）"))
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", labelspacing=1.2)
    return fig


def _drawing(ax, conf, building, view):
    from . import data
    from PIL import Image
    with Image.open(Path(conf["source"]) / building / "engineering" / data.VIEWS[view]) as image:
        ax.imshow(image.convert("RGB"))
    ax.axis("off")


def _highlight(ax, d, sheet, result, target):
    import matplotlib.patches as mp
    y = sheet["height"]-1-d["t"]
    refs = {r["id"]: r for r in sheet["refs"]}
    pair = result["pair"]
    ok = pair and target and pair == target["pair"]
    color = TEAL if ok else RED if pair else AMBER
    if d["box"]:
        x1, y1, x2, y2 = d["box"]
        ax.add_patch(mp.Rectangle((x1-3, y1-3), x2-x1+6, y2-y1+6, ec=color, fc="none", lw=1.2))
    if pair:
        xs = [refs[i]["x"] for i in pair]
        ax.vlines(xs, y-65, y+30, lw=1.6, color=color)
        ax.plot(xs, [y, y], "o-", color=color, ms=4, lw=1.1)
    return color


def _candidate_example(plt, conf, b, pub, out):
    from . import core
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MaxNLocator
    radii = (.5, 2.5)
    preds = [core.predict(core.build(pub, k)) for k in radii]
    # Select one real dimension chain, prioritising chains with changing candidate sets.
    groups = {}
    for v, sheet in pub["views"].items():
        for d in sheet["dims"]:
            if d["box"] and d["text"] and d["a"] < d["b"]:
                groups.setdefault((v, d["axis"], d["t"]), []).append(d)
    if not groups:
        return ""
    def counts(v, ds):
        return np.array([[len(p[v][d["id"]]["candidates"]) for d in ds] for p in preds])
    def rank(item):
        (v, axis, t), ds = item
        variation = np.abs(np.diff(counts(v, ds), axis=0)).sum()
        return variation, len(ds), axis == "y"
    (v, axis, t), ds = max(groups.items(), key=rank)
    ds = sorted(ds, key=lambda d: d["a"])[:3 if axis == "x" else 10]
    fig, (left, right) = pair(plt, "图 2  同一尺寸链在不同搜索半径下的候选数量",
                              (VIEWS[v] + "局部", "各尺寸区间的候选对象对数"))
    _drawing(left, conf, b, v)
    h = pub["views"][v]["height"] - 1
    a, z = ds[0]["a"], ds[-1]["b"]
    if axis == "y":
        left.set_xlim(t-155, t + max(180, (z-a)*.80))
        left.set_ylim(h-a+33, h-z-47)
    else:
        left.set_xlim(a-45, z+45)
        left.set_ylim(h-t+186, h-t-min(470, .55*(z-a)))
    for i, d in enumerate(ds, 1):
        x, y, x2, y2 = d["box"]
        left.add_patch(Rectangle((x-3, y-3), x2-x+6, y2-y+6, ec=BLUE, fc="none", lw=.8))
        xy = (t+39, (y+y2)/2) if axis == "y" else ((x+x2)/2, h-t-71)
        left.text(*xy, str(i), color=BLUE, fontsize=8, va="center", ha="center",
                  bbox=dict(fc="white", ec="none", pad=.35))
    x = np.arange(1, len(ds)+1)
    for i, values in enumerate(counts(v, ds)):
        right.bar(x+(i-.5)*.35, values, .35, color=PALETTE[i], alpha=.85, ec="white",
                  label=f"{radii[i]} 倍字高", lw=.6)
    right.set_xticks(x)
    right.set_xlabel("尺寸区间编号")
    right.set_ylabel("候选对象对数（个）")
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    right.set_ylim(0, max(1, counts(v, ds).max())*1.24)
    right.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    return savefig(fig, out=out, name="sample",
                   caption=f"{b} 的{VIEWS[v]}。左图中的蓝色编号与右图横坐标一一对应。")


def preview(conf, out, group, test, models, tables):
    from . import core
    import matplotlib.pyplot as plt
    if group not in ("exp1", "exp2", "exp4"):
        return ""
    b = next(iter(test))
    pub, prepared, truth = test[b]
    if group == "exp1":
        return _candidate_example(plt, conf, b, pub, out)
    config = {k: models[0][k] for k in ("weights", "eta", "lam", "beta")}
    pred = core.predict(prepared, **config)
    if group == "exp2":
        from .experiments import variants
        nearest = core.predict(prepared, **variants("exp2", models[0])["文字最近邻"])
        v = "front"
        sheet = pub["views"][v]
        dims = [d for d in sheet["dims"] if d["axis"] == "x" and d["text"]
                and d["id"] in truth[v] and truth[v][d["id"]]["pair"] and d["b"] > d["a"]]
        if not dims:
            return ""
        def rank(d):
            i = d["id"]
            return (nearest[v][i]["pair"] != pred[v][i]["pair"],
                    truth[v][i]["type"] == "clear_width", len(pred[v][i]["candidates"]))
        d = max(dims, key=rank)
        g = truth[v][d["id"]]
        kinds = {"left_face": "门洞左边线", "right_face": "门洞右边线", "center": "柱中心线",
                 "grid": "定位轴线"}
        refs = {r["id"]: r for r in sheet["refs"]}
        def name(title, p):
            if not p["pair"]:
                return title + "（未匹配）"
            return title + "（" + "与".join(kinds.get(refs[r]["kind"], "基准线") for r in p["pair"]) + "）"
        pp = [r[v][d["id"]] for r in (nearest, pred)]
        same = pp[0]["pair"] == pp[1]["pair"]
        titles = [name(title, p) for title, p in zip(("文字最近邻", "完整模型"), pp)]
        if same:
            titles = ["原图与标注区间", name("两种方法的共同结果", pp[1])]
        fig, axes = pair(plt, "图 5  正立面" + TYPES.get(g["type"], "尺寸") + "的关联结果", titles)
        y = sheet["height"] - 1 - d["t"]
        span = max(200, d["b"]-d["a"])
        for ax, p in zip(axes, pp):
            _drawing(ax, conf, b, v)
            if same and ax is axes[0]:
                ax.plot([g["a"], g["b"]], [sheet["height"]-1-g["t"]]*2, "o-", color=BLUE)
            else:
                _highlight(ax, d, sheet, p, g)
            ax.set_xlim(d["a"]-.28*span, d["b"]+.28*span)
            ax.set_ylim(y+.41*span, y-.64*span)
        caption = f"{b} 的正立面局部。"
        if same:
            caption += "左图蓝线为标注区间真值，右图显示文字最近邻与完整模型的相同结果。"
        caption += "绿色为正确匹配，橙红色为误配，黄色为未匹配。"
    else:
        def horizontal(view):
            return [d for d in pub["views"][view]["dims"]
                    if d["axis"] == "x" and d["text"] and pred[view][d["id"]]["key"]]
        def key(v, d):
            return tuple(pred[v][d["id"]]["key"])
        candidates = [(p, s) for p in horizontal("plan") for s in horizontal("side")
                      if key("plan", p) == key("side", s)]
        if not candidates:
            return ""
        # Prefer a repeated value: the axis labels, not the number alone, identify the bay.
        from collections import Counter
        freq = Counter(p["text"] for p, s in candidates)
        p, s = max(candidates, key=lambda row: (freq[row[0]["text"]], -row[0]["a"]))
        _, _, start, end = key("plan", p)
        fig, axes = pair(plt, f"图 8  第 {start} 轴至第 {end} 轴之间的跨视图尺寸关联",
                         (VIEWS["plan"], VIEWS["side"]))
        for ax, v, d in zip(axes, ("plan", "side"), (p, s)):
            sheet = pub["views"][v]
            _drawing(ax, conf, b, v)
            _highlight(ax, d, sheet, pred[v][d["id"]], truth[v].get(d["id"]))
            y = sheet["height"] - 1 - d["t"]
            pad = min(90, .32*(d["b"]-d["a"]))
            ax.set_xlim(d["a"]-pad, d["b"]+pad)
            ax.set_ylim(y+189, y-171)
        caption = f"{b} 的平面图与纵向立面图。两图以轴号对识别同一尺寸，绿色为正确匹配，橙红色为误配。"
    fig.tight_layout()
    return savefig(fig, out, "sample", caption)
