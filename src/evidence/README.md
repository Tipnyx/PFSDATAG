# 门式刚架多视图尺寸标注关联实验

在含有 `run_association.py` 的项目根目录运行。换机器时，保留该脚本和整个 `src/evidence/` 目录的相对位置，准备好对应数据，在新机器重新执行 `prepare`。

## 安装和数据准备

建议使用 Python 3.10 或更高版本的独立环境。以下命令安装两种模式所需的依赖。

```shell
python -m pip install -r src/evidence/requirements.txt
```

绘图需要中文字体。若系统找不到中文字体，可将环境变量 `EVIDENCE_FONT` 设为中文字体文件路径。图像模式使用本地字体生成 OCR 模板，建议将 `ASSOCIATION_OCR_FONT` 设为生成图纸时使用的字体文件路径。

`--data-root` 指向包含各栋建筑的上级目录。两种模式共用同一份合成数据，目录结构如下。

```text
dataset/
  sample_0000/
    detail_model.json
    engineering/
      annotations.json
      plan.png
      side_elevation.png
      front_elevation.png
  sample_0001/
  ...
```

## 本机调试

本地每条命令都加 `--smoke`。按目录名排序只读取前 4 栋，至少需要 3 个独立建筑组。调试使用一个训练种子、8 个个体和 3 代迭代，仅用于检查流程。

```shell
python run_association.py prepare --data-root "E:/Project/BIM/dataset_261026_50" --smoke
python run_association.py all --smoke --mode both
```

调试报告位于 `runs/association/smoke/latest/index.html`。

## 另一台机器正式实验

把示例路径换成 500 栋建筑所在的目录。程序默认检查是否恰有 500 个样本目录。相同结构模型归入同一组，按建筑组约 70%、15%、15% 划分训练、验证、测试集。正式权重学习采用种子 42、43、44，每次 32 个个体、50 代迭代。

```shell
python run_association.py prepare --data-root "D:/dataset_500" --jobs 4
python run_association.py all --mode both --jobs 4
```

数据准备完成后，也可以单独运行任一组。每组自动训练或复用所需权重，不依赖其他组的运行顺序。

```shell
python run_association.py exp1 --mode both --jobs 4
python run_association.py exp2 --mode both --jobs 4
python run_association.py exp3 --mode both --jobs 4
python run_association.py exp4 --mode both --jobs 4
python run_association.py exp5 --mode both --jobs 4
```

| 组别 | 要回答的问题 | 重点查看 |
|---|---|---|
| exp1 候选生成 | 搜索半径增大时，正确对象能否进入候选集，候选数增加多少？ | 候选覆盖率、平均候选数、多候选率 |
| exp2 方法对比 | 最近邻、端点几何、等权评分和完整模型的差异有多大？ | 平均关联准确率、按视图和尺寸类型的结果 |
| exp3 权重学习 | 遗传算法学习的权重与等权方案有何差别？ | 训练记录、验证选参、权重及特征可用率 |
| exp4 多视图与消融 | 跨图评分、尺寸链和各项特征分别改变了哪些匹配？ | 共标子集准确率、跨图配对 F1、纠正和变差数量 |
| exp5 鲁棒性 | 文字平移、端点偏移、界线或参考标注缺失等扰动如何影响结果？ | 相对无扰动条件的准确率变化，单位为百分点 |

## 模式和结果解读

- `--mode elements` 为默认模式。提供已成组的标注图元和几何基准，主要评价对象关联。理想输入下可能出现多种方法准确率相同的情况。
- `--mode png` 从三张合成图中提取文字和定位轴。目前未提取门洞、墙梁及标高基准，这些尺寸仍计入全体真值分母。图像模式还测试降采样和遮挡。
- `--mode both` 分别运行上述两种模式并分别保存结果。无独立比例标定时，数值特征不参与评分。若验证集选出的跨图系数为零，可用正系数对照分析敏感性。

正式结果在 `runs/association/latest/`，调试结果在 `runs/association/smoke/latest/`。直接打开 `report.html` 浏览全部图表，图片已嵌入网页，可单独复制该文件。打开 `index.html` 可进入各组报告和数据表。每组的 `results.xlsx` 和 `tables/` 保存统计表，`figures/` 保存 300 dpi 的 PNG 及 PDF、SVG 两种格式。平均关联准确率先逐栋计算再取平均，候选覆盖率按标注统计。分母为零的指标留空。

原始运行记录位于 `runs/association/runs/`，其中 exp2 至 exp4 的 `predictions.jsonl.gz` 可追溯逐栋预测。调试记录单独放在 `runs/association/smoke/runs/`。输入数据有变动时重新执行 `prepare`。同一批数据重复运行会复用缓存，需要重算时给实验命令加 `--force`。
