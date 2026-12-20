# dataset_500 描述性分析

三个脚本，按顺序跑即可；换数据集只改路径。

```bash
python analysis/build_features.py dataset_500   # 扫样本 -> features.csv / members.csv.gz（~11 s）
python analysis/plots.py                        # A–E 共 16 张图 + summary.json（~8 s）
python analysis/labels.py                       # F 模块 4 张图 + labels_summary.json（~90 s）
python analysis/report.py                       # 组装 report.html（单页自包含）
```

## 产物

| 文件 | 内容 |
|---|---|
| `features.csv` | 每样本一行，170 列：参数、按 role 的构件数、按 kind 的连接数、工程量、标注统计、几何检查、文件体积、完整性 |
| `members.csv.gz` | 每个构件一行（346,610 行）：role / 截面 / 轴线长度 / 质量 / 体积 |
| `figures/*.png` | 图 1–16，300 dpi，中文标签 |
| `summary.json` | 报告里引用的关键数字与离群样本清单 |
| `labels_summary.json` | 检测标签统计（类别、可见性、包围盒、边长） |
| `report.html` | 单页报告，图片以 base64 内嵌，可离线打开 |

## 口径说明

- **用钢量**取 `geometry_check.json` 里逐构件的 `volume_m3` × 7850 kg/m³，
  是 IFC 实体的真实体积，不是截面估算（`mass_source_volume_share` 列可核查覆盖率，本数据集为 1.0）。
- **单位用钢量**分母是占地 `span × length_m`（不是屋面展开面积）；展开面积口径另存为
  `mass_per_m2_roof`。
- **秩相关**用「秩上的皮尔逊」实现，不依赖 scipy（环境里没装）。
- **标注统计**只覆盖有 `engineering/annotations.json` 的样本；缺产物时该列留空（不是 0），
  以免把「没有这张图」当成「这张图没有标注」。

## 当前状态

- `engineering/` 标注图纸：**500/500 齐全**（原 212 个 + 补跑 288 个，
  记录见 `dataset_500/resume_exports_report.json`，校验源文件未改动）。
- `training_labels/`（COCO 检测标签）：**已导出并通过校验**（3,000 幅图 / 858,467 个实例 /
  24 类；`label_audit.json` 里 `ok: true`）。
  注意：这台机器 30 GB 内存下 `export_training_labels` 的整包校验峰值约 22 GB，
  如果并发跑别的东西容易被 OOM 杀掉；`resume_exports --export-labels` 期间就被杀过一次，
  之后单独跑 `python -m portal_bim.params.export_training_labels <pending> --audit-only`
  校验通过才发布。
- 生成器的截面从固定表随机抽取、不随跨度缩放，因此 kg/m² 分布右偏；这是构造简化，
  数据集里 `structural_design_verified` 已标为 `false`。
