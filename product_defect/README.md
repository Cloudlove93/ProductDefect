# ProductDefect 二分类缺陷检测

本目录是针对 `https://github.com/zhuzongna/ProductDefect`（commit `cd40be7`）的小样本“有缺陷/正常”分类方案。任务是图片级二分类，不是缺陷定位；输入一张图片，输出 `defect` 或 `good` 以及缺陷分数。

## 数据审计

| 项目 | 结果 |
|---|---:|
| 缺陷图 | 32 张，33 个 `defect` 框 |
| 正常图 | 15 张，无框 |
| 合计 | 47 张 |
| 类别 | 1 类：`defect` |
| 图像尺寸 | 宽 297–979，高 373–945 |
| 方向 | 34 张竖图（19 缺陷 + 15 正常），13 张横图（全为缺陷） |
| 标签格式 | YOLO，归一化 `class cx cy w h`，全部合法 |
| 重复 | 无完全重复图片；但存在多组近重复场景 |

数据中有 9 组近重复图片簇（64×64 灰度余弦相似度 ≥ 0.80），例如：

- `defect_3_6 / defect_3_7 / defect_4_3`
- `defect_3_3 / defect_3_4`
- `defect_1_7 / defect_1_8`
- `defect_2_0 / defect_2_1 / good_13 / good_14`
- `defect_2_3 / defect_2_4 / defect_2_5 / defect_3_0`
- `defect_2_7 / defect_2_9`
- `good_10 / good_11`

因此所有划分都使用 **按相似度簇分组的 5 折交叉验证**，避免近重复图片同时进入训练和验证。相似度明细在 `data/derived/similarity_pairs_top.csv`，划分在 `data/derived/splits.csv`。

另一个关键问题是：**15 张正常图全部是竖图，而缺陷图横竖混合**。未做旋转增强的分类模型会利用方向捷径：将正常图旋转 90° 后，模型给出的缺陷概率均值从约 0.40 升至约 0.98。最终方案因此加入了 0°/90°/180°/270° 旋转视图。

## 最终模型族

为了在小样本下比较不同思路，保留了三套推理模式：

### A. 快速版：YOLO11n-cls 集成（推荐用于速度优先）

- 架构：`YOLO11n-cls`（Ultralytics 8.4.254），二分类 `defect` / `good`
- 输入：`imgsz=512`
- 预训练：COCO `yolo11n-cls.pt`
- 训练：60 epoch，AdamW，`lr0=0.001`，`dropout=0.2`，随机增强，早停 20
- 两个互补配置各 5 折：`freeze=10` 和 `freeze=0`，共 10 个模型
- 推理：0°/90°/180°/270° 四方向旋转平均，再对 10 个模型平均
- 阈值：`0.495`

### B. 最稳的 few-shot 单模型：DINOv2 局部 patch 分类器

- 冻结 DINOv2 ViT-S/14 特征，只训练 L2 逻辑回归
- 训练 patch 来自缺陷框 1.5×/2.0×/3.0× 上下文、正常图随机 patch、缺陷图背景 patch，并做四方向旋转
- 推理时用 `[80, 128, 192, 288]` 多尺度滑动窗口，取 top-5 窗口分数
- 5 折模型集成；在 3 个划分种子上 AUC `0.976 ± 0.008`、F1 `0.974 ± 0.009`、FPR `2.2%`
- 旋转压力测试 0°/90°/180°/270° 的 AUC 为 `0.981–0.996`，方向鲁棒性很好
- 阈值约为 `0.90`（单独使用 patch 分支时）

### C. 最高准确率：YOLO + DINOv2 patch 组合（默认推荐）

- 对 YOLO 分支的 10 模型四方向平均分数和 patch 分支的 5 模型 top-5 分数做等权平均
- 最终配置：`product_defect/configs/selected_combined.json`
- 平衡阈值：`0.67`

seed 42/43 两个 group-aware 划分上的组合结果：

| 划分 | ROC-AUC | Best F1 | 固定 0.67 的 FP / FN |
|---|---:|---:|---:|
| seed 42 | 1.000 | 1.000 | 0 / 2 |
| seed 43 | 0.981 | 0.968 | 3 / 1 |

固定 0.67 在两个划分上平均 Recall 约 95.3%，平均 FPR 约 10%，平均 F1 约 95.3%。seed 42 在 0.63–0.65 时可以达到 0 FP / 0 FN，但 seed 43 的误报会明显上升，所以没有采用更紧的阈值。


### D. 最稳的 few-shot 方案：DINOv2 监督 patch + ConvNeXt patch 异常

- DINOv2 patch 监督分类器（top-5 滑窗）负责定位缺陷；
- ConvNeXt patch 异常分支只用正常图建立记忆库（PatchCore-lite），负责发现未知异常；
- 异常分支单独测试发现 90°/270° 有方向偏差（AUC 只有 0.696），因此推理时：
  - DINOv2 patch 分数对 0°/90°/180°/270° 取平均；
  - ConvNeXt anomaly 分数对 0°/90°/180°/270° 取最小值；
- 两者等权平均，旋转不变阈值 `0.59`；
- 原方向 3 个划分种子：AUC `0.981 ± 0.004`、F1 `0.984`、Recall `0.969`、FPR `0`；
- 旋转不变 seed42 OOF：AUC `0.992`、F1 `0.984`、0 FP / 1 FN；
- 适合不强制使用 YOLO、但要求跨划分和方向稳定的场景，代价是推理更慢（两个 backbone × 四个方向）。

更完整的 few-shot 方法调研与对比见 `product_defect/reports/FEWSHOT_BENCHMARK.md`。

## 验证结果

所有指标均为 **group-aware 5-fold out-of-fold**，即每张图只由其训练时未见过该图的折模型评分。

| 模型 | ROC-AUC | PR-AUC | OOF F1 | OOF Recall | OOF FPR | Nested F1 |
|---|---:|---:|---:|---:|---:|---:|
| 检测基线 `det768_frz10` | 0.658 | 0.725 | 0.865 | 1.000 | 0.667 | 0.833 |
| 未旋转分类 `cls512_frz10` | 0.931 | 0.976 | 0.938 | 0.938 | 0.133 | 0.921 |
| 旋转分类 `cls512_rot4_frz10` | 0.963 | 0.984 | 0.939 | 0.969 | 0.200 | 0.921 |
| 旋转全量微调 `cls512_rot4_frz0` | 0.948 | 0.981 | 0.938 | 0.938 | 0.133 | 0.921 |
| **YOLO-only 10 模型集成** | **0.981** | **0.992** | **0.969** | **0.969** | **0.067** | **0.935** |

YOLO-only 集成模型在阈值 0.495 时：

- 47 张中错误 2 张：1 个误报（`good_5`，分数 0.555），1 个漏检（`defect_2_1`，分数 0.330）
- Accuracy 95.7%，Precision 96.9%，Recall 96.9%，F1 96.9%
- 正常图 FPR 6.7%（1/15），缺陷漏检率 3.1%（1/32）
- `nested`（每折用其余折选阈值再评估）F1 93.5%，Recall 90.6%，FPR 6.7%

因为样本只有 47 张，bootstrap 95% 置信区间仍然较宽（固定阈值 0.495）：

| 指标 | 点估计 | 95% CI |
|---|---:|---:|
| ROC-AUC | 0.981 | 0.940–1.000 |
| F1 | 0.968 | 0.921–1.000 |
| FPR | 6.7% | 0%–20% |

旋转压力测试（集成模型，按不同方向单独计算）：

| 视图 | ROC-AUC | Best F1 | FPR |
|---|---:|---:|---:|
| 原图 0° | 0.988 | 0.970 | 0.133 |
| 90° | 0.944 | 0.923 | 0.200 |
| 180° | 0.977 | 0.969 | 0.067 |
| 270° | 0.975 | 0.952 | 0.067 |
| 四方向平均 | 0.981 | 0.969 | 0.067 |

旋转增强显著削弱了“横图=缺陷、竖图=正常”的捷径；四方向平均后，AUC 在各方向保持在 0.94–0.99。

## 使用推理

模型权重和配置位于：

- 模型：`product_defect/models/weights/`（已随 PR 打包，约 116MB）
- YOLO 配置：`product_defect/configs/selected_model.json`
- Patch 配置：`product_defect/configs/patch_dino_model.json`
- 组合配置：`product_defect/configs/selected_combined.json`
- few-shot patch 配置：`product_defect/configs/selected_fewshot.json`
- 权重清单与 SHA256：`product_defect/models/MODELS_MANIFEST.csv`

在仓库根目录运行：

```bash
# 最高准确率：YOLO 10 模型 + DINOv2 patch 5 模型
.venv/bin/python product_defect/src/infer_combined.py \
  --source /path/to/images \
  --config product_defect/configs/selected_combined.json \
  --save-csv product_defect/reports/predictions_combined.csv

# 最稳的 few-shot patch 方案（不使用 YOLO）
.venv/bin/python product_defect/src/infer_fewshot_patch_ensemble.py \
  --source /path/to/images \
  --config product_defect/configs/selected_fewshot.json \
  --save-csv product_defect/reports/predictions_fewshot.csv

# 速度优先：仅 YOLO 10 模型
.venv/bin/python product_defect/src/infer.py \
  --source /path/to/images \
  --config product_defect/configs/selected_model.json \
  --save-csv product_defect/reports/predictions_yolo.csv
```

`infer_combined.py` 会输出：

- `yolo_score`：YOLO 10 模型 × 4 个旋转视图的平均缺陷概率
- `patch_score`：DINOv2 局部 patch 分类器的 top-5 滑窗分数
- `defect_score`：两者 0.5 / 0.5 平均
- `prediction`：按阈值 `0.67` 输出 `defect` / `good`
- `best_patch_size / best_patch_x / best_patch_y`：最高分局部窗口（可辅助定位）

patch 模型需要加载 84 MB 的 DINOv2 ViT-S/14 权重和 5 个逻辑回归分类器；完整滑动窗口推理比 YOLO-only 慢，适合离线筛查或人工复核前的高精度初筛。

## 复现训练

环境依赖见 `product_defect/requirements.txt`。训练前需准备 PyTorch/cu128 环境和 `yolo11n-cls.pt` 预训练权重。

```bash
# 1. 规范化数据、做相似度分组和 5 折划分
.venv/bin/python product_defect/src/prepare_dataset.py \
  --raw-root dataset \
  --out-root data/derived \
  --folds 5 --seeds 42 --similarity-threshold 0.80

# 2. 生成 0/90/180/270 旋转分类视图
.venv/bin/python product_defect/src/make_rotated_views.py \
  --data-root data/derived --out-subdir classification_rot4 --seeds 42

# 3. 训练两个互补配置（各 5 折）
.venv/bin/python product_defect/src/train_cv.py \
  --task classify --model checkpoints/pretrained/yolo11n-cls.pt \
  --variant cls512_rot4_frz10 --seed 42 --imgsz 512 --epochs 60 \
  --batch 16 --freeze 10 --patience 20 --dataset-subdir classification_rot4

.venv/bin/python product_defect/src/train_cv.py \
  --task classify --model checkpoints/pretrained/yolo11n-cls.pt \
  --variant cls512_rot4_frz0 --seed 42 --imgsz 512 --epochs 60 \
  --batch 16 --freeze 0 --patience 20 --dataset-subdir classification_rot4

# 4. 合并 OOF 并评估
.venv/bin/python product_defect/src/ensemble_oof.py \
  product_defect/reports/oof_cls512_rot4_frz10.csv \
  product_defect/reports/oof_cls512_rot4_frz0.csv \
  --out product_defect/reports/oof_ensemble_cls512_rot4.csv \
  --variant ensemble_cls512_rot4

.venv/bin/python product_defect/src/evaluate.py \
  product_defect/reports/oof_ensemble_cls512_rot4.csv \
  --out product_defect/reports/metrics_ensemble_cls512_rot4.csv \
  --json-out product_defect/reports/metrics_ensemble_cls512_rot4.json
```

## 关键限制

1. 数据只有 47 张图（15 张正常），指标不确定性很大；这不是外部独立测试。
2. 正常图全部是竖图，旋转增强假设产品方向不携带类别含义；如果实际产线方向固定，应重新评估。
3. 近重复分组基于 64×64 灰度余弦相似度，可能还有未识别的同批次近似图。
4. 数据仓库没有 README、License 或采集说明；生产使用前需确认授权和数据来源。
5. 目前是图片级 `defect/good` 分类，不输出缺陷框。若以后需要定位，需要更多带框数据重新训练检测模型。
6. 建议暂时定位为“初筛 + 低置信度人工复核”，不要直接作为自动放行依据。

## 参考报告文件

- `product_defect/reports/model_comparison.csv`：全部模型对比
- `product_defect/reports/metrics_ensemble_cls512_rot4.csv`：最终模型各阈值/策略指标
- `product_defect/reports/oof_ensemble_cls512_rot4.csv`：47 张图的 OOF 分数
- `product_defect/reports/stress_rotation_summary_ensemble_cls512_rot4.csv`：旋转压力测试
- `product_defect/reports/bootstrap_ci_ensemble_cls512_rot4.csv`：bootstrap 置信区间
