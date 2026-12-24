# ProductDefect YOLOv5s-cls

YOLOv5 classification experiment for the 47-image ProductDefect dataset
(`https://github.com/zhuzongna/ProductDefect`, commit `cd40be7`). This directory
contains a 5-fold `YOLOv5s-cls` ensemble, evaluation reports, training code and
the selected trained weights.

## Model

- Architecture: `YOLOv5s-cls` (4.17M parameters)
- Upstream YOLOv5 commit: `a32ad98`
- Input size: `imgsz=512`
- Training: 40 epochs per fold, AdamW, `lr0=0.001`, `weight_decay=0.0005`,
  dropout `0.2`, label smoothing `0.1`
- Data: 32 defect / 15 normal images; group-aware 5-fold split with
  near-duplicate clusters kept together
- Train/validation views: 0 / 90 / 180 / 270-degree rotations
- Inference: mean defect probability over the 5 fold models and 4 rotations
- Selected threshold: `0.5`

### YOLOv5 preprocessing patch

The stock YOLOv5 classification transform uses a center crop, which can remove
small defects near image borders. The selected experiment applies
`patches/yolov5_product_defect.patch`, which changes the classification
transform to letterbox padding while preserving the full field of view and adds
horizontal-flip, color-jitter and small-affine augmentation during training.
The patch also uses `opencv-python-headless` in `requirements.txt`.

## Results

All metrics are group-aware 5-fold out-of-fold results on the 47 images.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.9917 |
| PR-AUC | 0.9965 |
| Best F1 | 0.9841 |
| Precision at best F1 | 1.0000 |
| Recall at best F1 | 0.96875 |
| FPR at best F1 | 0.0000 |
| OOF F1 at fixed threshold 0.5 | 0.9841 |
| OOF FP / FN at threshold 0.5 | 0 / 1 |
| Nested F1 | 0.9677 |
| Nested Recall | 0.9375 |
| Nested FPR | 0.0000 |

Bootstrap 95% confidence interval at threshold 0.5:

| Metric | Estimate | 95% CI |
|---|---:|---:|
| ROC-AUC | 0.9916 | 0.9667–1.000 |
| F1 | 0.9840 | 0.9508–1.000 |
| Recall | 0.9690 | 0.9063–1.000 |
| FPR | 0.0000 | 0.0000–0.0000 |

The only missed defect at threshold 0.5 is `defect_3_2` (landscape, score
0.145). A separate 640-pixel run on the hardest fold did not recover it
(`score=0.038`); 512 was retained.

### Rotation stress

| View | ROC-AUC | Best F1 | FPR |
|---|---:|---:|---:|
| 0° | 0.9833 | 0.9677 | 0.000 |
| 90° | 0.9729 | 0.9677 | 0.000 |
| 180° | 0.9938 | 0.9841 | 0.000 |
| 270° | 0.9875 | 0.9841 | 0.000 |
| Four-direction mean | 0.9917 | 0.9841 | 0.000 |

## Selected weights

The five fold checkpoints are bundled under:

```text
product_defect_yolov5/models/weights/
  yolov5s_cls_512_fold0.pt
  ...
  yolov5s_cls_512_fold4.pt
```

Checksums are in `models/MODELS_MANIFEST.csv`. These are custom trained
checkpoints; the upstream pretrained initialization `yolov5s-cls.pt` is not
bundled.

## Inference

The YOLOv5 code is not vendored. Clone it separately and apply the preprocessing
patch:

```bash
# From the repository root
git clone https://github.com/ultralytics/yolov5 product_defect_yolov5/third_party/yolov5
git -C product_defect_yolov5/third_party/yolov5 checkout a32ad98
git -C product_defect_yolov5/third_party/yolov5 apply \
  ../../product_defect_yolov5/patches/yolov5_product_defect.patch
python -m pip install -r product_defect_yolov5/third_party/yolov5/requirements.txt
```

Then run:

```bash
python product_defect_yolov5/src/infer_yolov5.py \
  --source /path/to/images \
  --config product_defect_yolov5/configs/selected_yolov5.json \
  --save-csv product_defect_yolov5/reports/predictions.csv
```

`--source` can be a file or directory. The output contains `defect_score`,
`prediction` (`defect`/`good`), `threshold`, `confidence`, and the ensemble
counts.

## Reproduce training

Prepare the group-aware split and rotated classification views from `dataset/`:

```bash
python product_defect_yolov5/src/prepare_dataset.py \
  --raw-root dataset --out-root product_defect_yolov5/data/derived \
  --folds 5 --seeds 42 --similarity-threshold 0.80

python product_defect_yolov5/src/make_rotated_views.py \
  --data-root product_defect_yolov5/data/derived \
  --out-subdir classification_rot4 --seeds 42
```

Train all five folds and write OOF scores:

```bash
python product_defect_yolov5/src/train_yolov5_cv.py \
  --yolov5-root product_defect_yolov5/third_party/yolov5 \
  --data-root product_defect_yolov5/data/derived \
  --model yolov5s-cls.pt --variant yolov5s_cls_512_ep40 \
  --seed 42 --folds 0 1 2 3 4 --epochs 40 --imgsz 512 \
  --batch-size 32 --optimizer AdamW --lr0 0.001 --decay 0.0005 \
  --dropout 0.2 --label-smoothing 0.1 --device 0 --workers 0 --cache ram \
  --runs-dir product_defect_yolov5/runs \
  --out-dir product_defect_yolov5/reports
```

## Limitations

- Only 47 images (15 normal); no external independent test set
- All metrics are small-sample OOF estimates
- Dataset repository has no LICENSE; confirm redistribution permission before
  releasing weights
- YOLOv5 is AGPL-3.0; review the upstream license before commercial use
- Thresholds must be recalibrated on new cameras, lighting or product batches
