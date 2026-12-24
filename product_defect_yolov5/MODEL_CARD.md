# Model Card: ProductDefect YOLOv5s-cls

## Intended use

Image-level binary screening (`defect` / `good`) for the 47-image ProductDefect
dataset. Intended as a high-recall first screen with human review of
low-confidence cases; not an autonomous production release gate.

## Model

- `YOLOv5s-cls`, 5-fold ensemble
- Input: 512 with letterbox padding
- Four rotations: 0/90/180/270 degrees, averaged at inference
- Weights: `models/weights/yolov5s_cls_512_fold0..4.pt`
- Threshold: `0.5`

## Validation

- Group-aware 5-fold OOF with near-duplicate images clustered together
- AUC `0.9917`, PR-AUC `0.9965`, F1 `0.9841`, FPR `0.0`, 0 FP / 1 FN
- Rotation AUC `0.973–0.994`
- No external independent test set
- One remaining missed defect: `defect_3_2` (landscape, score 0.145)

## Limitations

- 47 images is far below production data scale
- Dataset has no LICENSE; confirm reuse and redistribution rights
- YOLOv5 is AGPL-3.0
- Binary output only; no bounding boxes in the deployed interface
- Recalibrate threshold for new batches/cameras/lighting
