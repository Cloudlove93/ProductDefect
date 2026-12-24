# PR: Add YOLOv5s-cls 5-fold defect detection model and weights

## Summary

- Adds a standalone `product_defect_yolov5/` package
- Uses `YOLOv5s-cls` with a letterbox classification transform patch
- Implements group-aware 5-fold CV on the 47-image ProductDefect dataset
- Bundles the selected 5-fold YOLOv5s-cls weights (about 40 MB)

## Results (group-aware OOF, 47 images)

- ROC-AUC: 0.9917
- PR-AUC: 0.9965
- F1: 0.9841
- Precision: 1.0
- Recall: 0.96875
- FPR: 0.0 (0 FP / 1 FN at threshold 0.5)
- Nested F1: 0.9677
- Rotation stress AUC: 0.973–0.994

The selected weights are in `product_defect_yolov5/models/weights/`, with
SHA256 checksums in `models/MODELS_MANIFEST.csv`.

## Notes

- YOLOv5 code is not vendored; apply
  `product_defect_yolov5/patches/yolov5_product_defect.patch` to YOLOv5 commit
  `a32ad98`.
- Dataset has no LICENSE; confirm redistribution permission before publishing.
- All numbers are small-sample OOF estimates; no external test set.
