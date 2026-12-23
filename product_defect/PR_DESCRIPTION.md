# PR: Add ProductDefect tiny-data defect detection benchmark and models

## Summary

- Adds a group-aware, leak-resistant evaluation harness for the 47-image
  ProductDefect dataset
- Adds YOLO11n-cls training/inference with four-rotation averaging
- Adds DINOv2/ConvNeXt patch-level few-shot classifiers and a normal-only patch
  anomaly branch
- Adds a rotation-invariant combined inference mode and a few-shot patch ensemble
- Adds reports: OOF metrics, nested thresholds, rotation stress tests, bootstrap
  confidence intervals, and a model zoo comparison
- Adds model/data cards and third-party notices

## Best result (seed-42 group-aware OOF, 47 images)

- YOLO11n-cls 10-model ensemble + DINOv2 patch: AUC 1.000, F1 1.000
  (threshold 0.664; fixed 0.67 gives 0 FP / 2 FN)
- Seed-43 YOLO11n-cls 10-model ensemble + DINOv2 patch: AUC 0.981, F1 0.968
- Most stable pure few-shot ensemble (DINOv2 patch + ConvNeXt patch anomaly):
  three-seed AUC 0.981 ± 0.004, F1 0.984, FPR 0; rotation-invariant seed-42
  OOF AUC 0.992, F1 0.984
- Dataset has no external test set; all numbers are small-sample OOF estimates

## Weights

The selected combined-model weights are bundled under
`product_defect/models/weights/` (about 116 MB: 10 YOLO checkpoints, 5 DINOv2
patch classifiers and the DINOv2 ViT-S/14 state dict). Checksums are recorded in
`product_defect/models/MODELS_MANIFEST.csv`.

The optional few-shot comparison branch is not bundled to avoid adding another
~170 MB; see `reports/FEWSHOT_BENCHMARK.md` and `models/README.md`.

## Test commands

```bash
.venv/bin/python product_defect/src/infer_combined.py \
  --source /path/to/images \
  --config product_defect/configs/selected_combined.json \
  --save-csv product_defect/reports/predictions_combined.csv

.venv/bin/python product_defect/src/infer_fewshot_patch_ensemble.py \
  --source /path/to/images \
  --config product_defect/configs/selected_fewshot.json \
  --save-csv product_defect/reports/predictions_fewshot.csv
```
