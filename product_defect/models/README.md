# Selected model weights

This PR bundles the weights for the selected combined model:

```text
product_defect/models/weights/
  cls512_rot4_frz10_fold0..4.pt     # YOLO11n-cls ensemble, freeze=10
  cls512_rot4_frz0_fold0..4.pt      # YOLO11n-cls ensemble, freeze=0
  patch_dino/fold0..4.joblib        # DINOv2 patch logistic classifiers
  patch_dino/dinov2_vits14_state_dict.pt
```

Total size is about 116 MB. Checksums are in `MODELS_MANIFEST.csv`.
These files support `configs/selected_combined.json` and
`configs/selected_model.json`.

The historical few-shot comparison (ConvNeXt patch anomaly) is documented in
`reports/FEWSHOT_BENCHMARK.md`; its optional memory-bank weights are not bundled
here to avoid adding another ~170 MB to the PR. The dataset repository has no
LICENSE file; confirm redistribution permission before publishing weights.
