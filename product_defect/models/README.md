# Model weights

This repository contains code, configuration and evaluation reports. Large
weights are intentionally not committed to the normal Git history.

The verified local weight bundle is under:

```text
product_defect/models/weights/
```

The file-level checksums and sizes are recorded in `MODELS_MANIFEST.csv`.
For a public PR/release, publish the bundle as a GitHub Release asset or Git
LFS object, and keep this manifest in the repository.

Groups:

- `cls512_rot4_frz10` / `cls512_rot4_frz0`: 10 YOLO11n-cls fold checkpoints used
  by the fast and combined models.
- `patch_dino_logreg`: 5 fold logistic-regression classifiers for the DINOv2
  patch branch.
- `patch_dino_backbone`: DINOv2 ViT-S/14 state dict; can alternatively be
  downloaded by `timm` if the release omits pretrained backbones.
- `patch_convnext_anomaly_memory`: 5 fold normal-patch memory banks.
- `patch_convnext_anomaly_backbone`: ConvNeXt-Tiny state dict.

Do not paste the 100+ MB pretrained backbones into a normal PR; use a release
asset or Git LFS after confirming the upstream model licenses.
