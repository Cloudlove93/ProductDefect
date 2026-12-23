# Model Card: ProductDefect binary defect screening

## Intended use

Image-level binary screening (`defect` / `good`) for the ProductDefect tiny
dataset. It is intended as a high-recall first screen with human review of
low-confidence cases, not as an autonomous production release gate.

## Models

### Combined model (recommended when YOLO is required)

- `YOLO11n-cls` 10-model ensemble (`freeze=10` and `freeze=0`, 5 folds each)
- Four-rotation averaging (`0/90/180/270`)
- Frozen `DINOv2 ViT-S/14` patch classifier (top-5 sliding-window score)
- Equal-weight average of the two branch scores
- Threshold: `0.67` (balanced two-split operating point)

### Few-shot patch ensemble (most stable across split seeds)

- Frozen `DINOv2 ViT-S/14` supervised patch classifier (rotation-averaged)
- Frozen `ConvNeXt-Tiny` patch anomaly branch trained only on normal-image
  patch memory; inference takes the minimum anomaly distance across four
  rotations
- Equal-weight average
- Threshold: `0.59`
- Multi-seed original-orientation AUC `0.981 ± 0.004`, F1 `0.984`, FPR `0`;
  rotation-invariant seed-42 OOF AUC `0.992`, F1 `0.984`

### Fast model

- YOLO11n-cls 10-model ensemble, four-rotation averaging
- Threshold: `0.495`
- Seed-42 OOF AUC `0.981`, F1 `0.969`, FPR `6.7%`

## Training data

- Source: `https://github.com/zhuzongna/ProductDefect`, commit `cd40be7`
- 32 defect images (33 bounding boxes), 15 normal images
- One class: `defect`
- Image widths 297–979 px, heights 373–945 px
- All normal images are portrait; defect images include landscape and portrait

## Validation protocol

- Group-aware 5-fold split, with near-duplicate images clustered by 64×64
  grayscale cosine similarity >= 0.80 and kept in the same fold
- No external independent test set exists
- Reports include OOF metrics, nested threshold estimates, rotation stress
  tests, and bootstrap confidence intervals; treat all estimates as small-sample
  estimates

## Known failure/usage caveats

- 47 images is far below a production data scale; metrics have wide uncertainty
- Dataset repository has no LICENSE/README; confirm reuse and redistribution
  permission before releasing weights or derived data
- Rotation augmentation assumes orientation is not class-defining; verify on
  the real product
- Patch models are slow at inference because of multi-scale sliding windows
- This model does not output bounding boxes in the deployed binary interface
- Thresholds must be recalibrated on any new batch/camera/lighting setup
