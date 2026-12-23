# Data Card: ProductDefect dataset snapshot

## Source

- URL: `https://github.com/zhuzongna/ProductDefect`
- Branch/commit: `main` / `cd40be7a939d185e1bc578d654f9f04a506899f1`
- Retrieved: 2026-12-23
- License: no LICENSE file found in the repository; confirm permission with the
  source owner before redistribution

## Contents

| Split | Images | Boxes |
|---|---:|---:|
| `dataset/images` + `dataset/labels` (defect) | 32 | 33 |
| `dataset/good` (normal) | 15 | 0 |
| Total | 47 | 33 |

- Classes: one class, `defect`
- Label format: normalized YOLO `class cx cy w h`
- All labels validated: 5 columns, class 0, coordinates inside `[0,1]`
- Image sizes: width 297–979, height 373–945
- Orientation: 34 portrait (19 defect + 15 normal), 13 landscape (all defect)
- Near-duplicate audit: 9 multi-image similarity clusters at cosine >= 0.80;
  examples include `defect_3_6/3_7/4_3`, `defect_3_3/3_4`,
  `defect_1_7/1_8`, and a mixed cluster containing
  `defect_2_0/2_1/good_13/good_14`

## Processing

- Non-ASCII filename `2.1·.jpg` normalized to `2_1`
- Perceptual similarity groups computed before cross-validation
- No images or labels were manually changed beyond filename normalization
- All images carry a `LEADTOOLS v22.0` JPEG comment and no EXIF; confirm whether
  these are re-exported/lossy copies
