# Selected YOLOv5s-cls weights

The selected model is a 5-fold `YOLOv5s-cls` ensemble trained with:

- `imgsz=512`
- 40 epochs per fold
- AdamW, `lr0=0.001`, `weight_decay=0.0005`, dropout `0.2`
- 0/90/180/270-degree rotated training view

The five checkpoints are bundled in `product_defect_yolov5/models/weights/`:

```text
yolov5s_cls_512_fold0.pt
...
yolov5s_cls_512_fold4.pt
```

Checksums and sizes are in `MODELS_MANIFEST.csv`. The upstream pretrained
initialization `yolov5s-cls.pt` is not bundled; it is downloaded by YOLOv5 or
placed in the YOLOv5 checkout when reproducing training.
