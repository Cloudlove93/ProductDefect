#!/usr/bin/env python3
"""Image-level defect inference with a YOLOv5 classification ensemble."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def list_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def rotate_bgr(im: np.ndarray, deg: int) -> np.ndarray:
    deg = deg % 360
    if deg == 0:
        return im
    if deg == 90:
        return cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(im, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation: {deg}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--yolov5-root", type=Path, default=None)
    parser.add_argument("--weights", type=Path, nargs="+", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--rotations", type=int, nargs="+", default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-csv", type=Path, default=Path("product_defect_yolov5/reports/predictions.csv"))
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config and args.config.exists() else {}
    cfg_dir = args.config.parent if args.config else Path.cwd()
    root = args.yolov5_root or (cfg_dir / cfg["yolov5_root"] if cfg.get("yolov5_root") else None)
    if root is None:
        raise SystemExit("--yolov5-root or config.yolov5_root is required")
    root = root.resolve()
    if args.weights:
        weights = [p.resolve() for p in args.weights]
    else:
        weights = [(Path(p).resolve() if Path(p).is_absolute() else (cfg_dir / p).resolve()) for p in cfg["weights"]]
    imgsz = args.imgsz or int(cfg.get("imgsz", 512))
    threshold = args.threshold if args.threshold is not None else float(cfg["threshold"])
    rotations = args.rotations or [int(x) for x in cfg.get("rotations", [0, 90, 180, 270])]

    sys.path.insert(0, str(root))
    from models.experimental import attempt_load  # noqa: E402
    from utils.augmentations import classify_transforms  # noqa: E402
    from utils.torch_utils import select_device  # noqa: E402

    device = select_device(args.device)
    models = [attempt_load(str(w), device=device, fuse=False).eval() for w in weights]
    names = getattr(models[0], "names", None) or {0: "defect", 1: "good"}
    defect_idx = next((int(k) for k, v in names.items() if str(v).lower() == "defect"), 0)
    transform = classify_transforms(imgsz, augment=False)
    images = list_images(args.source)
    if not images:
        raise RuntimeError(f"No images found: {args.source}")

    rows = []
    with torch.no_grad():
        for path in images:
            im = cv2.imread(str(path))
            if im is None:
                raise RuntimeError(f"Failed to read {path}")
            scores = []
            for deg in rotations:
                x = transform(rotate_bgr(im, deg)).unsqueeze(0).to(device)
                for model in models:
                    logits = model(x)
                    scores.append(float(torch.softmax(logits, dim=1)[0, defect_idx].item()))
            score = float(np.mean(scores))
            pred = "defect" if score >= threshold else "good"
            rows.append(
                {
                    "image": str(path),
                    "image_id": path.stem,
                    "defect_score": f"{score:.6f}",
                    "threshold": f"{threshold:.6f}",
                    "prediction": pred,
                    "confidence": f"{(score if pred == 'defect' else 1.0 - score):.6f}",
                    "n_models": len(models),
                    "n_rotations": len(rotations),
                }
            )

    args.save_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.save_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} predictions to {args.save_csv}")
    for r in rows:
        print(f"{r['image_id']:24s} {r['prediction']:6s} score={r['defect_score']}")


if __name__ == "__main__":
    main()
