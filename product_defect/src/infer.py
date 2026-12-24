#!/usr/bin/env python3
"""Run calibrated binary defect/no-defect inference with a YOLO classifier ensemble.

The selected model uses 0/90/180/270-degree rotation averaging to remove the
orientation shortcut present in the tiny source dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from ultralytics import YOLO


def get_class_index(names: Any, target: str) -> int:
    if isinstance(names, dict):
        for k, v in names.items():
            if str(v).lower() == target.lower():
                return int(k)
    if isinstance(names, (list, tuple)):
        for i, v in enumerate(names):
            if str(v).lower() == target.lower():
                return i
    raise KeyError(f"Class {target!r} not found in {names!r}")


def list_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def score_detect(model: YOLO, images: list[Path], imgsz: int, device: str, tta: bool) -> np.ndarray:
    results = model.predict(
        source=[str(p) for p in images],
        imgsz=imgsz,
        conf=0.001,
        iou=0.5,
        max_det=100,
        device=device,
        verbose=False,
        augment=tta,
        stream=False,
    )
    if not isinstance(results, list):
        results = [results]
    scores = []
    for res in results:
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            conf = boxes.conf.detach().cpu().numpy().astype(float)
            scores.append(float(conf.max()))
        else:
            scores.append(0.0)
    return np.asarray(scores, dtype=float)


def score_classify(model: YOLO, images: list[Path], imgsz: int, device: str) -> np.ndarray:
    defect_idx = get_class_index(model.names, "defect")
    results = model.predict(
        source=[str(p) for p in images],
        imgsz=imgsz,
        device=device,
        verbose=False,
        stream=False,
    )
    if not isinstance(results, list):
        results = [results]
    scores = []
    for res in results:
        probs = getattr(res, "probs", None)
        if probs is None:
            scores.append(0.0)
        else:
            data = probs.data.detach().cpu().numpy().astype(float)
            scores.append(float(data[defect_idx]))
    return np.asarray(scores, dtype=float)


def aggregate(scores: list[np.ndarray], mode: str) -> np.ndarray:
    arr = np.stack(scores, axis=0)
    if mode == "mean":
        return arr.mean(axis=0)
    if mode == "max":
        return arr.max(axis=0)
    if mode == "median":
        return np.median(arr, axis=0)
    raise ValueError(mode)


def make_rotated_views(images: list[Path], rotations: list[int], tmp_dir: Path) -> dict[int, list[Path]]:
    views: dict[int, list[Path]] = {}
    for deg in rotations:
        if deg % 360 == 0:
            views[deg] = images
            continue
        out_dir = tmp_dir / f"r{deg}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_paths = []
        for img in images:
            dst = out_dir / img.name
            with Image.open(img) as im:
                im.convert("RGB").rotate(deg, expand=True).save(dst, quality=95)
            out_paths.append(dst)
        views[deg] = out_paths
    return views


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory")
    parser.add_argument("--config", type=Path, default=Path("product_defect/configs/selected_model.json"))
    parser.add_argument("--task", choices=["detect", "classify"], default=None)
    parser.add_argument("--models", type=Path, nargs="+", default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--rotations", type=int, nargs="+", default=None)
    parser.add_argument("--aggregate", choices=["mean", "max", "median"], default=None)
    parser.add_argument("--tta", action="store_true", default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-csv", type=Path, default=None)
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config.exists():
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg_dir = args.config.parent if args.config.exists() else Path.cwd()
    task = args.task or cfg["task"]
    if args.models:
        models = [p.resolve() for p in args.models]
    else:
        models = [
            (Path(p) if Path(p).is_absolute() else (cfg_dir / p)).resolve()
            for p in cfg["models"]
        ]
    imgsz = args.imgsz or int(cfg["imgsz"])
    threshold = args.threshold if args.threshold is not None else float(cfg["threshold"])
    rotations = args.rotations or [int(x) for x in cfg.get("rotations", [0])]
    agg = args.aggregate or cfg.get("ensemble", "mean")
    tta = bool(cfg.get("tta", False)) if args.tta is None else args.tta

    images = list_images(args.source)
    if not images:
        raise RuntimeError(f"No images found in {args.source}")

    model_scores: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="product_defect_rot_") as td:
        views = make_rotated_views(images, rotations, Path(td))
        for i, weight in enumerate(models):
            print(f"[{i+1}/{len(models)}] loading {weight}", flush=True)
            model = YOLO(str(weight))
            rotation_scores = []
            for deg in rotations:
                if task == "detect":
                    s = score_detect(model, views[deg], imgsz, args.device, tta)
                else:
                    s = score_classify(model, views[deg], imgsz, args.device)
                rotation_scores.append(s)
            model_scores.append(np.mean(np.stack(rotation_scores, axis=0), axis=0))

    final_scores = aggregate(model_scores, agg)
    rows = []
    for path, score in zip(images, final_scores):
        is_defect = bool(score >= threshold)
        rows.append(
            {
                "image": str(path),
                "image_id": path.stem,
                "defect_score": f"{float(score):.6f}",
                "threshold": f"{threshold:.6f}",
                "prediction": "defect" if is_defect else "good",
                "confidence": f"{(float(score) if is_defect else 1.0 - float(score)):.6f}",
                "n_models": len(models),
                "n_rotations": len(rotations),
            }
        )

    out_csv = args.save_csv or Path("product_defect/reports/predictions.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} predictions to {out_csv}")
    for r in rows:
        print(f"{r['image_id']:24s} {r['prediction']:6s} score={r['defect_score']}")


if __name__ == "__main__":
    main()
