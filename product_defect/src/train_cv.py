#!/usr/bin/env python3
"""Group-aware 5-fold CV for ProductDefect with Ultralytics YOLO.

Tasks:
  detect   : single-class YOLO11n detection; good images have empty labels.
  classify : binary YOLO11n-cls classification (defect vs good).

For each fold the script trains a model, evaluates the validation fold at a low
confidence threshold, and stores image-level scores for OOF analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ultralytics import YOLO

ROT_SUFFIX_RE = re.compile(r"_(r0|r90|r180|r270)$")


def parse_image_stem(stem: str) -> tuple[str, int]:
    m = ROT_SUFFIX_RE.search(stem)
    if not m:
        return stem, 0
    return stem[: m.start()], int(m.group(1)[1:])


def get_class_index(names: Any, target: str) -> int:
    if isinstance(names, dict):
        for k, v in names.items():
            if str(v).lower() == target.lower():
                return int(k)
    if isinstance(names, (list, tuple)):
        for i, v in enumerate(names):
            if str(v).lower() == target.lower():
                return i
    raise KeyError(f"Class {target!r} not found in model.names={names!r}")


def predict_detection(model: YOLO, images: list[Path], imgsz: int, device: str, tta: bool) -> list[dict]:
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
    out: list[dict] = []
    for res in results:
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            conf = boxes.conf.detach().cpu().numpy().astype(float)
            idx = int(np.argmax(conf))
            xywhn = boxes.xywhn.detach().cpu().numpy().astype(float)
            top_area = float(xywhn[idx, 2] * xywhn[idx, 3]) if len(xywhn) > idx else float("nan")
            out.append(
                {
                    "score": float(conf[idx]),
                    "n_boxes": int(len(conf)),
                    "top_box_area_frac": top_area,
                }
            )
        else:
            out.append({"score": 0.0, "n_boxes": 0, "top_box_area_frac": 0.0})
    return out


def predict_classification(model: YOLO, images: list[Path], imgsz: int, device: str, tta: bool) -> list[dict]:
    defect_idx = get_class_index(model.names, "defect")
    try:
        results = model.predict(
            source=[str(p) for p in images],
            imgsz=imgsz,
            device=device,
            verbose=False,
            augment=tta,
            stream=False,
        )
    except Exception:
        if not tta:
            raise
        results = model.predict(
            source=[str(p) for p in images],
            imgsz=imgsz,
            device=device,
            verbose=False,
            stream=False,
        )
    if not isinstance(results, list):
        results = [results]
    out: list[dict] = []
    for res in results:
        probs = getattr(res, "probs", None)
        if probs is None:
            out.append({"score": 0.0, "n_boxes": 0, "top_box_area_frac": 0.0})
        else:
            data = probs.data.detach().cpu().numpy().astype(float)
            out.append(
                {
                    "score": float(data[defect_idx]),
                    "n_boxes": 0,
                    "top_box_area_frac": 0.0,
                }
            )
    return out


def collect_val_images(task: str, fold_dir: Path) -> list[Path]:
    if task == "detect":
        return sorted((fold_dir / "images" / "val").glob("*.jpg"))
    imgs: list[Path] = []
    for cls_dir in sorted((fold_dir / "val").iterdir()):
        if cls_dir.is_dir():
            imgs.extend(sorted(cls_dir.glob("*.jpg")))
    return imgs


def build_train_args(args: argparse.Namespace, project: Path, name: str) -> dict[str, Any]:
    common = dict(
        data=None,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project.resolve()),
        name=name,
        exist_ok=True,
        plots=False,
        verbose=False,
        cache="ram",
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        cos_lr=True,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        freeze=args.freeze,
        save=True,
        val=True,
    )
    if args.task == "detect":
        common.update(
            mosaic=args.mosaic,
            close_mosaic=10,
            degrees=args.degrees,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            perspective=0.0,
            fliplr=0.5,
            flipud=0.0,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            mixup=0.0,
            copy_paste=0.0,
        )
    else:
        common.update(
            degrees=args.degrees,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            flipud=0.0,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            erasing=0.1,
            auto_augment="randaugment",
            dropout=args.dropout,
        )
    return common


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["detect", "classify"], required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-folds", type=int, nargs="*", default=None)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--degrees", type=float, default=10.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--variant", required=True, help="Short name for reports, e.g. det768_frz10")
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--dataset-subdir", default=None, help="Override detection/classification dataset directory")
    parser.add_argument("--reports-dir", type=Path, default=Path("product_defect/reports"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    reports_dir = args.reports_dir.resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(data_root / "manifest.csv")
    meta = manifest.set_index("image_id").to_dict("index")

    fold_ids = list(range(args.folds))
    if args.only_folds:
        fold_ids = [f for f in fold_ids if f in set(args.only_folds)]

    all_rows: list[dict] = []
    fold_summary: list[dict] = []
    t0 = time.time()

    for fold in fold_ids:
        subdir = args.dataset_subdir or ("detection" if args.task == "detect" else "classification")
        fold_dir = data_root / subdir / f"seed{args.seed}" / f"fold{fold}"
        if args.task == "detect":
            data_arg: Any = str(fold_dir / "data.yaml")
            project = args.runs_dir / "detect" / f"seed{args.seed}" / args.variant
        else:
            data_arg = str(fold_dir)
            project = args.runs_dir / "classify" / f"seed{args.seed}" / args.variant

        val_images = collect_val_images(args.task, fold_dir)
        if not val_images:
            raise RuntimeError(f"No validation images in {fold_dir}")

        print(f"[{args.variant}] fold {fold}: {len(val_images)} val images", flush=True)
        model = YOLO(str(args.model.resolve()))
        train_args = build_train_args(args, project, name=f"fold{fold}")
        train_args["data"] = data_arg
        fold_t0 = time.time()
        model.train(**train_args)
        train_sec = time.time() - fold_t0

        save_dir = Path(model.trainer.save_dir)
        best = save_dir / "weights" / "best.pt"
        if not best.exists():
            best = save_dir / "weights" / "last.pt"

        # Reload the selected weights for clean inference/evaluation.
        infer_model = YOLO(str(best))

        # Detection box metrics.
        box_map50 = box_map = box_precision = box_recall = float("nan")
        if args.task == "detect":
            try:
                vm = infer_model.val(
                    data=data_arg,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=0,
                    plots=False,
                    verbose=False,
                    conf=0.001,
                    iou=0.5,
                )
                box = getattr(vm, "box", vm)
                box_map50 = float(getattr(box, "map50", float("nan")))
                box_map = float(getattr(box, "map", float("nan")))
                box_precision = float(getattr(box, "mp", float("nan")))
                box_recall = float(getattr(box, "mr", float("nan")))
            except Exception as exc:
                print(f"WARNING: val metrics failed for fold {fold}: {exc}", flush=True)

        preds_no_tta = (
            predict_detection(infer_model, val_images, args.imgsz, args.device, tta=False)
            if args.task == "detect"
            else predict_classification(infer_model, val_images, args.imgsz, args.device, tta=False)
        )
        preds_tta = (
            predict_detection(infer_model, val_images, args.imgsz, args.device, tta=True)
            if args.task == "detect"
            else predict_classification(infer_model, val_images, args.imgsz, args.device, tta=True)
        )

        # Aggregate rotated views back to one row per base image.
        grouped: dict[str, list[tuple[int, Path, dict, dict]]] = {}
        for img_path, p0, p1 in zip(val_images, preds_no_tta, preds_tta):
            image_id, rot = parse_image_stem(img_path.stem)
            grouped.setdefault(image_id, []).append((rot, img_path, p0, p1))

        n_val_base = len(grouped)
        for image_id, views in grouped.items():
            m = meta[image_id]
            row = {
                "variant": args.variant,
                "task": args.task,
                "split_seed": args.seed,
                "fold": fold,
                "image_id": image_id,
                "label": m["label"],
                "orientation": m["orientation"],
                "source_group": m["source_group"],
                "similarity_cluster": m["similarity_cluster"],
                "image_path": str(views[0][1]),
                "score": float(np.mean([v[2]["score"] for v in views])),
                "score_tta": float(np.mean([v[3]["score"] for v in views])),
                "n_boxes": float(np.mean([v[2]["n_boxes"] for v in views])),
                "top_box_area_frac": float(np.mean([v[2]["top_box_area_frac"] for v in views])),
                "n_rotations": len(views),
                "rotation": 0 if len(views) == 1 else -1,
                "weight_path": str(best),
            }
            for rot, _, p0, _ in views:
                row[f"score_r{rot}"] = p0["score"]
            all_rows.append(row)

        fold_summary.append(
            {
                "variant": args.variant,
                "task": args.task,
                "split_seed": args.seed,
                "fold": fold,
                "n_train": int(sum(1 for _ in (fold_dir / "images" / "train").glob("*.jpg")))
                if args.task == "detect"
                else int(sum(1 for p in (fold_dir / "train").rglob("*.jpg"))),
                "n_val": n_val_base,
                "n_val_views": len(val_images),
                "train_sec": round(train_sec, 2),
                "box_map50": box_map50,
                "box_map": box_map,
                "box_precision": box_precision,
                "box_recall": box_recall,
                "best_weight": str(best),
            }
        )

    oof_df = pd.DataFrame(all_rows)
    oof_path = reports_dir / f"oof_{args.variant}.csv"
    oof_df.to_csv(oof_path, index=False)
    summary_df = pd.DataFrame(fold_summary)
    summary_path = reports_dir / f"fold_summary_{args.variant}.csv"
    summary_df.to_csv(summary_path, index=False)

    run_cfg = {
        "variant": args.variant,
        "task": args.task,
        "model": str(args.model),
        "split_seed": args.seed,
        "folds": fold_ids,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "freeze": args.freeze,
        "patience": args.patience,
        "lr0": args.lr0,
        "mosaic": args.mosaic,
        "degrees": args.degrees,
        "dropout": args.dropout,
        "elapsed_sec": round(time.time() - t0, 2),
        "oof_path": str(oof_path),
        "summary_path": str(summary_path),
    }
    cfg_path = reports_dir / f"run_config_{args.variant}.json"
    cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(json.dumps(run_cfg, indent=2))


if __name__ == "__main__":
    main()
