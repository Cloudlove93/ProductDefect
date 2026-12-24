#!/usr/bin/env python3
"""Measure orientation shortcut by scoring every val image at 0/90/180/270 deg."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_cv import predict_classification, predict_detection  # noqa: E402


def best_f1(y: np.ndarray, s: np.ndarray) -> tuple[float, float, float, float]:
    thresholds = np.unique(np.r_[s, np.nextafter(s.max(), np.inf)])
    best = (-1.0, 0.0)
    for t in thresholds:
        pred = s >= t
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (f1, float(t))
    f1_best, th = best
    pred = s >= th
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    return f1_best, prec, rec, fpr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--task", choices=["detect", "classify"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--reports-dir", type=Path, default=Path("product_defect/reports"))
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    root = args.data_root.resolve()
    splits = pd.read_csv(root / "splits.csv")
    splits = splits[splits["seed"] == args.seed]
    manifest = pd.read_csv(root / "manifest.csv").set_index("image_id")
    rot_dir = root / "normalized" / "rot"
    rows = []
    for fold in range(args.folds):
        weight = args.runs_dir / ("detect" if args.task == "detect" else "classify") / f"seed{args.seed}" / args.variant / f"fold{fold}" / "weights" / "best.pt"
        if not weight.exists():
            raise FileNotFoundError(weight)
        model = YOLO(str(weight))
        val_ids = splits[splits["fold"] == fold]["image_id"].tolist()
        views_by_deg: dict[int, list[Path]] = {d: [] for d in (0, 90, 180, 270)}
        for iid in val_ids:
            for d in views_by_deg:
                p = rot_dir / f"{iid}_r{d}.jpg"
                if not p.exists():
                    raise FileNotFoundError(p)
                views_by_deg[d].append(p)
        per_deg: dict[int, list[dict]] = {}
        for d, paths in views_by_deg.items():
            if args.task == "detect":
                per_deg[d] = predict_detection(model, paths, args.imgsz, args.device, tta=False)
            else:
                per_deg[d] = predict_classification(model, paths, args.imgsz, args.device, tta=False)
        for i, iid in enumerate(val_ids):
            m = manifest.loc[iid]
            row: dict[str, Any] = {
                "variant": args.variant,
                "fold": fold,
                "image_id": iid,
                "label": m["label"],
                "orientation": m["orientation"],
            }
            for d in views_by_deg:
                row[f"score_r{d}"] = per_deg[d][i]["score"]
            row["score_rot_mean"] = float(np.mean([per_deg[d][i]["score"] for d in views_by_deg]))
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = args.reports_dir / f"stress_rotation_{args.variant}.csv"
    df.to_csv(out_csv, index=False)
    y = (df["label"] == "defect").astype(int).to_numpy()
    summary = []
    for col in ["score_r0", "score_r90", "score_r180", "score_r270", "score_rot_mean"]:
        s = df[col].to_numpy(dtype=float)
        f1, prec, rec, fpr = best_f1(y, s)
        summary.append(
            {
                "variant": args.variant,
                "score_col": col,
                "roc_auc": float(roc_auc_score(y, s)),
                "pr_auc": float(average_precision_score(y, s)),
                "best_f1": float(f1),
                "precision": float(prec),
                "recall": float(rec),
                "fpr": float(fpr),
                "mean_defect": float(s[y == 1].mean()),
                "mean_good": float(s[y == 0].mean()),
            }
        )
    summary_df = pd.DataFrame(summary)
    summary_csv = args.reports_dir / f"stress_rotation_summary_{args.variant}.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
