#!/usr/bin/env python3
"""Evaluate image-level OOF scores for binary defect/no-defect classification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    accuracy = (tp + tn) / max(1, len(y_true))
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def choose_best_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    candidates = np.unique(np.concatenate([scores, [np.nextafter(scores.max(), np.inf)]]))
    best = (-1.0, 0.0)
    for t in candidates:
        m = binary_metrics(y_true, scores, float(t))
        key = (m["f1"], m["precision"])
        if key > best:
            best = key
        if m["f1"] > best[0]:
            best = (m["f1"], m["precision"])
    # Recompute to return the threshold with the best F1 (tie-break: higher threshold)
    f1s = []
    for t in candidates:
        m = binary_metrics(y_true, scores, float(t))
        f1s.append((m["f1"], float(t), m["precision"]))
    max_f1 = max(x[0] for x in f1s)
    tied = [x for x in f1s if abs(x[0] - max_f1) < 1e-12]
    tied.sort(key=lambda x: (x[2], x[1]), reverse=True)
    return tied[0][1]


def choose_recall_threshold(y_true: np.ndarray, scores: np.ndarray, target_recall: float = 0.95) -> float:
    candidates = np.unique(scores)
    # Largest threshold that still achieves target recall.
    for t in sorted(candidates, reverse=True):
        m = binary_metrics(y_true, scores, float(t))
        if m["recall"] >= target_recall:
            return float(t)
    return float(max(0.0, scores.min() - 1e-6))


def choose_fpr_threshold(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.10) -> float:
    candidates = np.unique(np.concatenate([scores, [np.nextafter(scores.max(), np.inf)]]))
    best = (-1.0, float(candidates.max()))
    for t in sorted(candidates):
        m = binary_metrics(y_true, scores, float(t))
        if m["fpr"] <= max_fpr and m["recall"] > best[0]:
            best = (m["recall"], float(t))
    return best[1]


def nested_threshold_metrics(
    df: pd.DataFrame,
    score_col: str,
    mode: str,
    param: float | None = None,
) -> dict[str, Any]:
    """Select threshold on the other folds, then evaluate on the held-out fold."""
    y = (df["label"] == "defect").astype(int).to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    folds = sorted(df["fold"].unique())
    predictions = np.zeros(len(df), dtype=int)
    thresholds: list[float] = []
    for fold in folds:
        val_mask = (df["fold"].to_numpy() == fold)
        train_mask = ~val_mask
        if mode == "f1":
            t = choose_best_f1(y[train_mask], s[train_mask])
        elif mode == "recall":
            t = choose_recall_threshold(y[train_mask], s[train_mask], float(param or 0.95))
        elif mode == "fpr":
            t = choose_fpr_threshold(y[train_mask], s[train_mask], float(param or 0.10))
        else:
            raise ValueError(mode)
        thresholds.append(t)
        predictions[val_mask] = (s[val_mask] >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "nested_accuracy": float((tp + tn) / max(1, len(y))),
        "nested_precision": float(precision),
        "nested_recall": float(recall),
        "nested_f1": float(f1),
        "nested_fpr": float(fpr),
        "nested_fnr": float(fnr),
        "nested_tp": int(tp),
        "nested_fp": int(fp),
        "nested_tn": int(tn),
        "nested_fn": int(fn),
        "nested_thresholds": [float(x) for x in thresholds],
    }


def evaluate_variant(df: pd.DataFrame, score_col: str) -> list[dict[str, Any]]:
    y = (df["label"] == "defect").astype(int).to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    if len(np.unique(s)) < 2:
        return []
    tn, fp, fn, tp = confusion_matrix(y, (s >= 0.5).astype(int), labels=[0, 1]).ravel()
    out: list[dict[str, Any]] = []
    base = {
        "variant": df["variant"].iloc[0],
        "task": df["task"].iloc[0],
        "score_col": score_col,
        "n_images": len(df),
        "n_defect": int((df["label"] == "defect").sum()),
        "n_good": int((df["label"] == "good").sum()),
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
    }
    for mode, target in [("f1", None), ("recall", 0.95), ("fpr", 0.10)]:
        if mode == "f1":
            threshold = choose_best_f1(y, s)
            m = binary_metrics(y, s, threshold)
            nested = nested_threshold_metrics(df, score_col, "f1")
        elif mode == "recall":
            threshold = choose_recall_threshold(y, s, target)
            m = binary_metrics(y, s, threshold)
            nested = nested_threshold_metrics(df, score_col, "recall", target)
        else:
            threshold = choose_fpr_threshold(y, s, target)
            m = binary_metrics(y, s, threshold)
            nested = nested_threshold_metrics(df, score_col, "fpr", target)
        row = dict(base)
        row.update({"selection": mode, "target": target})
        row.update({f"oof_{k}": v for k, v in m.items()})
        row.update(nested)
        # Orientation-specific recall at the OOF-selected threshold.
        for orient in ("portrait", "landscape"):
            mask = (df["label"] == "defect") & (df["orientation"] == orient)
            if mask.any():
                row[f"recall_defect_{orient}"] = float((s[mask.to_numpy()] >= threshold).mean())
        out.append(row)
    # Reference thresholds
    for t in (0.25, 0.50):
        m = binary_metrics(y, s, t)
        row = dict(base)
        row.update({"selection": "fixed", "target": t})
        row.update({f"oof_{k}": v for k, v in m.items()})
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("oof_csvs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("product_defect/reports/metrics.csv"))
    parser.add_argument("--json-out", type=Path, default=Path("product_defect/reports/metrics.json"))
    args = parser.parse_args()

    all_rows: list[dict[str, Any]] = []
    for path in args.oof_csvs:
        df = pd.read_csv(path)
        if df.empty:
            continue
        for score_col in ("score", "score_tta"):
            if score_col in df.columns and df[score_col].notna().any():
                all_rows.extend(evaluate_variant(df, score_col))

    metrics = pd.DataFrame(all_rows)
    metrics.to_csv(args.out, index=False)
    args.json_out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
