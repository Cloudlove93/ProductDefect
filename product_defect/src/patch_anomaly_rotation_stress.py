#!/usr/bin/env python3
"""Rotation stress test for the exported ConvNeXt patch-anomaly memory banks."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_combined import extract_window_features, sliding_windows  # noqa: E402


def best_f1(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    ths = np.unique(np.r_[s, np.nextafter(s.max(), np.inf)])
    best = (0.0, 0.0)
    for t in ths:
        p = s >= t
        tp = int(((p) & (y == 1)).sum()); fp = int(((p) & (y == 0)).sum()); fn = int(((~p) & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]: best = (float(f1), float(t))
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--rotation", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    root = args.data_root.resolve()
    manifest = pd.read_csv(root / "manifest.csv").set_index("image_id")
    splits = pd.read_csv(root / "splits.csv")
    splits = splits[splits["seed"] == args.seed]
    rot_dir = root / "normalized" / "rot"
    model = timm.create_model(cfg["backbone"], pretrained=False, num_classes=0)
    model.load_state_dict(torch.load(cfg["state_dict"], map_location="cpu"))
    model.eval().to(args.device)
    memories = [F.normalize(torch.from_numpy(np.load(p)).float().to(args.device), dim=-1) for p in cfg["memory_banks"]]

    rows = []
    for fold in range(5):
        for iid in splits[splits["fold"] == fold]["image_id"].tolist():
            with Image.open(rot_dir / f"{iid}_r{args.rotation}.jpg") as im_raw:
                im = im_raw.convert("RGB"); W, H = im.size
                windows = sliding_windows(W, H, [int(x) for x in cfg["window_sizes"]])
                feats = extract_window_features(model, im, windows, int(cfg["imgsz"]), cfg["mean"], cfg["std"], args.device)
            q = F.normalize(torch.from_numpy(feats).float().to(args.device), dim=-1)
            max_sim = (q @ memories[fold].T).max(dim=1).values
            dist = 1.0 - max_sim
            score = float(torch.topk(dist, k=min(5, len(dist))).values.mean())
            m = manifest.loc[iid]
            rows.append({"rotation": args.rotation, "fold": fold, "image_id": iid, "label": m["label"], "orientation": m["orientation"], "score": score})
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(args.out, index=False)
    y = (df.label == "defect").astype(int).to_numpy(); s = df.score.to_numpy(float)
    f1, th = best_f1(y, s); p = s >= th
    tp = int(((p) & (y == 1)).sum()); fp = int(((p) & (y == 0)).sum()); fn = int(((~p) & (y == 1)).sum()); tn = int(((~p) & (y == 0)).sum())
    summary = pd.DataFrame([{"variant":"patch_convnext_anomaly","rotation":args.rotation,"roc_auc":roc_auc_score(y,s),"pr_auc":average_precision_score(y,s),"best_f1":f1,"threshold":th,"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),"fpr":fp/max(1,fp+tn)}])
    summary.to_csv(args.summary_out, index=False); print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
