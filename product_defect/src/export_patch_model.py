#!/usr/bin/env python3
"""Fit and export the 5-fold patch DINOv2 logistic classifiers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(data_root / "manifest.csv")
    splits = pd.read_csv(data_root / "splits.csv")
    seed_splits = splits[splits["seed"] == args.seed]
    safe_name = args.backbone.replace(".", "_")
    cache = data_root / "patch_features" / f"{safe_name}_{args.imgsz}"
    train_meta = pd.read_csv(cache / "train_meta.csv")
    train_feats = np.load(cache / "train_feats.npy")

    fold_models = []
    for fold in range(5):
        train_ids = set(seed_splits[seed_splits["fold"] != fold]["image_id"])
        mask = train_meta["source_image"].isin(train_ids).to_numpy()
        x = train_feats[mask]
        y = train_meta.loc[mask, "label"].to_numpy(dtype=int)
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        clf = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000, solver="lbfgs")
        clf.fit(x, y)
        out = model_dir / f"fold{fold}.joblib"
        joblib.dump({"scaler": scaler, "clf": clf}, out)
        fold_models.append(str(out))
        print(f"saved {out} train={len(y)} pos={int(y.sum())}")

    # Save the frozen backbone state dict for offline inference.
    kwargs = dict(pretrained=True, num_classes=0)
    if "dinov2" in args.backbone:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(args.backbone, **kwargs)
    cfg = timm.data.resolve_model_data_config(model)
    state_path = model_dir / "dinov2_vits14_state_dict.pt"
    torch.save(model.state_dict(), state_path)
    print(f"saved {state_path} size={state_path.stat().st_size/1024/1024:.1f} MB")

    config = {
        "backbone": args.backbone,
        "imgsz": args.imgsz,
        "dynamic_img_size": True,
        "mean": list(cfg["mean"]),
        "std": list(cfg["std"]),
        "window_sizes": [80, 128, 192, 288],
        "scales": [1.5, 2.0, 3.0],
        "aggregation": "top5",
        "fold_models": fold_models,
        "state_dict": str(state_path),
        "threshold_patch_only": 0.90,
        "seed": args.seed,
        "note": "Patch model trained on defect-centered and background patches from group-aware folds; inference uses sliding windows and top-5 mean."
    }
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"wrote {args.config_out}")


if __name__ == "__main__":
    main()
