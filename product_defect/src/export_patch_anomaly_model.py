#!/usr/bin/env python3
"""Export the 5-fold ConvNeXt patch anomaly memory banks and backbone."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="convnext_tiny.fb_in1k")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    args = parser.parse_args()

    root = args.data_root.resolve()
    model_dir = args.model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "manifest.csv")
    meta = manifest.set_index("image_id").to_dict("index")
    splits = pd.read_csv(root / "splits.csv")
    ss = splits[splits["seed"] == args.seed]
    safe = args.backbone.replace(".", "_")
    cache = root / "patch_features" / f"{safe}_{args.imgsz}"
    win_meta = pd.read_csv(cache / "window_meta.csv").reset_index(drop=True)
    win_feats = torch.from_numpy(np.load(cache / "window_feats.npy")).float()
    win_feats = F.normalize(win_feats, dim=-1)

    memory_files = []
    for fold in range(5):
        train_ids = set(ss[ss["fold"] != fold]["image_id"])
        train_good_ids = {i for i in train_ids if meta[i]["label"] == "good"}
        mask = win_meta["source_image"].isin(train_good_ids).to_numpy()
        memory = win_feats[torch.from_numpy(mask)].numpy()
        out = model_dir / f"fold{fold}_memory.npy"
        np.save(out, memory)
        memory_files.append(str(out))
        print(f"saved {out} shape={memory.shape}")

    model = timm.create_model(args.backbone, pretrained=True, num_classes=0)
    cfg = timm.data.resolve_model_data_config(model)
    state_path = model_dir / "convnext_tiny_state_dict.pt"
    torch.save(model.state_dict(), state_path)
    print(f"saved {state_path} size={state_path.stat().st_size/1024/1024:.1f} MB")

    config = {
        "backbone": args.backbone,
        "imgsz": args.imgsz,
        "mean": list(cfg["mean"]),
        "std": list(cfg["std"]),
        "window_sizes": [80, 128, 192, 288],
        "aggregation": "top5",
        "memory_banks": memory_files,
        "state_dict": str(state_path),
        "seed": args.seed,
        "note": "PatchCore-lite memory bank built only from normal training-image sliding-window features."
    }
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"wrote {args.config_out}")


if __name__ == "__main__":
    main()
