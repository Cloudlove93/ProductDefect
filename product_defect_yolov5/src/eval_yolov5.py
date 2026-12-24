#!/usr/bin/env python3
"""Evaluate a YOLOv5 classification fold on the group-aware validation split."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROT_RE = re.compile(r"_r(0|90|180|270)$")


def parse_stem(stem: str) -> tuple[str, int]:
    m = ROT_RE.search(stem)
    if not m:
        return stem, 0
    return stem[: m.start()], int(m.group(1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolov5-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="0")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(args.yolov5_root.resolve()))
    from models.experimental import attempt_load  # noqa: E402
    from utils.augmentations import classify_transforms  # noqa: E402
    from utils.torch_utils import select_device  # noqa: E402

    device = select_device(args.device)
    model = attempt_load(str(args.weights), device=device, fuse=False).eval()
    names = getattr(model, "names", None) or {0: "defect", 1: "good"}
    defect_idx = next((int(k) for k, v in names.items() if str(v).lower() == "defect"), 0)
    transform = classify_transforms(args.imgsz, augment=False)
    manifest = pd.read_csv(args.manifest).set_index("image_id").to_dict("index")

    rows = []
    for label, cls_dir in [("defect", args.val_dir / "defect"), ("good", args.val_dir / "good")]:
        for img_path in sorted(cls_dir.glob("*.jpg")):
            im = cv2.imread(str(img_path))
            if im is None:
                raise RuntimeError(f"Failed to read {img_path}")
            x = transform(im).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                prob = float(torch.softmax(logits, dim=1)[0, defect_idx].item())
            base_id, rot = parse_stem(img_path.stem)
            m = manifest[base_id]
            rows.append(
                {
                    "variant": args.variant,
                    "task": "classify",
                    "split_seed": args.split_seed,
                    "fold": args.fold,
                    "image_id": base_id,
                    "label": label,
                    "orientation": m["orientation"],
                    "source_group": m["source_group"],
                    "similarity_cluster": m["similarity_cluster"],
                    "rotation": rot,
                    "score": prob,
                    "weight_path": str(args.weights),
                }
            )
    df = pd.DataFrame(rows)
    # one OOF row per base image: average the four rotations, retain per-rotation scores
    out_rows = []
    for image_id, g in df.groupby("image_id", sort=True):
        row = {
            "variant": args.variant,
            "task": "classify",
            "split_seed": args.split_seed,
            "fold": args.fold,
            "image_id": image_id,
            "label": g["label"].iloc[0],
            "orientation": g["orientation"].iloc[0],
            "source_group": g["source_group"].iloc[0],
            "similarity_cluster": g["similarity_cluster"].iloc[0],
            "score": float(g["score"].mean()),
            "n_rotations": int(len(g)),
            "weight_path": str(args.weights),
        }
        for deg in (0, 90, 180, 270):
            vals = g.loc[g["rotation"] == deg, "score"]
            if len(vals):
                row[f"score_r{deg}"] = float(vals.iloc[0])
        out_rows.append(row)
    out_df = pd.DataFrame(out_rows).sort_values("image_id")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"wrote {args.out} rows={len(out_df)}")


if __name__ == "__main__":
    main()
