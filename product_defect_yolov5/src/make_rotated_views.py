#!/usr/bin/env python3
"""Create 0/90/180/270-degree rotated classification views for group CV.

All normal images in the source repository are portrait, while defect images
include both portrait and landscape captures.  Training on all four rotations
prevents the classifier from using image orientation as a shortcut.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image


def relative_symlink(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(os.path.relpath(target, link.parent))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("product_defect_yolov5/data/derived"))
    parser.add_argument("--out-subdir", default="classification_rot4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--rotations", type=int, nargs="+", default=[0, 90, 180, 270])
    args = parser.parse_args()

    root = args.data_root.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    splits = pd.read_csv(root / "splits.csv")
    meta = manifest.set_index("image_id").to_dict("index")

    rot_root = root / "normalized" / "rot"
    if rot_root.exists():
        shutil.rmtree(rot_root)
    rot_root.mkdir(parents=True, exist_ok=True)

    rotated_paths: dict[str, dict[int, Path]] = {}
    for _, row in manifest.iterrows():
        image_id = row["image_id"]
        src = root / row["image_path"]
        rotated_paths[image_id] = {}
        with Image.open(src) as im:
            im = im.convert("RGB")
            for deg in args.rotations:
                dst = rot_root / f"{image_id}_r{deg}.jpg"
                im.rotate(deg, expand=True).save(dst, quality=95)
                rotated_paths[image_id][deg] = dst

    out_root = root / args.out_subdir
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        seed_rows = splits[splits["seed"] == seed]
        for fold in sorted(seed_rows["fold"].unique()):
            val_ids = set(seed_rows[seed_rows["fold"] == fold]["image_id"])
            for image_id in meta:
                split = "val" if image_id in val_ids else "train"
                label = meta[image_id]["label"]
                for deg in args.rotations:
                    src = rotated_paths[image_id][deg]
                    link = out_root / f"seed{seed}" / f"fold{fold}" / split / label / src.name
                    relative_symlink(src, link)

    print(
        f"Wrote {len(rotated_paths) * len(args.rotations)} rotated images and "
        f"{len(args.seeds)} seed view(s) under {out_root}"
    )


if __name__ == "__main__":
    main()
