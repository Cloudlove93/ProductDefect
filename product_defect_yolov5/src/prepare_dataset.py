#!/usr/bin/env python3
"""Validate, normalize, and group-split the ProductDefect dataset for YOLO.

The source repository contains:
  dataset/images/*.jpg  -> defect images
  dataset/labels/*.txt  -> YOLO labels for the defect images
  dataset/good/*.jpg    -> normal images (negative/background examples)

A perceptual-similarity audit is also performed.  Near-duplicate images are
grouped together so that the same scene cannot appear in both train and
validation folds.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

CLASS_NAMES = ["defect"]


def safe_stem(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text or "image"


def read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        return im.size


def parse_yolo_label(path: Path) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    text = path.read_text(encoding="utf-8-sig")
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}: expected 5 columns, got: {line!r}")
        cls = int(float(parts[0]))
        if cls != 0:
            raise ValueError(f"{path}: expected class 0, got {cls}")
        cx, cy, w, h = map(float, parts[1:])
        if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
            raise ValueError(f"{path}: coordinates outside [0,1]: {line!r}")
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"{path}: non-positive box size: {line!r}")
        if cx - w / 2 < -1e-9 or cx + w / 2 > 1 + 1e-9 or cy - h / 2 < -1e-9 or cy + h / 2 > 1 + 1e-9:
            raise ValueError(f"{path}: box extends outside image: {line!r}")
        rows.append((cls, cx, cy, w, h))
    return rows


def write_yolo_label(path: Path, rows: Iterable[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cls, cx, cy, w, h in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def relative_symlink(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(os.path.relpath(target, link.parent))


def compute_similarity_groups(records: list[dict], root: Path, threshold: float) -> tuple[list[dict], list[dict]]:
    """Return updated records with similarity_cluster and top similarity pairs."""
    ids = [r["image_id"] for r in records]
    by_id = {r["image_id"]: r for r in records}

    def feature(image_id: str) -> np.ndarray:
        path = root / by_id[image_id]["image_path"]
        with Image.open(path) as im:
            arr = np.asarray(
                im.convert("L").resize((64, 64), Image.Resampling.LANCZOS),
                dtype=np.float32,
            ).ravel()
        arr -= arr.mean()
        arr /= arr.std() + 1e-6
        return arr

    vecs = {i: feature(i) for i in ids}
    pairs: list[dict] = []
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            ia, ib = ids[a], ids[b]
            sim = float(np.dot(vecs[ia], vecs[ib]) / len(vecs[ia]))
            pairs.append(
                {
                    "image_a": ia,
                    "image_b": ib,
                    "label_a": by_id[ia]["label"],
                    "label_b": by_id[ib]["label"],
                    "cosine_64x64_gray": round(sim, 6),
                }
            )
            if sim >= threshold:
                union(ia, ib)

    clusters: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        clusters[find(i)].append(i)

    # Stable, human-readable cluster names.
    cluster_names: dict[str, str] = {}
    for idx, root_id in enumerate(sorted(clusters, key=lambda k: (min(clusters[k]), k)), start=1):
        name = f"cluster_{idx:02d}"
        for image_id in clusters[root_id]:
            cluster_names[image_id] = name

    for r in records:
        r["similarity_cluster"] = cluster_names[r["image_id"]]

    pairs.sort(key=lambda x: x["cosine_64x64_gray"], reverse=True)
    return records, pairs


def create_detection_yaml(fold_dir: Path) -> None:
    fold_dir = fold_dir.resolve()
    yaml_text = f"""path: {fold_dir}
train: images/train
val: images/val
names:
  0: defect
"""
    (fold_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("dataset"))
    parser.add_argument("--out-root", type=Path, default=Path("product_defect_yolov5/data/derived"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--similarity-threshold", type=float, default=0.80)
    args = parser.parse_args()

    raw = args.raw_root.resolve()
    out = args.out_root.resolve()
    if not raw.exists():
        raise FileNotFoundError(raw)

    # Remove previously generated fold views so reruns cannot leave stale links.
    for rel in ("detection", "classification"):
        stale = out / rel
        if stale.exists():
            shutil.rmtree(stale)

    norm_images = out / "normalized" / "images"
    norm_labels = out / "normalized" / "labels"
    if norm_images.exists():
        shutil.rmtree(norm_images)
    if norm_labels.exists():
        shutil.rmtree(norm_labels)
    norm_images.mkdir(parents=True, exist_ok=True)
    norm_labels.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    used_ids: set[str] = set()
    defect_images = sorted((raw / "images").glob("*.jpg"))
    good_images = sorted((raw / "good").glob("*.jpg"))
    if not defect_images:
        raise RuntimeError("No defect images found")
    if not good_images:
        raise RuntimeError("No good images found")

    def add_image(
        source: Path,
        label: str,
        source_group: str,
        label_rows: list[tuple[int, float, float, float, float]],
    ) -> None:
        prefix = "defect" if label == "defect" else "good"
        stem = f"{prefix}_{safe_stem(source.stem)}"
        if stem in used_ids:
            raise RuntimeError(f"Normalized filename collision: {stem} ({source})")
        used_ids.add(stem)

        width, height = read_image_size(source)
        orientation = "portrait" if height > width else ("landscape" if width > height else "square")
        img_dst = norm_images / f"{stem}.jpg"
        lbl_dst = norm_labels / f"{stem}.txt"
        shutil.copy2(source, img_dst)
        write_yolo_label(lbl_dst, label_rows)
        area = sum(w * h for _, _, _, w, h in label_rows)
        records.append(
            {
                "image_id": stem,
                "source_path": str(source.relative_to(raw)),
                "source_group": source_group,
                "label": label,
                "orientation": orientation,
                "width": width,
                "height": height,
                "n_boxes": len(label_rows),
                "box_area_frac": round(area, 8),
                "image_path": str(img_dst.relative_to(out)),
                "label_path": str(lbl_dst.relative_to(out)),
            }
        )

    for img in defect_images:
        lbl = raw / "labels" / f"{img.stem}.txt"
        if not lbl.exists():
            raise FileNotFoundError(f"Missing label for {img}")
        rows = parse_yolo_label(lbl)
        if not rows:
            raise ValueError(f"Defect image has empty label: {img}")
        add_image(img, "defect", f"defect_{img.stem.split('.')[0]}", rows)

    for img in good_images:
        add_image(img, "good", "good", [])

    records, pairs = compute_similarity_groups(records, out, args.similarity_threshold)

    manifest_path = out / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    pairs_path = out / "similarity_pairs_top.csv"
    with pairs_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        writer.writeheader()
        writer.writerows(pairs[:100])

    # Group-aware stratified K-fold: near-duplicate scenes stay in one fold.
    by_id = {r["image_id"]: r for r in records}
    ids = [r["image_id"] for r in records]
    strata = [r["label"] if r["label"] == "good" else f"defect_{r['orientation']}" for r in records]
    groups = [r["similarity_cluster"] for r in records]

    split_rows: list[dict] = []
    for seed in args.seeds:
        sgkf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=seed)
        fold_assignments: dict[str, int] = {}
        for fold, (_, val_idx) in enumerate(sgkf.split(ids, strata, groups)):
            for idx in val_idx:
                fold_assignments[ids[idx]] = fold
        assert len(fold_assignments) == len(ids), "Some images were not assigned to a fold"
        for image_id in ids:
            r = by_id[image_id]
            split_rows.append(
                {
                    "seed": seed,
                    "fold": fold_assignments[image_id],
                    "image_id": image_id,
                    "label": r["label"],
                    "orientation": r["orientation"],
                    "source_group": r["source_group"],
                    "similarity_cluster": r["similarity_cluster"],
                    "split": "val",
                    "fold_role": "val",
                }
            )

    splits_path = out / "splits.csv"
    with splits_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
        writer.writeheader()
        writer.writerows(split_rows)

    # Build per-seed, per-fold detection and classification views with symlinks.
    for seed in args.seeds:
        seed_rows = [r for r in split_rows if r["seed"] == seed]
        for fold in range(args.folds):
            val_ids = {r["image_id"] for r in seed_rows if r["fold"] == fold}
            det_fold = out / "detection" / f"seed{seed}" / f"fold{fold}"
            cls_fold = out / "classification" / f"seed{seed}" / f"fold{fold}"
            for r in seed_rows:
                rec = by_id[r["image_id"]]
                split = "val" if r["image_id"] in val_ids else "train"
                img_src = out / rec["image_path"]
                lbl_src = out / rec["label_path"]
                relative_symlink(img_src, det_fold / "images" / split / img_src.name)
                relative_symlink(lbl_src, det_fold / "labels" / split / lbl_src.name)
                relative_symlink(img_src, cls_fold / split / rec["label"] / img_src.name)
            create_detection_yaml(det_fold)

    cluster_counts = Counter(r["similarity_cluster"] for r in records)
    audit = {
        "raw_root": str(raw),
        "out_root": str(out),
        "class_names": CLASS_NAMES,
        "labels": dict(Counter(r["label"] for r in records)),
        "orientations": dict(Counter(f"{r['label']}_{r['orientation']}" for r in records)),
        "n_images": len(records),
        "n_boxes": sum(r["n_boxes"] for r in records),
        "n_good": sum(1 for r in records if r["label"] == "good"),
        "n_defect": sum(1 for r in records if r["label"] == "defect"),
        "n_similarity_clusters": len(cluster_counts),
        "multi_image_similarity_clusters": {
            k: sorted(v for v, c in by_id.items() if c["similarity_cluster"] == k)
            for k, n in cluster_counts.items()
            if n > 1
        },
        "similarity_threshold": args.similarity_threshold,
        "n_folds": args.folds,
        "seeds": args.seeds,
        "width_range": [min(r["width"] for r in records), max(r["width"] for r in records)],
        "height_range": [min(r["height"] for r in records), max(r["height"] for r in records)],
        "manifest": str(manifest_path),
        "splits": str(splits_path),
        "top_similarity_pairs": pairs[:10],
    }
    (out / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
