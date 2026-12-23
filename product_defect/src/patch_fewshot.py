#!/usr/bin/env python3
"""Patch-level few-shot benchmark with frozen DINOv2/CNN features.

Training patches are centered on defect boxes at 1.5x/2x/3x context and
augmented with 0/90/180/270-degree rotations.  Background patches come from
normal images and from defect-image regions that do not overlap annotations.
At inference, sliding windows over the full image are scored and aggregated.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROTATIONS = [0, 90, 180, 270]


def read_boxes(label_path: Path, width: int, height: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        _, cx, cy, w, h = map(float, line.split())
        bw, bh = w * width, h * height
        x1, y1 = (cx - w / 2) * width, (cy - h / 2) * height
        boxes.append((x1, y1, x1 + bw, y1 + bh))
    return boxes


def overlap(a: tuple[int, int, int, int], b: tuple[float, float, float, float]) -> bool:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return ix2 > ix1 and iy2 > iy1


def patch_tensor(im: Image.Image, crop: tuple[int, int, int, int], rot: int, size: int, mean, std) -> torch.Tensor:
    p = im.crop(crop)
    if rot:
        p = p.rotate(rot, expand=True)
    p = p.resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(p.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


def build_descriptors(
    manifest: pd.DataFrame,
    data_root: Path,
    scales: list[float],
    window_sizes: list[int],
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict]]:
    # Scale prior from all annotated boxes. This is only a crop-size prior.
    all_positive_sides: list[int] = []
    boxes_by_id: dict[str, list[tuple[float, float, float, float]]] = {}
    for _, row in manifest.iterrows():
        boxes = read_boxes(data_root / row["label_path"], int(row["width"]), int(row["height"])) if row["label"] == "defect" else []
        boxes_by_id[row["image_id"]] = boxes
        for x1, y1, x2, y2 in boxes:
            for sc in scales:
                side = int(round(max(x2 - x1, y2 - y1) * sc))
                all_positive_sides.append(max(48, side))

    train_desc: list[dict] = []
    window_desc: list[dict] = []
    for _, row in manifest.iterrows():
        iid = row["image_id"]
        W, H = int(row["width"]), int(row["height"])
        boxes = boxes_by_id[iid]
        label = 1 if row["label"] == "defect" else 0

        if label == 1:
            for x1, y1, x2, y2 in boxes:
                bw, bh = x2 - x1, y2 - y1
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                for sc in scales:
                    side = int(round(max(bw, bh) * sc))
                    side = max(48, min(side, W, H))
                    x0 = int(round(cx - side / 2))
                    y0 = int(round(cy - side / 2))
                    x0 = max(0, min(x0, W - side))
                    y0 = max(0, min(y0, H - side))
                    crop = (x0, y0, x0 + side, y0 + side)
                    for rot in ROTATIONS:
                        train_desc.append(
                            {"source_image": iid, "label": 1, "kind": "positive", "rotation": rot, "side": side, "crop": crop}
                        )
            # Background patches from defect images that do not overlap any GT box.
            for _ in range(3):
                made = False
                for _try in range(100):
                    side = int(rng.choice(all_positive_sides))
                    side = max(48, min(side, W, H))
                    x0 = int(rng.integers(0, W - side + 1))
                    y0 = int(rng.integers(0, H - side + 1))
                    crop = (x0, y0, x0 + side, y0 + side)
                    if not any(overlap(crop, b) for b in boxes):
                        for rot in ROTATIONS:
                            train_desc.append(
                                {"source_image": iid, "label": 0, "kind": "defect_background", "rotation": rot, "side": side, "crop": crop}
                            )
                        made = True
                        break
                if not made:
                    break
        else:
            for _ in range(4):
                side = int(rng.choice(all_positive_sides))
                side = max(48, min(side, W, H))
                x0 = int(rng.integers(0, W - side + 1))
                y0 = int(rng.integers(0, H - side + 1))
                crop = (x0, y0, x0 + side, y0 + side)
                for rot in ROTATIONS:
                    train_desc.append(
                        {"source_image": iid, "label": 0, "kind": "good_background", "rotation": rot, "side": side, "crop": crop}
                    )

        # Sliding-window descriptors for full-image inference.
        for ws in window_sizes:
            if ws > min(W, H):
                continue
            stride = max(32, ws // 2)
            xs = list(range(0, W - ws + 1, stride))
            ys = list(range(0, H - ws + 1, stride))
            if W - ws not in xs:
                xs.append(W - ws)
            if H - ws not in ys:
                ys.append(H - ws)
            xs = sorted(set(xs))
            ys = sorted(set(ys))
            for x0 in xs:
                for y0 in ys:
                    window_desc.append(
                        {
                            "source_image": iid,
                            "label": label,
                            "window_size": ws,
                            "x0": x0,
                            "y0": y0,
                            "crop": (x0, y0, x0 + ws, y0 + ws),
                        }
                    )
    return train_desc, window_desc


@torch.no_grad()
def extract_patch_features(
    backbone: str,
    imgsz: int,
    manifest: pd.DataFrame,
    data_root: Path,
    scales: list[float],
    window_sizes: list[int],
    device: str,
    batch_size: int,
    cache_dir: Path,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    train_meta_path = cache_dir / "train_meta.csv"
    train_feat_path = cache_dir / "train_feats.npy"
    win_meta_path = cache_dir / "window_meta.csv"
    win_feat_path = cache_dir / "window_feats.npy"
    if all(p.exists() for p in (train_meta_path, train_feat_path, win_meta_path, win_feat_path)):
        return (
            pd.read_csv(train_meta_path),
            np.load(train_feat_path),
            pd.read_csv(win_meta_path),
            np.load(win_feat_path),
        )

    model_kwargs = dict(pretrained=True, num_classes=0)
    if "dinov2" in backbone:
        model_kwargs["dynamic_img_size"] = True
    model = timm.create_model(backbone, **model_kwargs)
    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    mean, std = tuple(cfg["mean"]), tuple(cfg["std"])

    rng = np.random.default_rng(20261223)
    train_desc, window_desc = build_descriptors(manifest, data_root, scales, window_sizes, rng)
    print(f"Patch descriptors: train={len(train_desc)}, windows={len(window_desc)}", flush=True)

    # Group descriptors by source image so each image is loaded once.
    by_image_train: dict[str, list[dict]] = {}
    for d in train_desc:
        by_image_train.setdefault(d["source_image"], []).append(d)
    by_image_win: dict[str, list[dict]] = {}
    for d in window_desc:
        by_image_win.setdefault(d["source_image"], []).append(d)

    train_meta_rows: list[dict] = []
    train_feats: list[np.ndarray] = []
    win_meta_rows: list[dict] = []
    win_feats: list[np.ndarray] = []

    def run_batch(desc_list: list[dict], im: Image.Image, meta_out: list[dict], feat_out: list[np.ndarray], kind: str) -> None:
        for start in range(0, len(desc_list), batch_size):
            batch = desc_list[start : start + batch_size]
            tensors = torch.stack(
                [patch_tensor(im, d["crop"], d.get("rotation", 0), imgsz, mean, std) for d in batch]
            ).to(device)
            if device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    f = model(tensors)
            else:
                f = model(tensors)
            feat_out.append(f.float().detach().cpu().numpy())
            for d in batch:
                row = {k: v for k, v in d.items() if k != "crop"}
                meta_out.append(row)

    for i, (_, row) in enumerate(manifest.iterrows()):
        iid = row["image_id"]
        with Image.open(data_root / row["image_path"]) as im:
            im = im.convert("RGB")
            if iid in by_image_train:
                run_batch(by_image_train[iid], im, train_meta_rows, train_feats, "train")
            if iid in by_image_win:
                run_batch(by_image_win[iid], im, win_meta_rows, win_feats, "window")
        if (i + 1) % 8 == 0:
            print(f"  processed {i+1}/{len(manifest)} images", flush=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_meta = pd.DataFrame(train_meta_rows)
    win_meta = pd.DataFrame(win_meta_rows)
    train_feat_arr = np.concatenate(train_feats, axis=0)
    win_feat_arr = np.concatenate(win_feats, axis=0)
    train_meta.to_csv(train_meta_path, index=False)
    np.save(train_feat_path, train_feat_arr)
    win_meta.to_csv(win_meta_path, index=False)
    np.save(win_feat_path, win_feat_arr)
    return train_meta, train_feat_arr, win_meta, win_feat_arr


def best_f1(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    ths = np.unique(np.r_[s, np.nextafter(s.max(), np.inf)])
    best = (0.0, 0.0)
    for t in ths:
        p = s >= t
        tp = int(((p) & (y == 1)).sum())
        fp = int(((p) & (y == 0)).sum())
        fn = int(((~p) & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (float(f1), float(t))
    return best


def metric_row(df: pd.DataFrame, variant: str, seed: int) -> dict[str, Any]:
    y = (df["label"] == "defect").astype(int).to_numpy()
    s = df["score"].to_numpy(dtype=float)
    f1, th = best_f1(y, s)
    p = s >= th
    tp = int(((p) & (y == 1)).sum())
    fp = int(((p) & (y == 0)).sum())
    fn = int(((~p) & (y == 1)).sum())
    tn = int(((~p) & (y == 0)).sum())
    return {
        "variant": variant,
        "seed": seed,
        "roc_auc": float(roc_auc_score(y, s)),
        "pr_auc": float(average_precision_score(y, s)),
        "best_f1": f1,
        "threshold": th,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "fpr": fp / max(1, fp + tn),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[80, 128, 192, 288])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--out-dir", type=Path, default=Path("product_defect/reports/patch_fewshot"))
    args = parser.parse_args()

    root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "manifest.csv")
    splits = pd.read_csv(root / "splits.csv")
    meta = manifest.set_index("image_id").to_dict("index")
    safe_name = args.backbone.replace(".", "_")
    cache_dir = root / "patch_features" / f"{safe_name}_{args.imgsz}"

    train_meta, train_feats, win_meta, win_feats = extract_patch_features(
        args.backbone,
        args.imgsz,
        manifest,
        root,
        args.scales,
        args.window_sizes,
        args.device,
        args.batch_size,
        cache_dir,
    )
    print(f"Loaded patch features: train={train_feats.shape}, windows={win_feats.shape}", flush=True)
    # Cache features are already in source order; group window indices by image.
    win_meta = win_meta.reset_index(drop=True)
    win_indices = {iid: np.where(win_meta["source_image"].to_numpy() == iid)[0] for iid in manifest["image_id"]}

    for seed in args.seeds:
        seed_splits = splits[splits["seed"] == seed]
        for fold in range(args.folds):
            train_ids = set(seed_splits[seed_splits["fold"] != fold]["image_id"])
            val_ids = seed_splits[seed_splits["fold"] == fold]["image_id"].tolist()
            tr_mask = train_meta["source_image"].isin(train_ids).to_numpy()
            x_train = train_feats[tr_mask]
            y_train = train_meta.loc[tr_mask, "label"].to_numpy(dtype=int)
            scaler = StandardScaler()
            x_train = scaler.fit_transform(x_train)
            clf = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000, solver="lbfgs")
            clf.fit(x_train, y_train)

            # Score all sliding windows for the validation images.
            va_idx = np.concatenate([win_indices[iid] for iid in val_ids])
            x_val = scaler.transform(win_feats[va_idx])
            p_val = clf.predict_proba(x_val)[:, 1]
            val_meta = win_meta.iloc[va_idx].reset_index(drop=True)
            val_meta["score_window"] = p_val
            for agg_name, agg_fn in {
                "max": lambda s: float(np.max(s)),
                "top5": lambda s: float(np.mean(np.sort(s)[-5:])),
                "top10": lambda s: float(np.mean(np.sort(s)[-10:])),
            }.items():
                rows = []
                for iid in val_ids:
                    sub = val_meta[val_meta["source_image"] == iid]
                    m = meta[iid]
                    rows.append(
                        {
                            "variant": f"patch_{safe_name}_{agg_name}",
                            "task": "classify",
                            "split_seed": seed,
                            "fold": fold,
                            "image_id": iid,
                            "label": m["label"],
                            "orientation": m["orientation"],
                            "source_group": m["source_group"],
                            "similarity_cluster": m["similarity_cluster"],
                            "score": agg_fn(sub["score_window"].to_numpy()),
                            "best_window_size": int(sub.loc[sub["score_window"].idxmax(), "window_size"]),
                        }
                    )
                variant = f"patch_{safe_name}_{agg_name}"
                out_path = out_dir / f"oof_{variant}_seed{seed}.csv"
                df_rows = pd.DataFrame(rows)
                if fold == 0:
                    df_rows.to_csv(out_path, index=False)
                else:
                    prev = pd.read_csv(out_path)
                    pd.concat([prev, df_rows], ignore_index=True).to_csv(out_path, index=False)

    # Recompute clean seed-level metrics from final OOF files.
    clean_rows = []
    for seed in args.seeds:
        for agg_name in ("max", "top5", "top10"):
            variant = f"patch_{safe_name}_{agg_name}"
            p = out_dir / f"oof_{variant}_seed{seed}.csv"
            if p.exists():
                clean_rows.append(metric_row(pd.read_csv(p), variant, seed))
    metrics = pd.DataFrame(clean_rows)
    metrics.to_csv(out_dir / f"metrics_patch_fewshot_per_seed_{safe_name}.csv", index=False)
    summary = (
        metrics.groupby("variant")
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            best_f1_mean=("best_f1", "mean"),
            best_f1_std=("best_f1", "std"),
            recall_mean=("recall", "mean"),
            fpr_mean=("fpr", "mean"),
        )
        .reset_index()
        .sort_values("roc_auc_mean", ascending=False)
    )
    summary.to_csv(out_dir / f"metrics_patch_fewshot_summary_{safe_name}.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
