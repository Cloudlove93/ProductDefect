#!/usr/bin/env python3
"""Few-shot frozen-feature benchmark for ProductDefect.

Evaluates ImageNet/DINOv2 backbones with rotation-augmented frozen features and
several low-shot classifiers under the same similarity-grouped 5-fold splits.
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
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROTATIONS = [0, 90, 180, 270]


def letterbox_tensor(path: Path, size: int, mean: tuple[float, ...], std: tuple[float, ...]) -> torch.Tensor:
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = size / max(w, h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        im = im.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


def default_imgsz(name: str) -> int:
    if "dinov2" in name:
        return 518
    return 224


@torch.no_grad()
def extract_features(
    backbone: str,
    image_ids: list[str],
    path_map: dict[str, dict[int, Path]],
    imgsz: int,
    device: str,
    batch_size: int,
    cache_path: Path,
) -> torch.Tensor:
    if cache_path.exists():
        data = np.load(cache_path)
        if list(data["image_ids"]) == image_ids:
            return torch.from_numpy(data["features"]).float()

    model_kwargs = dict(pretrained=True, num_classes=0)
    if "dinov2" in backbone:
        model_kwargs["dynamic_img_size"] = True
    model = timm.create_model(backbone, **model_kwargs)
    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    mean = tuple(cfg["mean"])
    std = tuple(cfg["std"])

    inputs: list[tuple[str, int, Path]] = []
    for iid in image_ids:
        for rot in ROTATIONS:
            inputs.append((iid, rot, path_map[iid][rot]))

    feats_by_key: dict[tuple[str, int], np.ndarray] = {}
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start : start + batch_size]
        tensors = torch.stack([letterbox_tensor(p, imgsz, mean, std) for _, _, p in batch]).to(device)
        if device.startswith("cuda"):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                f = model(tensors)
        else:
            f = model(tensors)
        f = f.float().detach().cpu().numpy()
        for (iid, rot, _), vec in zip(batch, f):
            feats_by_key[(iid, rot)] = vec

    features = np.stack(
        [np.stack([feats_by_key[(iid, rot)] for rot in ROTATIONS], axis=0) for iid in image_ids],
        axis=0,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, image_ids=np.asarray(image_ids), features=features)
    return torch.from_numpy(features).float()


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def predict_logreg(
    train_feat: torch.Tensor,
    train_y: np.ndarray,
    val_feat: torch.Tensor,
    use_rotation_aug: bool,
    c_value: float,
) -> np.ndarray:
    if use_rotation_aug:
        x_train = train_feat.reshape(-1, train_feat.shape[-1]).numpy()
        y_train = np.repeat(train_y, len(ROTATIONS))
    else:
        x_train = train_feat.mean(dim=1).numpy()
        y_train = train_y
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    clf = LogisticRegression(alpha=1.0 / c_value, class_weight="balanced", max_iter=5000, solver="lbfgs")
    clf.fit(x_train, y_train)
    n, r, d = val_feat.shape
    x_val = val_feat.reshape(-1, d).numpy()
    x_val = scaler.transform(x_val)
    p = clf.predict_proba(x_val)[:, 1].reshape(n, r)
    return p.mean(axis=1)


def predict_centroid(train_feat: torch.Tensor, train_y: np.ndarray, val_feat: torch.Tensor) -> np.ndarray:
    x = l2_norm(train_feat)
    v = l2_norm(val_feat)
    c0 = F.normalize(x[train_y == 0].mean(dim=(0, 1)), dim=0)
    c1 = F.normalize(x[train_y == 1].mean(dim=(0, 1)), dim=0)
    s1 = (v * c1).sum(dim=-1)
    s0 = (v * c0).sum(dim=-1)
    delta = (s1 - s0).mean(dim=1).numpy()
    return 1.0 / (1.0 + np.exp(-4.0 * delta))


def predict_knn(
    train_feat: torch.Tensor,
    train_y: np.ndarray,
    val_feat: torch.Tensor,
    k: int = 5,
) -> np.ndarray:
    x = l2_norm(train_feat.mean(dim=1))  # one prototype per training image
    v = l2_norm(val_feat.mean(dim=1))
    sims = v @ x.T
    kk = min(k, x.shape[0])
    vals, idx = torch.topk(sims, k=kk, dim=1)
    labels = torch.from_numpy(train_y.astype(np.float32))[idx]
    weights = torch.softmax(vals * 8.0, dim=1)
    return (weights * labels).sum(dim=1).numpy()


def predict_oneclass(
    train_feat: torch.Tensor,
    train_y: np.ndarray,
    val_feat: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    normal = l2_norm(train_feat[train_y == 0].reshape(-1, train_feat.shape[-1]))
    v = l2_norm(val_feat.reshape(-1, val_feat.shape[-1]))
    sims = v @ normal.T
    max_sim = sims.max(dim=1).values.reshape(val_feat.shape[0], len(ROTATIONS))
    dist = 1.0 - max_sim
    return dist.mean(dim=1).numpy(), dist.max(dim=1).values.numpy()

def best_f1(y: np.ndarray, s: np.ndarray) -> float:
    ths = np.unique(np.r_[s, np.nextafter(s.max(), np.inf)])
    best = 0.0
    for t in ths:
        p = s >= t
        tp = int(((p) & (y == 1)).sum())
        fp = int(((p) & (y == 0)).sum())
        fn = int(((~p) & (y == 1)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best:
            best = f1
    return float(best)


def metric_row(df: pd.DataFrame, score_col: str, variant: str, seed: int) -> dict[str, Any]:
    y = (df["label"] == "defect").astype(int).to_numpy()
    s = df[score_col].to_numpy(dtype=float)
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
    f1, th = best
    p = s >= th
    tp = int(((p) & (y == 1)).sum())
    fp = int(((p) & (y == 0)).sum())
    fn = int(((~p) & (y == 1)).sum())
    tn = int(((~p) & (y == 0)).sum())
    return {
        "variant": variant,
        "seed": seed,
        "score_col": score_col,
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
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=[
            "resnet18.a1_in1k",
            "convnext_tiny.fb_in1k",
            "vit_small_patch14_dinov2.lvd142m",
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--out-dir", type=Path, default=Path("product_defect/reports/fewshot"))
    args = parser.parse_args()

    root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "manifest.csv")
    splits = pd.read_csv(root / "splits.csv")
    meta = manifest.set_index("image_id").to_dict("index")
    ids = manifest["image_id"].tolist()
    rot_dir = root / "normalized" / "rot"
    path_map = {iid: {r: rot_dir / f"{iid}_r{r}.jpg" for r in ROTATIONS} for iid in ids}

    all_metric_rows: list[dict[str, Any]] = []
    for backbone in args.backbones:
        imgsz = args.imgsz or default_imgsz(backbone)
        safe_name = backbone.replace(".", "_")
        cache = root / "features" / f"{safe_name}_{imgsz}.npz"
        print(f"Extracting/loading {backbone} at {imgsz} ...", flush=True)
        feats = extract_features(backbone, ids, path_map, imgsz, args.device, args.batch_size, cache)
        id_to_idx = {iid: i for i, iid in enumerate(ids)}

        for seed in args.seeds:
            seed_splits = splits[splits["seed"] == seed]
            for fold in range(args.folds):
                train_ids = seed_splits[seed_splits["fold"] != fold]["image_id"].tolist()
                val_ids = seed_splits[seed_splits["fold"] == fold]["image_id"].tolist()
                tr_idx = [id_to_idx[i] for i in train_ids]
                va_idx = [id_to_idx[i] for i in val_ids]
                train_feat = feats[tr_idx]
                val_feat = feats[va_idx]
                train_y = np.array([1 if meta[i]["label"] == "defect" else 0 for i in train_ids])

                oc_mean, oc_max = predict_oneclass(train_feat, train_y, val_feat)
                preds = {
                    "logreg_rot_c0.1": predict_logreg(train_feat, train_y, val_feat, True, 0.1),
                    "logreg_avg_c0.1": predict_logreg(train_feat, train_y, val_feat, False, 0.1),
                    "centroid_rot": predict_centroid(train_feat, train_y, val_feat),
                    "knn5_avg": predict_knn(train_feat, train_y, val_feat, k=5),
                    "oneclass_mean": oc_mean,
                    "oneclass_max": oc_max,
                }
                for clf_name, score in preds.items():
                    variant = f"fs_{safe_name}_{clf_name}"
                    # per-rotation scores have not been retained; use mean-only OOF table for ranking
                    rows = []
                    for i, iid in enumerate(val_ids):
                        m = meta[iid]
                        rows.append(
                            {
                                "variant": variant,
                                "task": "classify",
                                "split_seed": seed,
                                "fold": fold,
                                "image_id": iid,
                                "label": m["label"],
                                "orientation": m["orientation"],
                                "source_group": m["source_group"],
                                "similarity_cluster": m["similarity_cluster"],
                                "score": float(score[i]),
                            }
                        )
                    out_path = out_dir / f"oof_{variant}_seed{seed}.csv"
                    if fold == 0:
                        df_out = pd.DataFrame(rows)
                    else:
                        df_out = pd.concat([pd.read_csv(out_path), pd.DataFrame(rows)], ignore_index=True)
                    df_out.to_csv(out_path, index=False)

            # Evaluate each variant for this seed
            for clf_name in ["logreg_rot_c0.1", "logreg_avg_c0.1", "centroid_rot", "knn5_avg", "oneclass_mean", "oneclass_max"]:
                variant = f"fs_{safe_name}_{clf_name}"
                out_path = out_dir / f"oof_{variant}_seed{seed}.csv"
                df_out = pd.read_csv(out_path)
                all_metric_rows.append(metric_row(df_out, "score", variant, seed))

    metrics = pd.DataFrame(all_metric_rows)
    metrics.to_csv(out_dir / "metrics_fewshot_per_seed.csv", index=False)
    summary = (
        metrics.groupby(["variant", "score_col"])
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
    summary.to_csv(out_dir / "metrics_fewshot_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
