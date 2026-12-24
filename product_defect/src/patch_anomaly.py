#!/usr/bin/env python3
"""PatchCore-lite anomaly detection using only normal-image patch features."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score


def best_f1(y: np.ndarray, s: np.ndarray) -> float:
    ths = np.unique(np.r_[s, np.nextafter(s.max(), np.inf)])
    best = 0.0
    for t in ths:
        p = s >= t
        tp = int(((p) & (y == 1)).sum())
        fp = int(((p) & (y == 0)).sum())
        fn = int(((~p) & (y == 1)).sum())
        best = max(best, 2 * tp / max(1, 2 * tp + fp + fn))
    return float(best)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--out-dir", type=Path, default=Path("product_defect/reports/patch_anomaly"))
    args = parser.parse_args()

    root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(root / "manifest.csv")
    splits = pd.read_csv(root / "splits.csv")
    meta = manifest.set_index("image_id").to_dict("index")
    safe = args.backbone.replace(".", "_")
    cache = root / "patch_features" / f"{safe}_{args.imgsz}"
    win_meta = pd.read_csv(cache / "window_meta.csv").reset_index(drop=True)
    win_feats = torch.from_numpy(np.load(cache / "window_feats.npy")).float()
    win_feats = F.normalize(win_feats, dim=-1)
    win_indices = {iid: np.where(win_meta["source_image"].to_numpy() == iid)[0] for iid in manifest["image_id"]}

    rows = []
    for seed in args.seeds:
        ss = splits[splits["seed"] == seed]
        for fold in range(args.folds):
            train_ids = set(ss[ss["fold"] != fold]["image_id"])
            val_ids = ss[ss["fold"] == fold]["image_id"].tolist()
            train_good_ids = {i for i in train_ids if meta[i]["label"] == "good"}
            mem_mask = win_meta["source_image"].isin(train_good_ids).to_numpy()
            memory = win_feats[torch.from_numpy(mem_mask)]
            for iid in val_ids:
                q = win_feats[torch.from_numpy(win_indices[iid])]
                sims = q @ memory.T
                max_sim = sims.max(dim=1).values
                dist = 1.0 - max_sim
                top5 = float(torch.topk(dist, k=min(5, len(dist))).values.mean())
                mx = float(dist.max())
                m = meta[iid]
                for name, score in [("top5", top5), ("max", mx)]:
                    variant = f"patch_anomaly_{safe}_{name}"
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
                            "score": score,
                        }
                    )
    df = pd.DataFrame(rows)
    metrics = []
    for seed in args.seeds:
        for name in ("top5", "max"):
            variant = f"patch_anomaly_{safe}_{name}"
            sub = df[(df["split_seed"] == seed) & (df["variant"] == variant)]
            sub.to_csv(out_dir / f"oof_{variant}_seed{seed}.csv", index=False)
            y = (sub["label"] == "defect").astype(int).to_numpy()
            s = sub["score"].to_numpy(float)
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
            metrics.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "roc_auc": float(roc_auc_score(y, s)),
                    "pr_auc": float(average_precision_score(y, s)),
                    "best_f1": f1,
                    "precision": tp / max(1, tp + fp),
                    "recall": tp / max(1, tp + fn),
                    "fpr": fp / max(1, fp + tn),
                }
            )
    met = pd.DataFrame(metrics)
    met.to_csv(out_dir / f"metrics_patch_anomaly_{safe}_per_seed.csv", index=False)
    summary = met.groupby("variant").agg(roc_auc_mean=("roc_auc","mean"),roc_auc_std=("roc_auc","std"),pr_auc_mean=("pr_auc","mean"),best_f1_mean=("best_f1","mean"),best_f1_std=("best_f1","std"),recall_mean=("recall","mean"),fpr_mean=("fpr","mean")).reset_index()
    summary.to_csv(out_dir / f"metrics_patch_anomaly_{safe}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
