#!/usr/bin/env python3
"""Inference for the supervised DINOv2-patch + ConvNeXt patch-anomaly ensemble."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import list_images, make_rotated_views  # noqa: E402
from infer_combined import extract_window_features, sliding_windows  # noqa: E402


def load_backbone(name: str, state_dict: str, device: str) -> torch.nn.Module:
    kwargs = dict(pretrained=False, num_classes=0)
    if "dinov2" in name:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(name, **kwargs)
    model.load_state_dict(torch.load(state_dict, map_location="cpu"))
    model.eval().to(device)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("product_defect/configs/selected_fewshot.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save-csv", type=Path, default=Path("product_defect/reports/predictions_fewshot.csv"))
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg_dir = args.config.parent
    dino_cfg_path = cfg_dir / cfg["patch_dino_config"]
    anom_cfg_path = cfg_dir / cfg["patch_anomaly_config"]
    dino_cfg = json.loads(dino_cfg_path.read_text())
    anom_cfg = json.loads(anom_cfg_path.read_text())
    dino_cfg["fold_models"] = [
        str((dino_cfg_path.parent / p).resolve()) if not Path(p).is_absolute() else p
        for p in dino_cfg["fold_models"]
    ]
    if dino_cfg.get("state_dict") and not Path(dino_cfg["state_dict"]).is_absolute():
        dino_cfg["state_dict"] = str((dino_cfg_path.parent / dino_cfg["state_dict"]).resolve())
    anom_cfg["memory_banks"] = [
        str((anom_cfg_path.parent / p).resolve()) if not Path(p).is_absolute() else p
        for p in anom_cfg["memory_banks"]
    ]
    if anom_cfg.get("state_dict") and not Path(anom_cfg["state_dict"]).is_absolute():
        anom_cfg["state_dict"] = str((anom_cfg_path.parent / anom_cfg["state_dict"]).resolve())
    images = list_images(args.source)
    if not images:
        raise RuntimeError(f"No images found: {args.source}")

    dino_model = load_backbone(dino_cfg["backbone"], dino_cfg["state_dict"], args.device)
    conv_model = load_backbone(anom_cfg["backbone"], anom_cfg["state_dict"], args.device)
    dino_folds = [joblib.load(p) for p in dino_cfg["fold_models"]]
    memories = [torch.from_numpy(np.load(p)).float().to(args.device) for p in anom_cfg["memory_banks"]]
    memories = [F.normalize(m, dim=-1) for m in memories]

    w_dino = float(cfg.get("dino_weight", 0.5))
    w_anom = float(cfg.get("anomaly_weight", 0.5))
    threshold = float(cfg["threshold"])
    rows = []

    rotations = [int(x) for x in cfg.get("rotations", [0, 90, 180, 270])]
    with tempfile.TemporaryDirectory(prefix="fewshot_rot_") as td:
        views = make_rotated_views(images, rotations, Path(td))
        for img_idx, path in enumerate(images):
            d_view_scores = []
            a_view_scores = []
            best_info = None
            best_view_score = -1.0
            n_windows = 0
            for deg in rotations:
                view_path = views[deg][img_idx]
                with Image.open(view_path) as im_raw:
                    im = im_raw.convert("RGB")
                    W, H = im.size
                    windows = sliding_windows(W, H, [int(x) for x in dino_cfg["window_sizes"]])
                    n_windows = len(windows)
                    d_feats = extract_window_features(
                        dino_model, im, windows, int(dino_cfg["imgsz"]), dino_cfg["mean"], dino_cfg["std"], args.device
                    )
                    c_feats = extract_window_features(
                        conv_model, im, windows, int(anom_cfg["imgsz"]), anom_cfg["mean"], anom_cfg["std"], args.device
                    )
                d_probs = []
                for fm in dino_folds:
                    p = fm["clf"].predict_proba(fm["scaler"].transform(d_feats))[:, 1]
                    d_probs.append(p)
                d_p = np.mean(np.stack(d_probs, axis=0), axis=0)
                d_view = float(np.sort(d_p)[-5:].mean())
                d_view_scores.append(d_view)
                if d_view > best_view_score:
                    best_view_score = d_view
                    best = windows[int(np.argmax(d_p))]
                    best_info = (deg, int(best[2] - best[0]), int(best[0]), int(best[1]))

                c_feats_t = F.normalize(torch.from_numpy(c_feats).float().to(args.device), dim=-1)
                fold_anoms = []
                for mem in memories:
                    max_sim = (c_feats_t @ mem.T).max(dim=1).values
                    dist = 1.0 - max_sim
                    fold_anoms.append(float(torch.topk(dist, k=min(5, len(dist))).values.mean()))
                a_view_scores.append(float(np.mean(fold_anoms)))

            d_score = float(np.mean(d_view_scores))
            anom_score = float(np.min(a_view_scores))  # rotation-min: a normal image can match in its natural orientation
            combined = w_dino * d_score + w_anom * anom_score
            pred = "defect" if combined >= threshold else "good"
            best_deg, best_size, best_x, best_y = best_info if best_info else (0, 0, 0, 0)
            rows.append(
                {
                    "image": str(path),
                    "image_id": path.stem,
                    "dino_patch_score": f"{d_score:.6f}",
                    "convnext_anomaly_score": f"{anom_score:.6f}",
                    "defect_score": f"{combined:.6f}",
                    "threshold": f"{threshold:.6f}",
                    "prediction": pred,
                    "confidence": f"{(combined if pred == 'defect' else 1.0 - combined):.6f}",
                    "best_rotation": best_deg,
                    "best_patch_size": best_size,
                    "best_patch_x": best_x,
                    "best_patch_y": best_y,
                    "n_windows": n_windows,
                }
            )

    args.save_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.save_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} predictions to {args.save_csv}")
    for r in rows:
        print(
            f"{r['image_id']:24s} {r['prediction']:6s} combined={r['defect_score']} "
            f"patch={r['dino_patch_score']} anomaly={r['convnext_anomaly_score']}"
        )


if __name__ == "__main__":
    main()
