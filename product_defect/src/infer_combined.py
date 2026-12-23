#!/usr/bin/env python3
"""Combined YOLO11n-cls + patch-DINOv2 inference.

The combined score is a weighted average of:
  1. the 10-model YOLO11n-cls ensemble with 0/90/180/270 rotation averaging;
  2. the 5-fold patch-DINOv2 classifier with sliding-window top-5 aggregation.
"""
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
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer import list_images, make_rotated_views, score_classify  # noqa: E402


def sliding_windows(W: int, H: int, window_sizes: list[int]) -> list[tuple[int, int, int, int]]:
    windows = []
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
        for x0 in sorted(set(xs)):
            for y0 in sorted(set(ys)):
                windows.append((x0, y0, x0 + ws, y0 + ws))
    return windows


def patch_tensor_from_crop(im: Image.Image, crop: tuple[int, int, int, int], size: int, mean, std) -> torch.Tensor:
    p = im.crop(crop).resize((size, size), Image.Resampling.BICUBIC)
    arr = np.asarray(p.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def extract_window_features(
    model: torch.nn.Module,
    im: Image.Image,
    windows: list[tuple[int, int, int, int]],
    imgsz: int,
    mean,
    std,
    device: str,
    batch_size: int = 128,
) -> np.ndarray:
    feats = []
    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        tensors = torch.stack([patch_tensor_from_crop(im, c, imgsz, mean, std) for c in batch]).to(device)
        if device.startswith("cuda"):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                f = model(tensors)
        else:
            f = model(tensors)
        feats.append(f.float().detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


def patch_scores(
    image_paths: list[Path],
    patch_cfg: dict,
    device: str,
) -> tuple[np.ndarray, list[dict]]:
    kwargs = dict(pretrained=False, num_classes=0)
    if "dinov2" in patch_cfg["backbone"]:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(patch_cfg["backbone"], **kwargs)
    state = torch.load(patch_cfg["state_dict"], map_location="cpu")
    model.load_state_dict(state)
    model.eval().to(device)

    folds = [joblib.load(p) for p in patch_cfg["fold_models"]]
    imgsz = int(patch_cfg["imgsz"])
    mean, std = patch_cfg["mean"], patch_cfg["std"]
    window_sizes = [int(x) for x in patch_cfg["window_sizes"]]
    topk = 5

    scores = []
    details = []
    for path in image_paths:
        with Image.open(path) as im_raw:
            im = im_raw.convert("RGB")
            W, H = im.size
            windows = sliding_windows(W, H, window_sizes)
            feats = extract_window_features(model, im, windows, imgsz, mean, std, device)
        per_fold = []
        for fm in folds:
            x = fm["scaler"].transform(feats)
            p = fm["clf"].predict_proba(x)[:, 1]
            per_fold.append(p)
        p_mat = np.stack(per_fold, axis=0)
        p_mean = p_mat.mean(axis=0)
        order = np.argsort(p_mean)[::-1]
        top_idx = order[: min(topk, len(order))]
        score = float(p_mean[top_idx].mean())
        scores.append(score)
        best = windows[int(order[0])]
        details.append(
            {
                "best_patch_score": float(p_mean[int(order[0])]),
                "best_patch_size": int(best[2] - best[0]),
                "best_patch_x": int(best[0]),
                "best_patch_y": int(best[1]),
                "n_windows": len(windows),
            }
        )
    return np.asarray(scores, dtype=float), details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("product_defect/configs/selected_combined.json"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-csv", type=Path, default=Path("product_defect/reports/predictions_combined.csv"))
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg_dir = args.config.parent
    yolo_cfg_path = cfg_dir / cfg["yolo_config"]
    patch_cfg_path = cfg_dir / cfg["patch_config"]
    yolo_cfg = json.loads(yolo_cfg_path.read_text(encoding="utf-8"))
    patch_cfg = json.loads(patch_cfg_path.read_text(encoding="utf-8"))
    # Resolve weight paths relative to their config files, not the current cwd.
    yolo_cfg["models"] = [
        str((yolo_cfg_path.parent / p).resolve()) if not Path(p).is_absolute() else p
        for p in yolo_cfg["models"]
    ]
    patch_cfg["fold_models"] = [
        str((patch_cfg_path.parent / p).resolve()) if not Path(p).is_absolute() else p
        for p in patch_cfg["fold_models"]
    ]
    if patch_cfg.get("state_dict") and not Path(patch_cfg["state_dict"]).is_absolute():
        patch_cfg["state_dict"] = str((patch_cfg_path.parent / patch_cfg["state_dict"]).resolve())

    images = list_images(args.source)
    if not images:
        raise RuntimeError(f"No images found: {args.source}")

    # 1) YOLO ensemble score, with four-rotation averaging.
    yolo_models = yolo_cfg["models"]
    rotations = [int(x) for x in yolo_cfg.get("rotations", [0, 90, 180, 270])]
    yolo_imgsz = int(yolo_cfg["imgsz"])
    yolo_scores_per_model = []
    with tempfile.TemporaryDirectory(prefix="defect_rot_") as td:
        views = make_rotated_views(images, rotations, Path(td))
        for i, weight in enumerate(yolo_models):
            print(f"[yolo {i+1}/{len(yolo_models)}] {weight}", flush=True)
            model = YOLO(str(weight))
            rot_scores = [score_classify(model, views[d], yolo_imgsz, args.device) for d in rotations]
            yolo_scores_per_model.append(np.mean(np.stack(rot_scores, axis=0), axis=0))
    yolo_score = np.mean(np.stack(yolo_scores_per_model, axis=0), axis=0)

    # 2) Patch DINOv2 score, top-5 sliding-window aggregation per fold model.
    print("[patch] extracting sliding-window DINOv2 features ...", flush=True)
    torch_device = f"cuda:{args.device}" if str(args.device).isdigit() else str(args.device)
    patch_score, patch_details = patch_scores(images, patch_cfg, torch_device)

    w_y = float(cfg.get("yolo_weight", 0.5))
    w_p = float(cfg.get("patch_weight", 0.5))
    threshold = float(cfg["threshold"])
    combined = w_y * yolo_score + w_p * patch_score

    rows = []
    for path, ys, ps, cs, det in zip(images, yolo_score, patch_score, combined, patch_details):
        pred = "defect" if cs >= threshold else "good"
        rows.append(
            {
                "image": str(path),
                "image_id": path.stem,
                "yolo_score": f"{float(ys):.6f}",
                "patch_score": f"{float(ps):.6f}",
                "defect_score": f"{float(cs):.6f}",
                "threshold": f"{threshold:.6f}",
                "prediction": pred,
                "confidence": f"{(float(cs) if pred == 'defect' else 1.0 - float(cs)):.6f}",
                **det,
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
            f"{r['image_id']:24s} {r['prediction']:6s} "
            f"combined={r['defect_score']} yolo={r['yolo_score']} patch={r['patch_score']}"
        )


if __name__ == "__main__":
    main()
