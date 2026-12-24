#!/usr/bin/env python3
"""Run group-aware 5-fold YOLOv5 classification CV and write OOF scores."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolov5-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/derived"))
    parser.add_argument("--model", default="yolov5s-cls.pt")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--optimizer", default="AdamW")
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--decay", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--cache", default="ram")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("product_defect_yolov5/reports"))
    args = parser.parse_args()

    root = args.yolov5_root.resolve()
    data_root = args.data_root.resolve()
    runs_dir = args.runs_dir.resolve()
    out_dir = args.out_dir.resolve()
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    eval_script = Path(__file__).with_name("eval_yolov5.py").resolve()
    oof_paths = []
    start_all = time.time()

    for fold in args.folds:
        fold_data = data_root / "classification_rot4" / f"seed{args.seed}" / f"fold{fold}"
        if not fold_data.exists():
            raise FileNotFoundError(fold_data)
        project = runs_dir / args.variant
        fold_dir = project / f"fold{fold}"
        log_path = log_dir / f"{args.variant}_seed{args.seed}_fold{fold}.log"
        cmd = [
            sys.executable,
            str(root / "classify" / "train.py"),
            "--model", args.model,
            "--data", str(fold_data),
            "--epochs", str(args.epochs),
            "--img", str(args.imgsz),
            "--batch-size", str(args.batch_size),
            "--device", args.device,
            "--workers", str(args.workers),
            "--project", str(project),
            "--name", f"fold{fold}",
            "--exist-ok",
            "--pretrained", "True",
            "--optimizer", args.optimizer,
            "--lr0", str(args.lr0),
            "--decay", str(args.decay),
            "--dropout", str(args.dropout),
            "--label-smoothing", str(args.label_smoothing),
            "--seed", str(args.seed),
            "--cache", args.cache,
        ]
        print(f"[{args.variant}] training fold {fold} ...", flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as logf:
            subprocess.run(cmd, cwd=root, stdout=logf, stderr=subprocess.STDOUT, check=True)
        print(f"[{args.variant}] fold {fold} trained in {time.time()-t0:.1f}s", flush=True)
        best = fold_dir / "weights" / "best.pt"
        if not best.exists():
            raise FileNotFoundError(best)
        oof = out_dir / f"oof_{args.variant}_seed{args.seed}_fold{fold}.csv"
        subprocess.run(
            [
                sys.executable,
                str(eval_script),
                "--yolov5-root", str(root),
                "--weights", str(best),
                "--val-dir", str(fold_data / "val"),
                "--imgsz", str(args.imgsz),
                "--device", args.device,
                "--variant", args.variant,
                "--fold", str(fold),
                "--split-seed", str(args.seed),
                "--manifest", str(data_root / "manifest.csv"),
                "--out", str(oof),
            ],
            check=True,
        )
        oof_paths.append(oof)

    all_df = pd.concat([pd.read_csv(p) for p in oof_paths], ignore_index=True)
    all_df = all_df.sort_values(["fold", "image_id"])
    combined = out_dir / f"oof_{args.variant}_seed{args.seed}.csv"
    all_df.to_csv(combined, index=False)
    print(f"wrote combined OOF {combined} rows={len(all_df)} elapsed={time.time()-start_all:.1f}s")


if __name__ == "__main__":
    main()
