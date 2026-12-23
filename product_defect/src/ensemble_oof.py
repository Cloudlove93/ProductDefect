#!/usr/bin/env python3
"""Average image-level score tables from several OOF experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--weights", type=float, nargs="+", default=None)
    args = parser.parse_args()

    dfs = [pd.read_csv(p).sort_values("image_id").reset_index(drop=True) for p in args.inputs]
    weights = np.ones(len(dfs), dtype=float) if args.weights is None else np.asarray(args.weights, dtype=float)
    if len(weights) != len(dfs):
        raise ValueError("weights length must match inputs")
    weights = weights / weights.sum()

    base = dfs[0].copy()
    for df in dfs[1:]:
        if list(df["image_id"]) != list(base["image_id"]):
            raise ValueError("image_id order/content mismatch")
        if list(df["label"]) != list(base["label"]):
            raise ValueError("label mismatch")

    score_cols = [
        c
        for c in base.columns
        if c.startswith("score") and all(c in df.columns for df in dfs) and pd.api.types.is_numeric_dtype(base[c])
    ]
    for col in score_cols:
        stacked = np.stack([df[col].to_numpy(dtype=float) for df in dfs], axis=0)
        base[col] = np.average(stacked, axis=0, weights=weights)

    base["variant"] = args.variant
    base["n_ensemble_members"] = len(dfs)
    base["ensemble_weights"] = ",".join(f"{w:.4f}" for w in weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(base)} rows; averaged columns: {score_cols}")


if __name__ == "__main__":
    main()
