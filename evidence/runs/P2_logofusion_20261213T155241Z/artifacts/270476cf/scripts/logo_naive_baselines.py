#!/usr/bin/env python3
"""Evaluate simple condition-aware baselines under the canonical LOGO splits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from grinding_physic_fusion.data.dataset import load_process_parameters, load_surface_roughness
from train_and_evaluate import CVSplitter, smart_load_data

OUT_PATH = ROOT / "reports" / "evidence" / "tables" / "logo_naive_baselines.csv"


def main() -> int:
    data = smart_load_data(["RandomForestModel"], ["ae_logspec+vib_logspec"])
    y = np.asarray(data["targets"], dtype=float)
    groups = np.asarray(data["condition_ids"], dtype=int)
    params = np.asarray(load_process_parameters(), dtype=float)
    splitter = CVSplitter(n_folds=16, grouped=False, logo=True, seed=42)

    predictions = {"Training-target mean": np.empty_like(y), "Training-target median": np.empty_like(y), "Nearest training condition": np.empty_like(y)}
    for _, fold, train_idx, _val_idx, test_idx in splitter.split(groups):
        train_conditions = np.unique(groups[train_idx])
        test_condition = fold + 1
        train_y = y[train_idx]
        predictions["Training-target mean"][test_idx] = train_y.mean()
        predictions["Training-target median"][test_idx] = np.median(train_y)

        scale = params[train_conditions - 1].std(axis=0, ddof=0)
        scale[scale == 0] = 1.0
        distances = np.linalg.norm((params[train_conditions - 1] - params[test_condition - 1]) / scale, axis=1)
        nearest_condition = int(train_conditions[np.argmin(distances)])
        nearest_mean = y[groups == nearest_condition].mean()
        predictions["Nearest training condition"][test_idx] = nearest_mean

    rows = []
    for name, pred in predictions.items():
        per_condition = [np.abs(pred[groups == c] - y[groups == c]).mean() for c in range(1, 17)]
        rows.append({"baseline": name, "overall_mae": float(np.abs(pred - y).mean()), "median_condition_mae": float(np.median(per_condition)), "max_condition_mae": float(np.max(per_condition))})
    out = pd.DataFrame(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    print(out.to_string(index=False))
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
