#!/usr/bin/env python3
"""
Compute Random Forest ensemble prediction intervals by regenerating LOGO splits
and evaluating each fold's saved model on its held-out test condition.

Outputs:
    reports/evidence/uncertainty/rf_ensemble_intervals.csv
    reports/evidence/uncertainty/rf_ensemble_summary.csv
    reports/evidence/uncertainty/rf_ensemble_calibration.png
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from grinding_physic_fusion.data.dataset import GrindingDataset, load_all_data
from train_and_evaluate import CVSplitter, prepare_sklearn_array

CHECKPOINT_DIR = ROOT / "checkpoints"
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
OUT_DIR = ROOT / "reports" / "evidence" / "uncertainty"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def stem_to_config(stem: str, model: str) -> str:
    """Convert cv_results_<Model>_<config>.json stem back to config string."""
    from grinding_physic_fusion.data.dataset import VALID_CONFIGS
    prefix = f"cv_results_{model}_"
    if not stem.startswith(prefix):
        return ""
    suffix = stem[len(prefix):]
    # Greedily match valid config tokens
    for cfg in sorted(VALID_CONFIGS, key=lambda c: -len(c)):
        if suffix == cfg.replace("+", "_"):
            return cfg
    return ""


def find_best_rf_config() -> tuple[str, str]:
    best_mae = float("inf")
    best_config = ""
    for p in METRICS_DIR.glob("cv_results_RandomForestModel_*.json"):
        with open(p) as f:
            data = json.load(f)
        mae = data.get("metrics", {}).get("mean_mae", float("inf"))
        if mae < best_mae:
            cfg = stem_to_config(p.stem, "RandomForestModel")
            if cfg:
                best_mae = mae
                best_config = cfg
    if not best_config:
        raise RuntimeError("No RandomForestModel results found")
    return "RandomForestModel", best_config


def main() -> int:
    model, config = find_best_rf_config()
    print(f"Best RF config: {config}")
    cfg_file = config.replace("+", "_")

    data_dict = load_all_data(config=config)
    groups = data_dict["condition_ids"]
    targets = data_dict["targets"]
    splitter = CVSplitter(n_folds=16, grouped=False, logo=True, seed=42)

    records: List[dict] = []
    for repeat_idx, fold_idx, train_idx, val_idx, test_idx in splitter.split(groups):
        ckpt = CHECKPOINT_DIR / f"{model}_{cfg_file}_fold{fold_idx}_repeat{repeat_idx}.pkl"
        if not ckpt.exists():
            print(f"Missing checkpoint: {ckpt}")
            continue
        rf = joblib.load(ckpt)

        test_ds = GrindingDataset(data_dict, config, test_idx)
        test_loader = DataLoader(test_ds, batch_size=len(test_ds), shuffle=False)
        inputs_dict, target_tensor, cond_tensor = next(iter(test_loader))
        X_test = prepare_sklearn_array(inputs_dict)
        y_test = target_tensor.numpy().ravel()
        cond_ids = cond_tensor.numpy()

        # Access underlying sklearn ensemble through wrapper
        if hasattr(rf, "model"):
            sklearn_rf = rf.model
        else:
            sklearn_rf = rf
        tree_preds = np.array([tree.predict(X_test) for tree in sklearn_rf.estimators_])
        means = tree_preds.mean(axis=0)
        stds = tree_preds.std(axis=0)

        for i in range(len(y_test)):
            records.append({
                "fold": fold_idx,
                "repeat": repeat_idx,
                "condition_id": int(cond_ids[i]),
                "y_true": float(y_test[i]),
                "y_pred": float(means[i]),
                "y_std": float(stds[i]),
            })

    intervals = pd.DataFrame(records)
    if intervals.empty:
        print("No predictions could be generated")
        return 1

    z = 1.96
    intervals["lower"] = intervals["y_pred"] - z * intervals["y_std"]
    intervals["upper"] = intervals["y_pred"] + z * intervals["y_std"]
    intervals["covered"] = (intervals["y_true"] >= intervals["lower"]) & (intervals["y_true"] <= intervals["upper"])
    intervals["abs_error"] = np.abs(intervals["y_true"] - intervals["y_pred"])
    intervals["interval_width"] = intervals["upper"] - intervals["lower"]

    intervals.to_csv(OUT_DIR / "rf_ensemble_intervals.csv", index=False)

    summary = {
        "model": model,
        "config": config,
        "n_samples": len(intervals),
        "coverage_95": float(intervals["covered"].mean()),
        "mean_interval_width": float(intervals["interval_width"].mean()),
        "median_interval_width": float(intervals["interval_width"].median()),
        "mean_abs_error": float(intervals["abs_error"].mean()),
        "correlation_std_mae": float(intervals["y_std"].corr(intervals["abs_error"])),
    }
    pd.DataFrame([summary]).to_csv(OUT_DIR / "rf_ensemble_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(intervals["y_std"], intervals["abs_error"], alpha=0.4, s=20)
    ax.set_xlabel("RF ensemble standard deviation (µm)")
    ax.set_ylabel("Absolute error (µm)")
    ax.set_title(f"RF ensemble uncertainty calibration\n{model} / {config}")
    ax.plot([0, intervals["y_std"].max()], [0, intervals["y_std"].max()], "r--", lw=1, label="perfect calibration")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rf_ensemble_calibration.png", dpi=300)
    plt.close(fig)

    print(f"Coverage: {summary['coverage_95']:.3f}")
    print(f"Mean interval width: {summary['mean_interval_width']:.6f}")
    print(f"Correlation(std, |error|): {summary['correlation_std_mae']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
