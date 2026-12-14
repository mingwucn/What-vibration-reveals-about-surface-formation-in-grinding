#!/usr/bin/env python3
"""Cross-conformal prediction intervals for the best random forest.

Outputs:
  reports/evidence/uncertainty/rf_conformal_intervals.csv
  reports/evidence/plots/results/rf_conformal_intervals.png
  Manuscript_P1/images/rf_conformal_intervals.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from grinding_physic_fusion.data.dataset import load_all_data
from grinding_physic_fusion.visualization import FigureProfiles, MutableFigure, PublicationPalette, PublicationPlotter
from train_and_evaluate import scale_data_dict

PublicationPlotter.set_style()

OUT_DIR = ROOT / "reports" / "evidence" / "uncertainty"
PLOTS_DIR = ROOT / "reports" / "evidence" / "plots" / "results"
MANUSCRIPT_P1_DIR = ROOT / "Manuscript_P1" / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CONFIG = "ae_logspec+vib_logspec"
N_FOLDS = 16
ALPHA = 0.05


def flatten_config(data: dict) -> np.ndarray:
    keys = sorted([k for k in data.keys() if k not in {"targets", "condition_ids", "pass_ids", "sample_ids"}])
    parts = []
    for key in keys:
        arr = data[key]
        if arr is None:
            continue
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        elif arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        parts.append(arr)
    return np.concatenate(parts, axis=1)


def main() -> int:
    print("Loading data ...", flush=True)
    full = load_all_data(config=CONFIG)
    scaled, _ = scale_data_dict(full, np.arange(len(full["targets"])), scale_specs=True, scale_target=False)
    X = flatten_config(scaled)
    y = scaled["targets"]
    groups = scaled["condition_ids"]

    # Ensure groups are 1..16
    unique_groups = np.unique(groups)
    print(f"Groups: {unique_groups}", flush=True)

    preds_all = []
    y_true_all = []
    cond_all = []
    std_all = []

    for g in unique_groups:
        test_idx = np.where(groups == g)[0]
        train_idx = np.where(groups != g)[0]

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        model = RandomForestRegressor(n_estimators=50, max_depth=20, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)

        pred_test = model.predict(X_test)
        # tree-level standard deviation as an uncertainty score
        tree_preds = np.array([tree.predict(X_test) for tree in model.estimators_])
        tree_std = tree_preds.std(axis=0)

        preds_all.extend(pred_test)
        y_true_all.extend(y_test)
        cond_all.extend([g] * len(test_idx))
        std_all.extend(tree_std)

    preds_all = np.array(preds_all)
    y_true_all = np.array(y_true_all)
    std_all = np.array(std_all)
    residuals = np.abs(y_true_all - preds_all)

    # Calibrate a multiplicative scaling factor on out-of-fold predictions
    ratios = residuals / np.where(std_all > 1e-9, std_all, 1e-9)
    k = int(np.ceil((1 - ALPHA) * (len(ratios) + 1)))
    scale_factor = float(np.sort(ratios)[k - 1])

    lower_all = preds_all - scale_factor * std_all
    upper_all = preds_all + scale_factor * std_all

    df = pd.DataFrame({
        "condition_id": cond_all,
        "y_true": y_true_all,
        "y_pred": preds_all,
        "y_std": std_all,
        "lower": lower_all,
        "upper": upper_all,
    })
    df["covered"] = (df["y_true"] >= df["lower"]) & (df["y_true"] <= df["upper"])
    df["interval_width"] = df["upper"] - df["lower"]
    df.to_csv(OUT_DIR / "rf_conformal_intervals.csv", index=False)

    coverage = df["covered"].mean()
    mae = np.abs(df["y_true"] - df["y_pred"]).mean()
    mean_width = df["interval_width"].mean()
    print(f"Coverage: {coverage:.3f}, MAE: {mae:.5f}, mean width: {mean_width:.5f}, scale={scale_factor:.3f}", flush=True)

    # Plot sorted by prediction
    order = np.argsort(df["y_pred"])
    managed = MutableFigure("rf_conformal_intervals.png", profile=FigureProfiles.DOUBLE, out_dir=PLOTS_DIR, manuscript_p1_dir=MANUSCRIPT_P1_DIR, metadata={"generator": "scripts/review_rf_uncertainty.py"})
    fig, ax = managed.create()
    ax.fill_between(range(len(order)), df["lower"].iloc[order], df["upper"].iloc[order], alpha=0.3, color=PublicationPalette.UNCERTAINTY, label="95% conformal PI")
    ax.plot(range(len(order)), df["y_pred"].iloc[order], color=PublicationPalette.PREDICTED, label="Predicted", lw=1)
    ax.scatter(range(len(order)), df["y_true"].iloc[order], c=PublicationPalette.OBSERVED, s=10, label="Observed", zorder=3)
    ax.set_xlabel("Sample index (sorted by prediction)")
    ax.set_ylabel("Surface roughness (µm)")
    ax.set_title(f"Random-forest conformal intervals ({CONFIG})\ncoverage={coverage:.1%}, mean width={mean_width:.4f} µm")
    ax.legend()
    fig.tight_layout()
    managed.save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
