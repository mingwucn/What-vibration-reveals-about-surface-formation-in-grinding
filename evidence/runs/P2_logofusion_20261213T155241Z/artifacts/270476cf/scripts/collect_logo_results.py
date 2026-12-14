#!/usr/bin/env python3
"""
Collector for the deep-learning LOGO campaign.

- Scans reports/evidence/metrics/cv_results_*.json.
- Compares the best DL result against the LightGBM baseline.
- If a DL model beats LightGBM, regenerates full_results.csv and the academic report.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
TARGET_MAE = 0.02772  # LightGBM / vib_spec baseline


def load_cv_result(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def find_best_lightgbm() -> tuple[float, Path | None]:
    best_mae = float("inf")
    best_path: Path | None = None
    for path in METRICS_DIR.glob("cv_results_LightGBMModel_*.json"):
        data = load_cv_result(path)
        mae = data.get("metrics", {}).get("mean_mae", float("inf"))
        if mae < best_mae:
            best_mae = mae
            best_path = path
    return best_mae, best_path


def collect_dl_results(dl_models: set[str]) -> pd.DataFrame:
    rows = []
    for path in METRICS_DIR.glob("cv_results_*.json"):
        data = load_cv_result(path)
        model = data.get("model_name", "")
        if model not in dl_models:
            continue
        metrics = data.get("metrics", {})
        rows.append({
            "model": model,
            "config": data.get("model_key", ""),
            "mae_mean": metrics.get("mean_mae", np.nan),
            "mae_std": metrics.get("std_mae", np.nan),
            "r2_mean": metrics.get("mean_r2", np.nan),
            "n_folds": metrics.get("n_folds", data.get("n_folds", 0)),
            "path": path.name,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("mae_mean").reset_index(drop=True)
    return df


def main() -> int:
    dl_models = {
        # Feature-only / tabular DL
        "PhysicsMLP", "ParamsMLP", "FeatureOnlyModel", "AttentionMLP",
        "BilinearFusionNetwork",
        # Spectrogram / CNN DL
        "ResNetVibCNN", "ResNetAECNN", "MultiscaleSpectrogramCNN",
        "ChannelAttentionCNN", "ResNetFusion",
    }
    dl_df = collect_dl_results(dl_models)
    if dl_df.empty:
        print("No DL results found yet.")
        return 0

    baseline_mae, baseline_path = find_best_lightgbm()
    if baseline_path is None:
        baseline_mae = TARGET_MAE
        baseline_label = f"fallback target MAE = {baseline_mae:.5f}"
    else:
        baseline_label = f"LightGBM {baseline_path.name} MAE = {baseline_mae:.5f}"

    best_dl = dl_df.iloc[0]
    print("\n=== DL LOGO campaign summary ===")
    print(f"Baseline : {baseline_label}")
    print(f"Best DL  : {best_dl['model']} / {best_dl['config']}  MAE={best_dl['mae_mean']:.5f} ± {best_dl['mae_std']:.5f}")
    print(f"\nAll DL results ({len(dl_df)} entries):")
    print(dl_df.to_string(index=False))

    if best_dl["mae_mean"] < baseline_mae:
        print(f"\n*** DL model {best_dl['model']} beats the LightGBM baseline. Regenerating report... ***")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "regenerate_full_results.py")], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "generate_academic_report.py")], check=True)
        print("Report regenerated.")
    else:
        print(f"\nNo DL model beat the LightGBM baseline ({baseline_mae:.5f}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
