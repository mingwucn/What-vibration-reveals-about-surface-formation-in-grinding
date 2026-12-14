#!/usr/bin/env python3
"""
Pairwise statistical comparison of model/config combinations with
Holm-Bonferroni correction and bootstrap confidence intervals for mean MAE.

Outputs:
    reports/evidence/tables/statistical_tests_corrected.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
PREDICTIONS_DIR = ROOT / "reports" / "evidence" / "predictions"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"


def load_fold_maes(path: Path) -> List[float]:
    with open(path) as f:
        data = json.load(f)
    if "fold_records" in data:
        return [float(r["mae"]) for r in data["fold_records"]]
    if "folds" in data:
        return [float(r["mae"]) for r in data["folds"]]
    # Prefer explicit source-artifacts list
    source = data.get("source_artifacts", {})
    preds = source.get("predictions", [])
    if preds:
        maes: List[float] = []
        for csv_path in preds:
            df = pd.read_csv(csv_path)
            mae = float(np.mean(np.abs(df["y_pred"].to_numpy() - df["y_true"].to_numpy())))
            maes.append(mae)
        return maes
    # Fallback: glob predictions from model/config stem (drop cv_results_ prefix)
    stem = path.stem.replace("cv_results_", "")
    maes = []
    for csv_path in sorted(PREDICTIONS_DIR.glob(f"{stem}_fold*.csv")):
        df = pd.read_csv(csv_path)
        mae = float(np.mean(np.abs(df["y_pred"].to_numpy() - df["y_true"].to_numpy())))
        maes.append(mae)
    if not maes:
        raise ValueError(f"No fold data found for {path}")
    return maes


def find_result(model_name: str, config_contains: str = "") -> Tuple[Path, List[float]]:
    candidates = []
    for p in METRICS_DIR.glob(f"cv_results_{model_name}_*.json"):
        if config_contains and config_contains not in p.stem:
            continue
        try:
            maes = load_fold_maes(p)
        except Exception:
            continue
        candidates.append((p, maes, np.mean(maes)))
    if not candidates:
        raise FileNotFoundError(f"No result found for {model_name} {config_contains}")
    candidates.sort(key=lambda x: x[2])
    return candidates[0][0], candidates[0][1]


def wilcoxon_report(a: List[float], b: List[float]) -> Dict[str, Any]:
    diff = np.array(a) - np.array(b)
    if np.all(diff == 0):
        return {"statistic": np.nan, "pvalue_raw": 1.0, "median_diff": 0.0}
    stat, p = wilcoxon(diff, zero_method="zsplit")
    return {"statistic": float(stat), "pvalue_raw": float(p), "median_diff": float(np.median(diff))}


def bootstrap_ci(values: List[float], n_boot: int = 2000, ci: float = 0.95) -> Tuple[float, float]:
    rng = np.random.default_rng(42)
    arr = np.asarray(values)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    alpha = (1 - ci) / 2
    return float(np.quantile(boot_means, alpha)), float(np.quantile(boot_means, 1 - alpha))


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    comparisons = [
        ("Best RF", "RandomForestModel", "", "Best LightGBM", "LightGBMModel", ""),
        ("Best RF", "RandomForestModel", "", "Best XGBoost", "XGBoostModel", ""),
        ("Best RF", "RandomForestModel", "", "Best DL", "ResNetVibCNN", ""),
        ("Best RF", "RandomForestModel", "", "Best fusion DL", "BilinearFusionNetwork", ""),
        ("Best LightGBM", "LightGBMModel", "", "Best DL", "ResNetVibCNN", ""),
        ("Best DL", "ResNetVibCNN", "", "Best DL (feature-only)", "BilinearFusionNetwork", "ae_features_vib_features_physics_pp"),
        ("Spectrogram RF", "RandomForestModel", "ae_spec_vib_spec", "Feature RF", "RandomForestModel", "ae_features_vib_features_physics_pp"),
        ("AE+VIB spec", "RandomForestModel", "ae_spec_vib_spec", "VIB spec only", "RandomForestModel", "vib_spec"),
    ]

    rows = []
    for label_a, model_a, cfg_a, label_b, model_b, cfg_b in comparisons:
        try:
            path_a, maes_a = find_result(model_a, cfg_a)
            path_b, maes_b = find_result(model_b, cfg_b)
        except FileNotFoundError as exc:
            print(f"Skipping {label_a} vs {label_b}: {exc}")
            continue
        report = wilcoxon_report(maes_a, maes_b)
        ci_a = bootstrap_ci(maes_a)
        ci_b = bootstrap_ci(maes_b)
        rows.append({
            "comparison": f"{label_a} vs {label_b}",
            "model_a": model_a,
            "config_a": path_a.stem,
            "mean_mae_a": np.mean(maes_a),
            "ci_lower_a": ci_a[0],
            "ci_upper_a": ci_a[1],
            "model_b": model_b,
            "config_b": path_b.stem,
            "mean_mae_b": np.mean(maes_b),
            "ci_lower_b": ci_b[0],
            "ci_upper_b": ci_b[1],
            "median_diff": report["median_diff"],
            "wilcoxon_statistic": report["statistic"],
            "pvalue_raw": report["pvalue_raw"],
        })

    df = pd.DataFrame(rows)
    # Holm-Bonferroni correction
    if not df.empty:
        pvals = df["pvalue_raw"].to_numpy()
        n = len(pvals)
        sorted_idx = np.argsort(pvals)
        corrected = np.empty(n)
        prev = 0.0
        for rank, idx in enumerate(sorted_idx):
            corrected[idx] = max(prev, pvals[idx] * (n - rank))
            prev = corrected[idx]
        corrected = np.minimum(corrected, 1.0)
        df["pvalue_holm"] = corrected
        df["significant_05"] = df["pvalue_holm"] < 0.05

    out_path = TABLES_DIR / "statistical_tests_corrected.csv"
    if df.empty:
        print("No comparisons could be made; empty table saved")
        df.to_csv(out_path, index=False)
        return 1
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")
    print(df[["comparison", "mean_mae_a", "mean_mae_b", "pvalue_raw", "pvalue_holm", "significant_05"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
