#!/usr/bin/env python3
"""Merge seed-repeat JSON/CSV files into final aggregated tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"


def load_json(path: Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    merged_records: List[Dict[str, Any]] = []

    # 1. Pre-aggregated files (e.g. RF) that already combine several seeds.
    #    Skip the merged output file to avoid double-counting.
    for path in sorted(METRICS_DIR.glob("seed_repeat_*.json")):
        if "_seeds" in path.name or path.name == "seed_repeat_merged.json":
            continue
        data = load_json(path)
        merged_records.append({
            "model": data["model"],
            "config": data["config"],
            "n_seeds": data["n_seeds"],
            "mean_mae": data["mean_mae_over_seed_averaged_folds"],
            "std_mae": data["std_mae_over_seed_averaged_folds"],
            "seed_means": data["seed_means"],
            "seed_stds": data["seed_stds"],
            "seed_averaged_fold_maes": data["seed_averaged_fold_maes"],
        })

    # 2. Per-seed files that need merging across seeds.
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for path in sorted(METRICS_DIR.glob("seed_repeat_*_seeds*.json")):
        data = load_json(path)
        key = (data["model"], data["config"])
        groups.setdefault(key, []).append(data)

    for (model, config), parts in groups.items():
        parts = sorted(parts, key=lambda d: d.get("seed", d["mean_mae_over_seed_averaged_folds"]))
        all_fold_maes = []
        for p in parts:
            if "seed_averaged_fold_maes" in p:
                all_fold_maes.append(p["seed_averaged_fold_maes"])
            else:
                seed = p.get("seed")
                pattern = f"seed_repeat_per_seed_{model}_{config.replace('+', '_')}_seeds*.csv"
                candidates = [c for c in TABLES_DIR.glob(pattern) if (seed is None or f"_seeds{seed}" in c.name)]
                if not candidates:
                    raise FileNotFoundError(f"No per-seed CSV for {model}/{config} seed {seed}")
                df = pd.read_csv(candidates[0]).sort_values("fold")
                all_fold_maes.append(df["mae"].tolist())
        n_folds = len(all_fold_maes[0])
        seed_avg = [float(np.mean([folds[f] for folds in all_fold_maes])) for f in range(n_folds)]
        seed_means = [float(p["mean_mae_over_seed_averaged_folds"]) for p in parts]
        seed_stds = [float(p["std_mae_over_seed_averaged_folds"]) for p in parts]
        merged_records.append({
            "model": model,
            "config": config,
            "n_seeds": len(parts),
            "mean_mae": float(np.mean(seed_avg)),
            "std_mae": float(np.std(seed_avg)),
            "seed_means": seed_means,
            "seed_stds": seed_stds,
            "seed_averaged_fold_maes": seed_avg,
        })

    if not merged_records:
        print("No seed-repeat result files found.")
        return 1

    merged_df = pd.DataFrame(merged_records)
    merged_df = merged_df.sort_values("mean_mae")
    merged_df.to_csv(TABLES_DIR / "seed_repeat_aggregated.csv", index=False)

    merged_rows = []
    for rec in merged_records:
        for f, mae in enumerate(rec["seed_averaged_fold_maes"]):
            merged_rows.append({"model": rec["model"], "config": rec["config"], "condition": f + 1, "seed_avg_mae": mae})
    pd.DataFrame(merged_rows).to_csv(TABLES_DIR / "seed_repeat_per_condition_mae.csv", index=False)

    # Wilcoxon tests: RF vs each DL baseline
    by_key = {(r["model"], r["config"]): r["seed_averaged_fold_maes"] for r in merged_records}
    rf_key = ("RandomForestModel", "ae_logspec+vib_logspec")
    test_results = []
    if rf_key in by_key:
        rf_maes = np.array(by_key[rf_key])
        for key, maes in by_key.items():
            if key == rf_key:
                continue
            maes = np.array(maes)
            stat, p = stats.wilcoxon(rf_maes, maes, alternative="two-sided", zero_method="zsplit")
            test_results.append({
                "model_a": rf_key[0], "config_a": rf_key[1],
                "model_b": key[0], "config_b": key[1],
                "n_conditions": len(rf_maes),
                "mean_mae_a": float(np.mean(rf_maes)),
                "mean_mae_b": float(np.mean(maes)),
                "wilcoxon_statistic": float(stat),
                "pvalue_raw": float(p),
            })
        if test_results:
            tests_df = pd.DataFrame(test_results)
            pvals = tests_df["pvalue_raw"].values
            sorted_idx = np.argsort(pvals)
            m = len(pvals)
            holm = np.empty_like(pvals)
            for rank, idx in enumerate(sorted_idx, start=1):
                holm[idx] = min(pvals[idx] * (m - rank + 1), 1.0)
            tests_df["pvalue_holm"] = holm
            tests_df["significant_05"] = tests_df["pvalue_holm"] < 0.05
            tests_df.to_csv(TABLES_DIR / "seed_repeat_wilcoxon_tests.csv", index=False)
            print(tests_df.to_string(index=False))

    with open(METRICS_DIR / "seed_repeat_merged.json", "w") as f:
        json.dump(merged_records, f, indent=2)

    print(f"\nSaved aggregated tables ({len(merged_records)} model/config pairs).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
