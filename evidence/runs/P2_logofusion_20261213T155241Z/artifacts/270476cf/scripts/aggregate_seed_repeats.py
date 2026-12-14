#!/usr/bin/env python3
"""Aggregate seed-repeat results, run Wilcoxon tests on seed-averaged per-condition MAEs, and produce manuscript-ready tables."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"


def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def main() -> int:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Discover seed-repeat result files
    files = sorted(METRICS_DIR.glob("seed_repeat_*.json"))
    if not files:
        print("No seed-repeat result files found.")
        return 1

    raw_records = []
    incomplete_files = []
    for f in files:
        data = load_json(f)
        if not isinstance(data, dict):
            # seed_repeat_merged.json is a list-valued output of
            # merge_seed_repeat_results.py, not a primary result.
            print(f"Skipping non-dict result: {f.name}")
            continue
        if "seed_averaged_fold_maes" not in data:
            incomplete_files.append(f.name)
            continue
        if data.get("training_budget") == "all15":
            print(f"Skipping deployment-style all15 result from equal-budget inference: {f.name}")
            continue
        raw_records.append({
            "model": data["model"],
            "config": data["config"],
            "n_seeds": data.get("n_seeds", 1),
            "mean_mae": data["mean_mae_over_seed_averaged_folds"],
            "std_mae": data["std_mae_over_seed_averaged_folds"],
            "seed_means": data.get("seed_means", []),
            "seed_stds": data.get("seed_stds", []),
            "seed_averaged_fold_maes": data["seed_averaged_fold_maes"],
        })

    # Combine per-seed files into one record per (model, config).
    from collections import defaultdict
    grouped: Dict[tuple, List[dict]] = defaultdict(list)
    for rec in raw_records:
        grouped[(rec["model"], rec["config"])].append(rec)

    records = []
    for key, group in grouped.items():
        if len(group) == 1 and group[0]["n_seeds"] > 1:
            # Already an aggregated multi-seed record (e.g. RandomForest)
            records.append(group[0])
            continue
        # Combine single-seed records
        all_fold_maes = np.array([rec["seed_averaged_fold_maes"] for rec in group])
        seed_avg_fold_maes = all_fold_maes.mean(axis=0).tolist()
        records.append({
            "model": key[0],
            "config": key[1],
            "n_seeds": len(group),
            "mean_mae": float(np.mean(seed_avg_fold_maes)),
            "std_mae": float(np.std(seed_avg_fold_maes, ddof=0)),
            "seed_means": [rec["mean_mae"] for rec in group],
            "seed_stds": [rec["std_mae"] for rec in group],
            "seed_averaged_fold_maes": seed_avg_fold_maes,
        })

    # No fallback to seed_repeat_merged.json: an earlier version silently
    # filled missing groups from that legacy file, which let stale fold-level
    # MAEs (from superseded runs) propagate into the manuscript tables.
    # Primary per-seed files must be complete instead; incomplete ones abort
    # the run below rather than being papered over.
    if incomplete_files:
        raise SystemExit(
            "Incomplete seed-repeat result files (missing "
            "'seed_averaged_fold_maes'):\n  - "
            + "\n  - ".join(incomplete_files)
            + "\nRegenerate them from the archived runs (e.g. "
            "scripts/convert_trajectorycnn_seed_repeats.py) or remove them."
        )

    df = pd.DataFrame(records)
    df.to_csv(TABLES_DIR / "seed_repeat_aggregated.csv", index=False)
    print("Saved seed_repeat_aggregated.csv")

    # Seed-level overall MAEs table (matches the manuscript's tabular format)
    model_display = {
        "RandomForestModel": "RandomForest",
        "ResNetVibCNN": "ResNetVibCNN",
        "ResNetAECNN": "ResNetAECNN",
        "ChannelAttentionCNN": "ChannelAttentionCNN",
        "ResNetFusion": "ResNetFusion",
        "BilinearFusionNetwork": "BilinearFusion",
        "TrajectoryCNN": "TrajectoryCNN",
    }
    seed_rows = []
    for rec in records:
        means = rec["seed_means"]
        if len(means) != 5:
            raise SystemExit(
                f"{rec['model']}/{rec['config']} has {len(means)} seed(s), "
                "expected 5 (seeds 42-46); refusing to emit a partial "
                "seed-level table."
            )
        seed_rows.append({
            "Model": model_display.get(rec["model"], rec["model"]),
            "Config": rec["config"].replace("_", "-"),
            **{f"Seed {42 + i}": means[i] for i in range(5)},
        })
    seed_df = pd.DataFrame(seed_rows)
    seed_df = seed_df[["Model", "Config", "Seed 42", "Seed 43", "Seed 44", "Seed 45", "Seed 46"]]
    seed_df.to_csv(TABLES_DIR / "seed_repeat_seed_level_maes.csv", index=False)
    print("Saved seed_repeat_seed_level_maes.csv")

    # Build per-condition seed-averaged MAE table
    per_condition_rows = []
    for rec in records:
        for fold_idx, mae in enumerate(rec["seed_averaged_fold_maes"]):
            per_condition_rows.append({
                "model": rec["model"],
                "config": rec["config"],
                "condition": fold_idx + 1,
                "seed_avg_mae": mae,
            })
    per_condition_df = pd.DataFrame(per_condition_rows)
    per_condition_df.to_csv(TABLES_DIR / "seed_repeat_per_condition_mae.csv", index=False)
    print("Saved seed_repeat_per_condition_mae.csv")

    # Wilcoxon signed-rank tests on seed-averaged per-condition MAEs
    # Compare best RF against each stochastic DL baseline
    rf_label = ("RandomForestModel", "ae_logspec+vib_logspec")
    by_key = {(r["model"], r["config"]): r["seed_averaged_fold_maes"] for r in records}
    if rf_label not in by_key:
        print("RF results not found; skipping statistical tests.")
        return 0

    rf_maes = np.array(by_key[rf_label])
    test_results = []
    for key, maes in by_key.items():
        if key == rf_label:
            continue
        maes = np.array(maes)
        stat, p = stats.wilcoxon(rf_maes, maes, alternative="two-sided", zero_method="zsplit")
        test_results.append({
            "model_a": rf_label[0],
            "config_a": rf_label[1],
            "model_b": key[0],
            "config_b": key[1],
            "n_conditions": len(rf_maes),
            "mean_mae_a": float(np.mean(rf_maes)),
            "mean_mae_b": float(np.mean(maes)),
            "wilcoxon_statistic": float(stat),
            "pvalue_raw": float(p),
        })

    tests_df = pd.DataFrame(test_results)
    # Holm-Bonferroni correction across the comparisons made here
    if len(tests_df) > 0:
        pvals = tests_df["pvalue_raw"].values
        sorted_idx = np.argsort(pvals)
        holm = np.empty_like(pvals)
        m = len(pvals)
        running_max = 0.0
        for rank, idx in enumerate(sorted_idx, start=1):
            running_max = max(running_max, pvals[idx] * (m - rank + 1))
            holm[idx] = min(running_max, 1.0)
        tests_df["pvalue_holm"] = holm
        tests_df["significant_05"] = tests_df["pvalue_holm"] < 0.05
    tests_df.to_csv(TABLES_DIR / "seed_repeat_wilcoxon_tests.csv", index=False)
    print("Saved seed_repeat_wilcoxon_tests.csv")
    print(tests_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
