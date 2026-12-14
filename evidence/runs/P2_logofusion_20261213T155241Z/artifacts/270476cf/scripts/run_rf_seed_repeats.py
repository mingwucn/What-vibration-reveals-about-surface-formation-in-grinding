#!/usr/bin/env python3
"""Five-seed RF LOGO sensitivity with an explicit training-data budget."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.data.dataset import discover_samples, load_process_parameters, load_surface_roughness

TABLES_DIR = ROOT / "reports" / "evidence" / "tables"
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"


def load_logspec_data():
    alt = np.load(ROOT / "data" / "intermediate" / "cached_specs" / "alternative_reps.npz")
    ms = np.load(ROOT / "data" / "intermediate" / "cached_specs" / "mean_specs.npz")
    # mean_specs includes targets and ids
    X_ae = alt["ae_logspec"].reshape(len(alt["ae_logspec"]), -1)
    X_vib = alt["vib_logspec"].reshape(len(alt["vib_logspec"]), -1)
    X = np.hstack([X_ae, X_vib])
    y = ms["targets"]
    groups = ms["condition_ids"]
    return X, y, groups


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=8)
    parser.add_argument(
        "--training-budget",
        choices=("canonical14", "all15"),
        default="canonical14",
        help="canonical14 excludes the archived validation condition; all15 is a deployment-style sensitivity.",
    )
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, groups = load_logspec_data()
    unique_groups = np.unique(groups)
    assignments = pd.read_csv(TABLES_DIR / "canonical_logo_assignments.csv")
    validation_by_test = dict(
        zip(assignments["test_condition"].astype(int), assignments["validation_condition"].astype(int))
    )

    rows = []
    seed_results = []
    for seed in seeds:
        rf = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=seed, n_jobs=-1)
        fold_maes = []
        fold_records = []
        for test_g in unique_groups:
            validation_g = validation_by_test[int(test_g)]
            if args.training_budget == "canonical14":
                train_mask = (groups != test_g) & (groups != validation_g)
            else:
                train_mask = groups != test_g
            test_mask = groups == test_g
            rf.fit(X[train_mask], y[train_mask])
            pred = rf.predict(X[test_mask])
            mae = float(np.mean(np.abs(pred - y[test_mask])))
            fold_maes.append(mae)
            fold_records.append({
                "fold": int(test_g)-1,
                "test_condition": int(test_g),
                "validation_condition": int(validation_g),
                "n_training_conditions": int(len(np.unique(groups[train_mask]))),
                "mae": mae,
            })
            rows.append({"model": "RandomForestModel", "config": "ae_logspec+vib_logspec", "seed": seed,
                         "fold": int(test_g)-1, "test_condition": int(test_g),
                         "validation_condition": int(validation_g),
                         "n_training_conditions": int(len(np.unique(groups[train_mask]))), "mae": mae})
        mean_mae = float(np.mean(fold_maes))
        std_mae = float(np.std(fold_maes))
        seed_results.append({"seed": seed, "mean_mae": mean_mae, "std_mae": std_mae, "folds": fold_records})
        print(f"  seed {seed}: {mean_mae:.4f} ± {std_mae:.4f}", flush=True)

    # aggregate seed-averaged per condition
    seed_avg = []
    for i, test_g in enumerate(unique_groups):
        vals = [sr["folds"][i]["mae"] for sr in seed_results]
        seed_avg.append(float(np.mean(vals)))
    agg = {
        "model": "RandomForestModel",
        "config": "ae_logspec+vib_logspec",
        "n_seeds": len(seeds),
        "training_budget": args.training_budget,
        "n_training_conditions": 14 if args.training_budget == "canonical14" else 15,
        "mean_mae_over_seed_averaged_folds": float(np.mean(seed_avg)),
        "std_mae_over_seed_averaged_folds": float(np.std(seed_avg)),
        "seed_means": [sr["mean_mae"] for sr in seed_results],
        "seed_stds": [sr["std_mae"] for sr in seed_results],
        "seed_averaged_fold_maes": seed_avg,
    }
    tag = "RandomForestModel_ae_logspec_vib_logspec"
    if args.training_budget == "all15":
        tag += "_all15"
    pd.DataFrame(rows).to_csv(TABLES_DIR / f"seed_repeat_per_seed_{tag}.csv", index=False)
    with open(METRICS_DIR / f"seed_repeat_{tag}.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"seed-averaged MAE: {agg['mean_mae_over_seed_averaged_folds']:.4f} ± {agg['std_mae_over_seed_averaged_folds']:.4f}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
