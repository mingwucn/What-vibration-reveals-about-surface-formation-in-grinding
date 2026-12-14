#!/usr/bin/env python3
"""
Repeat stochastic training seeds under the same deterministic 16-fold LOGO.

For a single (model, config) pair, runs the same 16 LOGO folds under several
random seeds.  The outer test folds are deterministic (one condition held out
at a time).  With --pin-canonical-validation the validation condition is
pinned to the canonical assignment so only training stochasticity varies
across seeds; without it the validation condition is re-drawn per seed.
Results are saved as JSON/CSV files tagged with the model name.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from train_and_evaluate import (
    CVSplitter,
    run_single_experiment,
    set_seed,
    smart_load_data,
)

OUT_TABLE_DIR = ROOT / "reports" / "evidence" / "tables"
OUT_METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Limit each worker to a single CPU thread so that many tmux workers can run
# in parallel without oversubscribing the host.
torch.set_num_threads(1)


def aggregate_seed_results(
    model: str, config: str, seed_results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    folds_per_seed = [r["folds"] for r in seed_results]
    n_seeds = len(folds_per_seed)
    n_folds = len(folds_per_seed[0])

    seed_avg_maes = []
    for fold_idx in range(n_folds):
        fold_maes = [folds_per_seed[s][fold_idx]["mae"] for s in range(n_seeds)]
        seed_avg_maes.append(float(np.mean(fold_maes)))

    per_seed_mean = [float(np.mean([f["mae"] for f in folds_per_seed[s]])) for s in range(n_seeds)]
    per_seed_std = [float(np.std([f["mae"] for f in folds_per_seed[s]])) for s in range(n_seeds)]

    return {
        "model": model,
        "config": config,
        "n_seeds": n_seeds,
        "n_folds": n_folds,
        "mean_mae_over_seed_averaged_folds": float(np.mean(seed_avg_maes)),
        "std_mae_over_seed_averaged_folds": float(np.std(seed_avg_maes)),
        "mean_of_per_seed_means": float(np.mean(per_seed_mean)),
        "std_of_per_seed_means": float(np.std(per_seed_mean)),
        "seed_means": per_seed_mean,
        "seed_stds": per_seed_std,
        "seed_averaged_fold_maes": seed_avg_maes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Repeat training seeds under LOGO")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--no_checkpoints", action="store_true")
    parser.add_argument(
        "--pin-canonical-validation",
        action="store_true",
        help="Pin the LOGO validation condition per test condition to the "
        "canonical assignment (canonical_logo_assignments.csv) instead of "
        "re-drawing it per seed, so repeats isolate training stochasticity.",
    )
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    val_map = None
    if args.pin_canonical_validation:
        assignments = pd.read_csv(OUT_TABLE_DIR / "canonical_logo_assignments.csv")
        val_map = dict(
            zip(
                assignments["test_condition"].astype(int),
                assignments["validation_condition"].astype(int),
            )
        )
        print(f"Pinned canonical validation assignment ({len(val_map)} folds)", flush=True)

    print(f"\n{'='*60}\n{args.model} / {args.config}\n{'='*60}", flush=True)

    # Load data once; each seed uses the same data dict
    full_data = smart_load_data([args.model], [args.config])

    seed_results: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        set_seed(seed)
        splitter = CVSplitter(n_folds=16, logo=True, seed=seed, logo_val_map=val_map)
        result = run_single_experiment(
            model_name=args.model,
            config=args.config,
            full_data=full_data,
            splitter=splitter,
            device=DEVICE,
            epochs=args.epochs,
            patience=args.patience,
            save_checkpoints=not args.no_checkpoints,
            scale_specs=False,
            scale_target=False,
            artifact_tag=f"_seed{seed}",
        )
        if result is None:
            raise RuntimeError(f"Seed {seed} produced no results")
        result["seed"] = seed
        seed_results.append(result)
        for fold in result["folds"]:
            test_condition = int(fold["fold"]) + 1
            per_seed_rows.append({
                "model": args.model,
                "config": args.config,
                "seed": seed,
                "fold": fold["fold"],
                "repeat": fold.get("repeat", 0),
                "test_condition": test_condition,
                "validation_condition": val_map[test_condition] if val_map else "",
                "mae": fold["mae"],
                "mse": fold["mse"],
                "r2": fold["r2"],
            })
        print(f"  seed {seed}: mean={result['mae_mean']:.4f} std={result['mae_std']:.4f}", flush=True)

    agg = aggregate_seed_results(args.model, args.config, seed_results)
    print(f"  -> seed-averaged MAE: {agg['mean_mae_over_seed_averaged_folds']:.4f} ± {agg['std_mae_over_seed_averaged_folds']:.4f}")

    # Include the seed list in the filename.  When a single seed is passed
    # (e.g. one tmux worker), this keeps parallel workers from overwriting
    # each other.
    seed_tag = "_".join(str(s) for s in seeds)
    tag = f"{args.model}_{args.config.replace('+', '_')}_seeds{seed_tag}"
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(OUT_TABLE_DIR / f"seed_repeat_per_seed_{tag}.csv", index=False)

    with open(OUT_METRICS_DIR / f"seed_repeat_{tag}.json", "w") as f:
        agg_out = dict(agg)
        agg_out["validation_assignment"] = (
            "canonical_seed42" if val_map else "redrawn_per_seed"
        )
        json.dump(agg_out, f, indent=2)

    print(f"Saved {OUT_TABLE_DIR / f'seed_repeat_per_seed_{tag}.csv'}")
    print(f"Saved {OUT_METRICS_DIR / f'seed_repeat_{tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
