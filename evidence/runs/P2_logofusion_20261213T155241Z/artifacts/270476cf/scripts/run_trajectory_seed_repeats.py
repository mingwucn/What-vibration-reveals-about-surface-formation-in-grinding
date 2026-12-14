#!/usr/bin/env python3
"""Repeat TrajectoryCNN seeds using the trajectory-specific training script."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
# Single-threaded per tmux worker
torch.set_num_threads(1)
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"


def run_seed(model: str, config: str, seed: int, epochs: int, patience: int) -> dict:
    seed_out = METRICS_DIR / f"cv_results_{model}_{config}_seed{seed}.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train_trajectory_models.py"),
        "--model", model,
        "--config", config,
        "--seed", str(seed),
        "--epochs", str(epochs),
        "--patience", str(patience),
        "--pin-canonical-validation",
        "--output-suffix", f"_seed{seed}",
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    print(f"  seed {seed}: running ...", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        raise RuntimeError(f"seed {seed} failed:\n{result.stderr[-500:]}")
    with open(seed_out, "r") as f:
        data = json.load(f)
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="TrajectoryCNN")
    parser.add_argument("--config", type=str, default="vib_trajectory")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    all_folds = []
    seed_results = []
    for seed in seeds:
        data = run_seed(args.model, args.config, seed, args.epochs, args.patience)
        data["seed"] = seed
        seed_results.append(data)
        for fold in data["folds"]:
            all_folds.append({
                "model": args.model,
                "config": args.config,
                "seed": seed,
                "fold": fold["fold"],
                "test_condition": fold["test_condition"],
                "validation_condition": fold.get("validation_condition"),
                "mae": fold["mae"],
                "mse": fold["mse"],
                "r2": fold["r2"],
            })

    n_seeds = len(seeds)
    n_folds = len(seed_results[0]["folds"])
    seed_avg = []
    for f in range(n_folds):
        vals = [sr["folds"][f]["mae"] for sr in seed_results]
        seed_avg.append(float(np.mean(vals)))
    per_seed_means = [float(np.mean([f["mae"] for f in sr["folds"]])) for sr in seed_results]

    agg = {
        "model": args.model,
        "config": args.config,
        "n_seeds": n_seeds,
        "mean_mae_over_seed_averaged_folds": float(np.mean(seed_avg)),
        "std_mae_over_seed_averaged_folds": float(np.std(seed_avg)),
        "seed_means": per_seed_means,
    }

    seed_tag = "_".join(str(s) for s in seeds)
    tag = f"{args.model}_{args.config.replace('+', '_')}_seeds{seed_tag}"
    pd.DataFrame(all_folds).to_csv(TABLES_DIR / f"seed_repeat_per_seed_{tag}.csv", index=False)
    with open(METRICS_DIR / f"seed_repeat_{tag}.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"seed-averaged MAE: {agg['mean_mae_over_seed_averaged_folds']:.4f} ± {agg['std_mae_over_seed_averaged_folds']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
