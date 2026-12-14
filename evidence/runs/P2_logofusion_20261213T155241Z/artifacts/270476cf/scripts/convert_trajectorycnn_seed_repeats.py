#!/usr/bin/env python3
"""Convert archived TrajectoryCNN per-seed CV results to the canonical seed-repeat schema.

The TrajectoryCNN seed-repeat runs (seeds 42-46) were archived as
``cv_results_TrajectoryCNN_vib_trajectory_seed{42..46}.json`` (training-pipeline
schema), which ``aggregate_seed_repeats.py`` never picks up because they do not
match the ``seed_repeat_*_seeds*.json`` glob. The aggregator therefore silently
fell back to a stale ``seed_repeat_merged.json`` entry whose fold-level MAEs
predate the archived runs. This script emits canonical per-seed files from the
archived runs and refreshes the TrajectoryCNN entry in ``seed_repeat_merged.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
SEEDS = [42, 43, 44, 45, 46]
MODEL = "TrajectoryCNN"
CONFIG = "vib_trajectory"


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def main() -> int:
    per_seed = []
    for seed in SEEDS:
        src = METRICS_DIR / f"cv_results_{MODEL}_{CONFIG}_seed{seed}.json"
        data = load_json(src)
        assert data["model_name"] == MODEL and data["config"] == CONFIG, src
        fold_maes = [float(f["mae"]) for f in data["folds"]]
        assert len(fold_maes) == 16, f"{src}: expected 16 folds"
        mean_mae = float(np.mean(fold_maes))
        std_mae = float(np.std(fold_maes, ddof=0))
        # Sanity: archived summary fields must match the fold-level values.
        assert abs(mean_mae - data["mae_mean"]) < 1e-9, f"{src}: mae_mean mismatch"
        record = {
            "model": MODEL,
            "config": CONFIG,
            "n_seeds": 1,
            "n_folds": 16,
            "mean_mae_over_seed_averaged_folds": mean_mae,
            "std_mae_over_seed_averaged_folds": std_mae,
            "mean_of_per_seed_means": mean_mae,
            "std_of_per_seed_means": 0.0,
            "seed_means": [mean_mae],
            "seed_stds": [std_mae],
            "seed_averaged_fold_maes": fold_maes,
        }
        out = METRICS_DIR / f"seed_repeat_{MODEL}_{CONFIG}_seeds{seed}.json"
        with open(out, "w") as f:
            json.dump(record, f, indent=2)
        print(f"Wrote {out}")
        per_seed.append(record)

    # Refresh the TrajectoryCNN entry in seed_repeat_merged.json.
    merged_path = METRICS_DIR / "seed_repeat_merged.json"
    merged = load_json(merged_path)
    seed_avg = [
        float(np.mean([rec["seed_averaged_fold_maes"][f] for rec in per_seed]))
        for f in range(16)
    ]
    refreshed = {
        "model": MODEL,
        "config": CONFIG,
        "n_seeds": len(per_seed),
        "mean_mae": float(np.mean(seed_avg)),
        "std_mae": float(np.std(seed_avg, ddof=0)),
        "seed_means": [rec["mean_mae_over_seed_averaged_folds"] for rec in per_seed],
        "seed_stds": [rec["std_mae_over_seed_averaged_folds"] for rec in per_seed],
        "seed_averaged_fold_maes": seed_avg,
    }
    replaced = False
    for i, entry in enumerate(merged):
        if entry.get("model") == MODEL and entry.get("config") == CONFIG:
            old_mean = entry["mean_mae"]
            merged[i] = refreshed
            replaced = True
            print(
                f"Refreshed merged entry: mean {old_mean:.6f} -> {refreshed['mean_mae']:.6f}"
            )
    if not replaced:
        merged.append(refreshed)
        print(f"Appended merged entry: mean {refreshed['mean_mae']:.6f}")
    with open(merged_path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"Updated {merged_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
