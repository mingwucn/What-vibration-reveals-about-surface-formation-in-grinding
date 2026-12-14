#!/usr/bin/env python3
"""Rebuild the canonical TrajectoryCNN cv_results artifact from the canonical CSV.

The canonical-named file ``cv_results_TrajectoryCNN_vib_trajectory.json`` was
overwritten twice by seed-repeat runs (git commits a5e84a2, e54fe20) and ended
up byte-identical to the seed-43 repeat, while the historical canonical result
(0.0259 mean LOGO MAE, quoted in the manuscript benchmark table) survived only
inside ``reports/evidence/tables/full_results_logo_only.csv``. This script
reconstructs the canonical JSON from that CSV and records the reconstruction
in a ``provenance`` field. Per-fold predictions/targets of the historical run
were never archived; the CSV fold metrics are the best surviving record.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "reports" / "evidence" / "tables" / "full_results_logo_only.csv"
OUT = ROOT / "reports" / "evidence" / "metrics" / "cv_results_TrajectoryCNN_vib_trajectory.json"


def main() -> int:
    df = pd.read_csv(CSV)
    rows = df[(df["model"] == "TrajectoryCNN") & (df["config"] == "vib_trajectory")]
    if len(rows) != 1:
        raise SystemExit(f"Expected exactly 1 canonical TrajectoryCNN row, got {len(rows)}")
    row = rows.iloc[0]
    folds = ast.literal_eval(row["folds"])
    if len(folds) != 16:
        raise SystemExit(f"Expected 16 folds, got {len(folds)}")

    record = {
        "model_name": "TrajectoryCNN",
        "config": "vib_trajectory",
        # Summary statistics verbatim from the canonical CSV row (the values
        # quoted in the manuscript benchmark table: 0.0259 +/- 0.0565).
        "mae_mean": float(row["mae_mean"]),
        "mae_std": float(row["mae_std"]),
        "rmse_mean": float(np.mean([np.sqrt(f["mse"]) for f in folds])),
        "rmse_std": float(np.std([np.sqrt(f["mse"]) for f in folds], ddof=0)),
        "r2_mean": float(row["r2_mean"]),
        "r2_std": float(row["r2_std"]),
        "folds": folds,
        "provenance": (
            "Reconstructed from reports/evidence/tables/full_results_logo_only.csv "
            "(TrajectoryCNN/vib_trajectory row) by scripts/rebuild_trajectorycnn_canonical.py. "
            "The original canonical JSON was overwritten by seed-repeat runs "
            "(git commits a5e84a2, e54fe20) and had become a byte-identical copy of "
            "cv_results_TrajectoryCNN_vib_trajectory_seed43.json. Per-fold predictions "
            "and targets of the historical run were not archived; historical tuned "
            "checkpoints are unavailable, so this result is not reproduced under the "
            "current protocol (see the manuscript's post-selection caveat)."
        ),
    }
    with open(OUT, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Wrote {OUT} (mae_mean {record['mae_mean']:.6f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
