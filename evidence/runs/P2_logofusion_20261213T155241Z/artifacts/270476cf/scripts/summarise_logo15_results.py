#!/usr/bin/env python3
"""Aggregate all 15-condition LOGO primary results into unified summary tables.

Produces:
1. reports/evidence/tables/primary_results_logo15.csv (Principal primary results)
2. reports/evidence/tables/evidence_hierarchy_comparison.csv (Cross-tier comparison)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "reports" / "evidence"
TABLES_DIR = EVIDENCE_DIR / "tables"
PREDICTIONS_DIR = EVIDENCE_DIR / "predictions"


def main() -> int:
    print("Summarising 15-condition LOGO results...")
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    primary_records: List[Dict[str, Any]] = []

    # 1. Primary Fixed RF
    fixed_sum_path = TABLES_DIR / "rf_logo15_fixed_dbz_summary.csv"
    if fixed_sum_path.exists():
        df_fixed = pd.read_csv(fixed_sum_path)
        for _, row in df_fixed.iterrows():
            primary_records.append({
                "experiment_id": row["experiment_id"],
                "model": row["model"],
                "representation": row["representation"],
                "protocol": "15-condition outer LOGO (fixed)",
                "mean_mae": float(row["mean_mae"]),
                "median_condition_mae": float(row["median_condition_mae"]),
                "std_condition_mae": float(row["std_condition_mae"]),
                "min_condition_mae": float(row["min_condition_mae"]),
                "max_condition_mae": float(row["max_condition_mae"]),
                "max_condition": int(row["max_condition"]),
                "trimmed_mean_10": float(row["trimmed_mean_10"]),
                "n_conditions": int(row["n_conditions"]),
                "n_samples": int(row["n_samples"]),
                "role": "primary fixed (headline)",
            })

    # 2. Nested RFs
    nested_configs = [
        ("nested_logo15_dbz_summary.csv", "AE-dB-z + Vib-dB-z", "primary nested selected"),
        ("nested_logo15_logmel_summary.csv", "AE implemented-log-mel + Vib implemented-log-mel", "representation comparison"),
        ("nested_logo15_db_summary.csv", "AE-dB + Vib-dB", "unstandardized comparison"),
    ]
    for filename, rep_label, role in nested_configs:
        n_path = TABLES_DIR / filename
        if n_path.exists():
            df_n = pd.read_csv(n_path)
            for _, row in df_n.iterrows():
                primary_records.append({
                    "experiment_id": row["experiment_id"],
                    "model": row["model"],
                    "representation": rep_label,
                    "protocol": "15-condition nested LOGO (inner CV on 15)",
                    "mean_mae": float(row["mean_mae"]),
                    "median_condition_mae": float(row["median_condition_mae"]),
                    "std_condition_mae": float(row["std_condition_mae"]),
                    "min_condition_mae": float(row["min_condition_mae"]),
                    "max_condition_mae": float(row["max_condition_mae"]),
                    "max_condition": int(row["max_condition"]),
                    "trimmed_mean_10": float(row["trimmed_mean_10"]),
                    "n_conditions": int(row["n_conditions"]),
                    "n_samples": int(row["n_samples"]),
                    "role": role,
                })

    # 3. Modality & Representation ablations
    mod_path = TABLES_DIR / "rf_logo15_modality_ablation.csv"
    if mod_path.exists():
        df_mod = pd.read_csv(mod_path)
        for _, row in df_mod.iterrows():
            primary_records.append({
                "experiment_id": row["experiment_id"],
                "model": row["model"],
                "representation": row["representation"],
                "protocol": f"15-condition outer LOGO ({row.get('sweep_type', 'ablation')})",
                "mean_mae": float(row["mean_mae"]),
                "median_condition_mae": float(row["median_condition_mae"]),
                "std_condition_mae": float(row["std_condition_mae"]),
                "min_condition_mae": float(row["min_condition_mae"]),
                "max_condition_mae": float(row["max_condition_mae"]),
                "max_condition": int(row["max_condition"]),
                "trimmed_mean_10": float(row["trimmed_mean_10"]),
                "n_conditions": int(row["n_conditions"]),
                "n_samples": int(row["n_samples"]),
                "role": f"{row.get('sweep_type', 'ablation')} ablation",
            })

    # Save master primary results table
    if primary_records:
        df_primary = pd.DataFrame(primary_records)
        prim_out = TABLES_DIR / "primary_results_logo15.csv"
        df_primary.to_csv(prim_out, index=False)
        print(f"Saved primary master table: {prim_out} ({len(df_primary)} rows)")

    # 4. Build Evidence Hierarchy Comparison
    hierarchy_rows: List[Dict[str, Any]] = []

    # Get primary values if available
    fixed_mae = "TBD"
    nested_dbz_mae = "TBD"
    nested_logmel_mae = "TBD"

    for r in primary_records:
        if r["experiment_id"] == "rf-logo15-fixed-dbz-v1":
            fixed_mae = f"{r['mean_mae']:.4f}"
        elif r["experiment_id"] == "rf-logo15-nested-dbz-v1":
            nested_dbz_mae = f"{r['mean_mae']:.4f}"
        elif r["experiment_id"] == "rf-logo15-nested-logmel-v1":
            nested_logmel_mae = f"{r['mean_mae']:.4f}"

    hierarchy_rows = [
        {
            "Evidence": "Primary",
            "Experiment": "RF fixed dB-z",
            "Train cond.": 15,
            "Mean MAE": fixed_mae,
            "Purpose": "headline reproducible primary result",
        },
        {
            "Evidence": "Primary",
            "Experiment": "RF nested dB-z",
            "Train cond.": 15,
            "Mean MAE": nested_dbz_mae,
            "Purpose": "hyperparameter tuning sensitivity",
        },
        {
            "Evidence": "Primary",
            "Experiment": "RF nested implemented log-mel",
            "Train cond.": 15,
            "Mean MAE": nested_logmel_mae,
            "Purpose": "representation sensitivity under nested tuning",
        },
        {
            "Evidence": "Matched-14",
            "Experiment": "RF fixed dB-z",
            "Train cond.": 14,
            "Mean MAE": "0.0210",
            "Purpose": "neural budget comparison",
        },
        {
            "Evidence": "Matched-14",
            "Experiment": "RF nested dB-z",
            "Train cond.": 14,
            "Mean MAE": "0.0207",
            "Purpose": "matched nested tuning comparison",
        },
        {
            "Evidence": "Historical",
            "Experiment": "RF dB-z (canonical)",
            "Train cond.": 14,
            "Mean MAE": "0.0200",
            "Purpose": "archived provenance benchmark",
        },
    ]

    df_hier = pd.DataFrame(hierarchy_rows)
    hier_out = TABLES_DIR / "evidence_hierarchy_comparison.csv"
    df_hier.to_csv(hier_out, index=False)
    print(f"Saved evidence hierarchy comparison: {hier_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
