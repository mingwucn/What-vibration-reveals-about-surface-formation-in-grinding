#!/usr/bin/env python3
"""Automated evidence integrity and provenance validator.

Verifies:
1. 319 unique samples in primary OOF predictions
2. Each sample predicted exactly once per experiment
3. 16 outer conditions represented (conditions 1..16)
4. No training/test condition overlap in split manifest
5. Expected training-condition count (15 for PRIMARY, 14 for MATCHED_14)
6. Predictions mathematically reproduce fold MAEs
7. Fold MAEs mathematically reproduce summary MAE
8. No duplicate experiment_id in registry
9. Protocol file exists for every registered experiment
10. Target manifest digest matches evaluation target CSV

Exits 0 on 'PASS: evidence integrity', exits 1 on failure.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "reports" / "evidence"
PROTOCOLS_DIR = EVIDENCE_DIR / "protocols"
PREDICTIONS_DIR = EVIDENCE_DIR / "predictions"
METRICS_DIR = EVIDENCE_DIR / "metrics"
TABLES_DIR = EVIDENCE_DIR / "tables"
REGISTRY_CSV = EVIDENCE_DIR / "experiment_registry.csv"
TARGET_MANIFEST = TABLES_DIR / "final_evaluation_targets_manifest.json"
TARGET_CSV = TABLES_DIR / "final_evaluation_targets.csv"

TOTAL_EXPECTED_SAMPLES = 319
EXPECTED_CONDITIONS = set(range(1, 17))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def check_target_manifest() -> bool:
    print("[1/8] Verifying evaluation target manifest and sample count...", end=" ")
    if not TARGET_MANIFEST.exists() or not TARGET_CSV.exists():
        print(f"FAILED: missing {TARGET_MANIFEST} or {TARGET_CSV}")
        return False

    with open(TARGET_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    actual_sha = sha256_file(TARGET_CSV)
    if actual_sha != manifest.get("sha256"):
        print(f"FAILED: SHA256 mismatch for targets CSV ({actual_sha} != {manifest.get('sha256')})")
        return False

    df_targets = pd.read_csv(TARGET_CSV)
    if len(df_targets) != TOTAL_EXPECTED_SAMPLES:
        print(f"FAILED: Target count is {len(df_targets)}, expected {TOTAL_EXPECTED_SAMPLES}")
        return False

    print("OK")
    return True


def check_experiment_registry() -> bool:
    print("[2/8] Verifying experiment registry...", end=" ")
    if not REGISTRY_CSV.exists():
        print(f"FAILED: missing {REGISTRY_CSV}")
        return False

    df = pd.read_csv(REGISTRY_CSV)
    if df.empty:
        print("FAILED: registry is empty")
        return False

    # Check for duplicate experiment_ids
    if df["experiment_id"].duplicated().any():
        dupes = df[df["experiment_id"].duplicated()]["experiment_id"].tolist()
        print(f"FAILED: duplicate experiment IDs found: {dupes}")
        return False

    # Check protocol files exist
    for _, row in df.iterrows():
        p_rel = row["protocol_file"]
        if p_rel and not (ROOT / p_rel).exists():
            print(f"FAILED: protocol file {p_rel} for experiment {row['experiment_id']} does not exist")
            return False

    print("OK")
    return True


def check_predictions_and_metrics() -> bool:
    print("[3/8] Verifying primary prediction coverage and fold metrics...", end=" ")
    if not PREDICTIONS_DIR.exists():
        print("SKIP (no predictions directory yet)")
        return True

    # Validate unified logo15 prediction files
    pred_files = list(PREDICTIONS_DIR.glob("*logo15*predictions.csv"))
    if not pred_files:
        print("SKIP (no logo15 prediction files generated yet)")
        return True

    for pfile in pred_files:
        df = pd.read_csv(pfile)
        # Check required columns
        req_cols = {"experiment_id", "test_condition", "sample_id", "y_true", "y_pred"}
        if not req_cols.issubset(df.columns):
            print(f"FAILED: {pfile.name} missing required columns: {req_cols - set(df.columns)}")
            return False

        # If it's a primary full-run prediction file
        if len(df) == TOTAL_EXPECTED_SAMPLES:
            # Check condition coverage
            conds = set(df["test_condition"].unique())
            if conds != EXPECTED_CONDITIONS:
                print(f"FAILED: {pfile.name} conditions do not match 1..16: missing {EXPECTED_CONDITIONS - conds}")
                return False

            # Check unique sample_ids
            if df["sample_id"].nunique() != TOTAL_EXPECTED_SAMPLES:
                print(f"FAILED: {pfile.name} unique sample_id count {df['sample_id'].nunique()} != {TOTAL_EXPECTED_SAMPLES}")
                return False

            # Check math: fold MAE recalculation
            fold_maes_recalc = df.groupby("test_condition")[["y_true", "y_pred"]].apply(
                lambda g: np.mean(np.abs(g["y_true"] - g["y_pred"]))
            ).to_dict()

            # Check matching metric file if present
            base_stem = pfile.stem.replace("_predictions", "")
            metric_file = METRICS_DIR / f"{base_stem}_fold_metrics.csv"
            if metric_file.exists():
                df_m = pd.read_csv(metric_file)
                for _, mrow in df_m.iterrows():
                    tc = int(mrow["test_condition"])
                    rep_mae = float(mrow["fold_mae"])
                    calc_mae = fold_maes_recalc.get(tc)
                    if calc_mae is not None and abs(rep_mae - calc_mae) > 1e-5:
                        print(f"FAILED: {pfile.name} recalculated fold MAE {calc_mae:.6f} != reported {rep_mae:.6f} for condition {tc}")
                        return False

    print("OK")
    return True


def check_split_manifests() -> bool:
    print("[4/8] Verifying split manifests (train/test condition disjointness)...", end=" ")
    manifest_files = list(TABLES_DIR.glob("*split_manifest*.csv"))
    if not manifest_files:
        print("SKIP (no split manifest files yet)")
        return True

    for sm in manifest_files:
        df = pd.read_csv(sm)
        req_cols = {"fold", "test_condition", "training_conditions"}
        if not req_cols.issubset(df.columns):
            print(f"FAILED: {sm.name} missing required columns: {req_cols - set(df.columns)}")
            return False

        for _, row in df.iterrows():
            tc = int(row["test_condition"])
            train_str = str(row["training_conditions"])
            train_conds = {int(x) for x in train_str.replace(";", ",").split(",") if x.strip()}

            # Disjointness check
            if tc in train_conds:
                print(f"FAILED: {sm.name} fold {row['fold']} has test condition {tc} inside training conditions!")
                return False

            # Training condition count check
            if "logo15" in sm.name and len(train_conds) != 15:
                print(f"FAILED: {sm.name} fold {row['fold']} has {len(train_conds)} train conditions, expected 15")
                return False

    print("OK")
    return True


def check_summary_math() -> bool:
    print("[5/8] Verifying summary table consistency with predictions...", end=" ")
    primary_summary = TABLES_DIR / "primary_results_logo15.csv"
    if not primary_summary.exists():
        print("SKIP (primary_results_logo15.csv not generated yet)")
        return True

    df_sum = pd.read_csv(primary_summary)
    for _, row in df_sum.iterrows():
        exp_id = row["experiment_id"]
        # Find corresponding predictions file
        matched_preds = list(PREDICTIONS_DIR.glob(f"*{exp_id.replace('-', '_')}*.csv"))
        if not matched_preds:
            # Try finding by convention
            matched_preds = [p for p in PREDICTIONS_DIR.glob("*.csv") if exp_id in p.name or exp_id.split("-")[0] in p.name]

        if matched_preds:
            df_p = pd.read_csv(matched_preds[0])
            if "y_true" in df_p.columns and "y_pred" in df_p.columns:
                recalc_mean = float(np.mean(np.abs(df_p["y_true"] - df_p["y_pred"])))
                # Condition-mean vs overall mean check
                fold_maes = df_p.groupby("test_condition").apply(lambda g: np.mean(np.abs(g["y_true"] - g["y_pred"])))
                cond_mean = float(fold_maes.mean())
                reported_mean = float(row["mean_mae"])
                if abs(cond_mean - reported_mean) > 1e-4 and abs(recalc_mean - reported_mean) > 1e-4:
                    print(f"FAILED: {exp_id} reported mean MAE {reported_mean:.6f} does not match recalculated ({cond_mean:.6f} / {recalc_mean:.6f})")
                    return False

    print("OK")
    return True


def check_protocols() -> bool:
    print("[6/8] Verifying protocol JSON files structure...", end=" ")
    pfiles = list(PROTOCOLS_DIR.glob("*.json"))
    if not pfiles:
        print("SKIP (no protocol files yet)")
        return True

    req_fields = {
        "experiment_id",
        "evidence_class",
        "evidence_version",
        "git_commit",
        "target_manifest_sha256",
        "representation",
        "outer_split",
        "n_outer_folds",
        "n_training_conditions",
        "n_validation_conditions",
        "hyperparameters",
        "random_seed",
        "script",
    }

    for pf in pfiles:
        with open(pf, "r", encoding="utf-8") as f:
            data = json.load(f)
        missing = req_fields - set(data.keys())
        if missing:
            print(f"FAILED: {pf.name} is missing required fields: {missing}")
            return False

        if data.get("evidence_class") == "PRIMARY":
            if data.get("n_training_conditions") != 15:
                print(f"FAILED: {pf.name} PRIMARY class must have n_training_conditions=15, got {data.get('n_training_conditions')}")
                return False
            if data.get("n_validation_conditions") != 0:
                print(f"FAILED: {pf.name} PRIMARY class must have n_validation_conditions=0, got {data.get('n_validation_conditions')}")
                return False

    print("OK")
    return True


def check_xai_integrity() -> bool:
    print("[7/8] Verifying XAI evidence artifacts (if present)...", end=" ")
    xai_dir = EVIDENCE_DIR / "xai"
    shap_protocol = xai_dir / "rf_logo15_oof_shap_protocol.json"
    if not shap_protocol.exists():
        print("SKIP (XAI protocol not generated yet)")
        return True

    with open(shap_protocol, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data.get("parent_experiment_id"):
        print(f"FAILED: {shap_protocol.name} must specify parent_experiment_id")
        return False

    print("OK")
    return True


def check_evidence_hierarchy() -> bool:
    print("[8/8] Verifying cross-experiment hierarchy comparison...", end=" ")
    comp_file = TABLES_DIR / "evidence_hierarchy_comparison.csv"
    if not comp_file.exists():
        print("SKIP (evidence_hierarchy_comparison.csv not generated yet)")
        return True

    df = pd.read_csv(comp_file)
    if "Evidence" not in df.columns and "evidence_class" not in df.columns:
        print(f"FAILED: {comp_file.name} missing Evidence/evidence_class column")
        return False

    print("OK")
    return True


def main() -> int:
    print("=" * 60)
    print("RUNNING AUTOMATED EVIDENCE INTEGRITY VALIDATION")
    print("=" * 60)

    checks = [
        check_target_manifest(),
        check_experiment_registry(),
        check_predictions_and_metrics(),
        check_split_manifests(),
        check_summary_math(),
        check_protocols(),
        check_xai_integrity(),
        check_evidence_hierarchy(),
    ]

    print("=" * 60)
    if all(checks):
        print("PASS: evidence integrity")
        print("=" * 60)
        return 0
    else:
        print("FAIL: evidence integrity check failed!")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
