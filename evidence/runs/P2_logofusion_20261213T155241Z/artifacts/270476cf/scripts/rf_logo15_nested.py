#!/usr/bin/env python3
"""Standard 15-condition outer nested LOGO Random Forest models.

Inner loop: GroupKFold(5) on the 15 outer training conditions for hyperparameter selection.
Outer loop: LOGO (16 folds, 1 test condition, 15 train conditions).

Runs 3 representations:
1. AE-dB-z + Vib-dB-z (nested_logo15_dbz)
2. AE implemented-log-mel + Vib implemented-log-mel (nested_logo15_logmel)
3. AE-dB + Vib-dB (nested_logo15_db)

Generates:
- reports/evidence/predictions/nested_logo15_<rep>_predictions.csv
- reports/evidence/metrics/nested_logo15_<rep>_fold_metrics.csv
- reports/evidence/tables/nested_logo15_<rep>_summary.csv
- reports/evidence/tables/nested_logo15_<rep>_selections.csv
- reports/evidence/protocols/nested_logo15_<rep>_protocol.json
- reports/evidence/.sentinels/rf_logo15_nested.done
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "intermediate" / "cached_specs"
EVIDENCE_DIR = ROOT / "reports" / "evidence"
PREDICTIONS_DIR = EVIDENCE_DIR / "predictions"
METRICS_DIR = EVIDENCE_DIR / "metrics"
TABLES_DIR = EVIDENCE_DIR / "tables"
PROTOCOLS_DIR = EVIDENCE_DIR / "protocols"
SENTINELS_DIR = EVIDENCE_DIR / ".sentinels"

EVIDENCE_CLASS = "PRIMARY"
EVIDENCE_VERSION = "review-v4"
SEED = 42

HPARAM_GRID = [
    {"n_estimators": 100, "max_depth": None, "random_state": SEED, "n_jobs": -1},
    {"n_estimators": 200, "max_depth": None, "random_state": SEED, "n_jobs": -1},
    {"n_estimators": 100, "max_depth": 10, "random_state": SEED, "n_jobs": -1},
    {"n_estimators": 200, "max_depth": 8, "random_state": SEED, "n_jobs": -1},
]


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        return out
    except Exception:
        return "unknown"


def inner_cv_score(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_conditions: np.ndarray,
    hparams: Dict[str, Any],
    n_splits: int = 5,
) -> float:
    """Grouped 5-fold CV over the 15 outer training conditions."""
    gkf = GroupKFold(n_splits=n_splits)
    maes = []
    for inner_tr_idx, inner_val_idx in gkf.split(X_train, y_train, groups=train_conditions):
        model = RandomForestRegressor(**hparams)
        model.fit(X_train[inner_tr_idx], y_train[inner_tr_idx])
        pred_val = model.predict(X_train[inner_val_idx])
        mae = float(np.mean(np.abs(y_train[inner_val_idx] - pred_val)))
        maes.append(mae)
    return float(np.mean(maes))


def run_nested_for_representation(
    rep_key: str,
    rep_label: str,
    experiment_id: str,
    file_prefix: str,
    X: np.ndarray,
    y: np.ndarray,
    conditions: np.ndarray,
    sample_ids: np.ndarray,
    git_commit: str,
) -> None:
    print(f"\n--- Running Nested LOGO for {experiment_id} ({rep_label}) ---")
    unique_conditions = sorted(list(set(conditions)))
    assert len(unique_conditions) == 16, f"Expected 16 conditions, got {len(unique_conditions)}"

    prediction_rows = []
    fold_metrics = []
    selection_rows = []

    for fold_idx, test_cond in enumerate(unique_conditions, start=1):
        test_mask = conditions == test_cond
        train_mask = conditions != test_cond

        train_conds = conditions[train_mask]
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        sids_test = sample_ids[test_mask]

        # Inner hyperparameter search over 15 training conditions
        best_mae = float("inf")
        best_hparams = HPARAM_GRID[0]

        for hparams in HPARAM_GRID:
            score = inner_cv_score(X_train, y_train, train_conds, hparams, n_splits=5)
            if score < best_mae:
                best_mae = score
                best_hparams = hparams

        # Refit on all 15 outer-train conditions with best hyperparameters
        best_model = RandomForestRegressor(**best_hparams)
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)

        abs_err = np.abs(y_test - y_pred)
        signed_err = y_pred - y_test
        fold_mae = float(np.mean(abs_err))
        fold_rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))

        fold_metrics.append({
            "fold": fold_idx,
            "test_condition": test_cond,
            "n_test": int(test_mask.sum()),
            "n_train": int(train_mask.sum()),
            "fold_mae": fold_mae,
            "fold_rmse": fold_rmse,
            "best_hparams": json.dumps(best_hparams),
        })

        selection_rows.append({
            "fold": fold_idx,
            "test_condition": test_cond,
            "inner_val_mae": best_mae,
            "outer_test_mae": fold_mae,
            "best_hparams": json.dumps(best_hparams),
        })

        for sid, yt, yp, ae, se in zip(sids_test, y_test, y_pred, abs_err, signed_err):
            sample_str = f"C{test_cond:02d}_S{sid:02d}"
            prediction_rows.append({
                "experiment_id": experiment_id,
                "fold": fold_idx,
                "test_condition": test_cond,
                "sample_id": sample_str,
                "y_true": float(yt),
                "y_pred": float(yp),
                "absolute_error": float(ae),
                "signed_error": float(se),
                "seed": SEED,
                "model": "RandomForestRegressor",
                "representation": rep_label,
            })

        print(f"  Fold {fold_idx:02d}/16 (Condition {test_cond:02d}): inner_MAE={best_mae:.5f}, outer_MAE={fold_mae:.5f}, best={best_hparams}")

    # Save predictions
    df_preds = pd.DataFrame(prediction_rows)
    preds_path = PREDICTIONS_DIR / f"{file_prefix}_predictions.csv"
    df_preds.to_csv(preds_path, index=False)
    print(f"Saved predictions: {preds_path}")

    # Save fold metrics
    df_metrics = pd.DataFrame(fold_metrics)
    metrics_path = METRICS_DIR / f"{file_prefix}_fold_metrics.csv"
    df_metrics.to_csv(metrics_path, index=False)
    print(f"Saved metrics: {metrics_path}")

    # Save selections
    df_sel = pd.DataFrame(selection_rows)
    sel_path = TABLES_DIR / f"{file_prefix}_selections.csv"
    df_sel.to_csv(sel_path, index=False)
    print(f"Saved selections: {sel_path}")

    # Save summary
    condition_maes = [m["fold_mae"] for m in fold_metrics]
    mean_mae = float(np.mean(condition_maes))
    median_mae = float(np.median(condition_maes))
    std_mae = float(np.std(condition_maes, ddof=1))
    min_mae = float(np.min(condition_maes))
    max_mae = float(np.max(condition_maes))
    max_cond = int(unique_conditions[int(np.argmax(condition_maes))])
    trimmed_mean = float(stats.trim_mean(condition_maes, 0.1))

    summary_rows = [{
        "experiment_id": experiment_id,
        "model": "RandomForestRegressor",
        "representation": rep_label,
        "n_conditions": 16,
        "n_samples": len(y),
        "mean_mae": mean_mae,
        "median_condition_mae": median_mae,
        "std_condition_mae": std_mae,
        "min_condition_mae": min_mae,
        "max_condition_mae": max_mae,
        "max_condition": max_cond,
        "trimmed_mean_10": trimmed_mean,
    }]
    df_sum = pd.DataFrame(summary_rows)
    sum_path = TABLES_DIR / f"{file_prefix}_summary.csv"
    df_sum.to_csv(sum_path, index=False)
    print(f"Saved summary: {sum_path} (Mean MAE = {mean_mae:.5f})")

    # Save protocol
    protocol = {
        "experiment_id": experiment_id,
        "evidence_class": EVIDENCE_CLASS,
        "evidence_version": EVIDENCE_VERSION,
        "git_commit": git_commit,
        "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
        "model": "RandomForestRegressor",
        "representation": rep_label,
        "cache_files": [
            "data/intermediate/cached_specs/mean_specs.npz",
            "data/intermediate/cached_specs/alternative_reps.npz",
        ],
        "outer_split": "leave-one-condition-out",
        "n_outer_folds": 16,
        "n_training_conditions": 15,
        "n_validation_conditions": 0,
        "inner_split": "GroupKFold(5) on 15 training conditions",
        "hyperparameters": {
            "grid": HPARAM_GRID,
        },
        "random_seed": SEED,
        "software_environment": "conda env ai (python 3.11)",
        "script": "scripts/rf_logo15_nested.py",
        "role": "primary selected",
    }
    prot_path = PROTOCOLS_DIR / f"{file_prefix}_protocol.json"
    with open(prot_path, "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
    print(f"Saved protocol: {prot_path}")


def main() -> int:
    SENTINELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)

    sentinel_done = SENTINELS_DIR / "rf_logo15_nested.done"
    sentinel_failed = SENTINELS_DIR / "rf_logo15_nested.failed"

    if sentinel_failed.exists():
        sentinel_failed.unlink()

    print("Starting 15-Condition Nested LOGO RF suite...")

    try:
        git_commit = get_git_commit()
        mean_path = CACHE_DIR / "mean_specs.npz"
        alt_path = CACHE_DIR / "alternative_reps.npz"

        mean_data = np.load(mean_path, allow_pickle=True)
        alt_data = np.load(alt_path, allow_pickle=True)

        targets = np.asarray(mean_data["targets"], dtype=np.float32)
        conditions = np.asarray(mean_data["condition_ids"], dtype=int)
        sample_ids = np.asarray(mean_data["sample_ids"], dtype=int)
        n_samples = len(targets)

        # 1. AE-dB-z + Vib-dB-z
        ae_dbz = np.asarray(alt_data["ae_logspec"], dtype=np.float32)
        vib_dbz = np.asarray(alt_data["vib_logspec"], dtype=np.float32)
        X_dbz = np.concatenate([ae_dbz.reshape(n_samples, -1), vib_dbz.reshape(n_samples, -1)], axis=1)

        run_nested_for_representation(
            rep_key="dbz",
            rep_label="AE-dB-z + Vib-dB-z",
            experiment_id="rf-logo15-nested-dbz-v1",
            file_prefix="nested_logo15_dbz",
            X=X_dbz,
            y=targets,
            conditions=conditions,
            sample_ids=sample_ids,
            git_commit=git_commit,
        )

        # 2. AE implemented-log-mel + Vib implemented-log-mel
        ae_mel = np.asarray(alt_data["ae_mel"], dtype=np.float32)
        vib_mel = np.asarray(alt_data["vib_mel"], dtype=np.float32)
        X_mel = np.concatenate([ae_mel.reshape(n_samples, -1), vib_mel.reshape(n_samples, -1)], axis=1)

        run_nested_for_representation(
            rep_key="logmel",
            rep_label="AE implemented-log-mel + Vib implemented-log-mel",
            experiment_id="rf-logo15-nested-logmel-v1",
            file_prefix="nested_logo15_logmel",
            X=X_mel,
            y=targets,
            conditions=conditions,
            sample_ids=sample_ids,
            git_commit=git_commit,
        )

        # 3. AE-dB + Vib-dB
        ae_db = np.asarray(mean_data["ae_spec"], dtype=np.float32)
        vib_db = np.asarray(mean_data["vib_spec"], dtype=np.float32)
        X_db = np.concatenate([ae_db.reshape(n_samples, -1), vib_db.reshape(n_samples, -1)], axis=1)

        run_nested_for_representation(
            rep_key="db",
            rep_label="AE-dB + Vib-dB",
            experiment_id="rf-logo15-nested-db-v1",
            file_prefix="nested_logo15_db",
            X=X_db,
            y=targets,
            conditions=conditions,
            sample_ids=sample_ids,
            git_commit=git_commit,
        )

        with open(sentinel_done, "w", encoding="utf-8") as f:
            f.write("DONE: rf_logo15_nested\n")
        print(f"\nAll nested runs finished! Sentinel written: {sentinel_done}")
        return 0

    except Exception as e:
        traceback.print_exc()
        with open(sentinel_failed, "w", encoding="utf-8") as f:
            f.write(f"FAILED: rf_logo15_nested\n{traceback.format_exc()}\n")
        print(f"Sentinel written: {sentinel_failed}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
