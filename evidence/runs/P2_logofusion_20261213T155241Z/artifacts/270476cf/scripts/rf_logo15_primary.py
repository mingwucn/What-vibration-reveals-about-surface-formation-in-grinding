#!/usr/bin/env python3
"""Standard 15-condition outer LOGO fixed Random Forest primary model.

Experiment ID: rf-logo15-fixed-dbz-v1
Evidence Class: PRIMARY
Evidence Version: review-v4

Generates:
- reports/evidence/predictions/rf_logo15_fixed_dbz_predictions.csv
- reports/evidence/metrics/rf_logo15_fixed_dbz_fold_metrics.csv
- reports/evidence/tables/rf_logo15_fixed_dbz_summary.csv
- reports/evidence/tables/rf_logo15_fixed_dbz_split_manifest.csv
- reports/evidence/protocols/rf_logo15_fixed_dbz_protocol.json
- reports/evidence/.sentinels/rf_logo15_primary.done
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "intermediate" / "cached_specs"
EVIDENCE_DIR = ROOT / "reports" / "evidence"
PREDICTIONS_DIR = EVIDENCE_DIR / "predictions"
METRICS_DIR = EVIDENCE_DIR / "metrics"
TABLES_DIR = EVIDENCE_DIR / "tables"
PROTOCOLS_DIR = EVIDENCE_DIR / "protocols"
SENTINELS_DIR = EVIDENCE_DIR / ".sentinels"

EXPERIMENT_ID = "rf-logo15-fixed-dbz-v1"
EVIDENCE_CLASS = "PRIMARY"
EVIDENCE_VERSION = "review-v4"
REPRESENTATION = "AE-dB-z + Vib-dB-z"
SEED = 42


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        return out
    except Exception:
        return "unknown"


def main() -> int:
    SENTINELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)

    sentinel_done = SENTINELS_DIR / "rf_logo15_primary.done"
    sentinel_failed = SENTINELS_DIR / "rf_logo15_primary.failed"

    if sentinel_failed.exists():
        sentinel_failed.unlink()

    print(f"Starting {EXPERIMENT_ID} ({EVIDENCE_CLASS}, {EVIDENCE_VERSION})...")

    try:
        mean_path = CACHE_DIR / "mean_specs.npz"
        alt_path = CACHE_DIR / "alternative_reps.npz"

        mean_data = np.load(mean_path, allow_pickle=True)
        alt_data = np.load(alt_path, allow_pickle=True)

        ae_logspec = np.asarray(alt_data["ae_logspec"], dtype=np.float32)
        vib_logspec = np.asarray(alt_data["vib_logspec"], dtype=np.float32)
        targets = np.asarray(mean_data["targets"], dtype=np.float32)
        conditions = np.asarray(mean_data["condition_ids"], dtype=int)
        sample_ids = np.asarray(mean_data["sample_ids"], dtype=int)

        n_samples = len(targets)
        assert n_samples == 319, f"Expected 319 evaluation samples, got {n_samples}"

        # Flatten features (AE + Vibration)
        X = np.concatenate([ae_logspec.reshape(n_samples, -1), vib_logspec.reshape(n_samples, -1)], axis=1)
        y = targets

        unique_conditions = sorted(list(set(conditions)))
        assert len(unique_conditions) == 16, f"Expected 16 conditions, got {len(unique_conditions)}"

        prediction_rows = []
        fold_metrics = []
        split_manifest_rows = []

        for fold_idx, test_cond in enumerate(unique_conditions, start=1):
            test_mask = conditions == test_cond
            train_mask = conditions != test_cond

            train_conds = sorted(list(set(conditions[train_mask])))
            assert len(train_conds) == 15, f"Fold {fold_idx}: Expected 15 train conditions, got {len(train_conds)}"
            assert test_cond not in train_conds, f"Fold {fold_idx}: Leakage! Test {test_cond} in train"

            train_conds_str = ";".join(str(c) for c in train_conds)
            split_manifest_rows.append({
                "fold": fold_idx,
                "test_condition": test_cond,
                "training_conditions": train_conds_str,
            })

            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]
            sids_test = sample_ids[test_mask]

            rf = RandomForestRegressor(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=1,
                random_state=SEED,
                n_jobs=-1,
            )
            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_test)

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
            })

            for sid, yt, yp, ae, se in zip(sids_test, y_test, y_pred, abs_err, signed_err):
                sample_str = f"C{test_cond:02d}_S{sid:02d}"
                prediction_rows.append({
                    "experiment_id": EXPERIMENT_ID,
                    "fold": fold_idx,
                    "test_condition": test_cond,
                    "sample_id": sample_str,
                    "y_true": float(yt),
                    "y_pred": float(yp),
                    "absolute_error": float(ae),
                    "signed_error": float(se),
                    "seed": SEED,
                    "model": "RandomForestRegressor",
                    "representation": REPRESENTATION,
                })

            print(f"  Fold {fold_idx:02d}/16 (Condition {test_cond:02d}): test_n={test_mask.sum()}, MAE={fold_mae:.5f}")

        # Save predictions
        df_preds = pd.DataFrame(prediction_rows)
        preds_path = PREDICTIONS_DIR / "rf_logo15_fixed_dbz_predictions.csv"
        df_preds.to_csv(preds_path, index=False)
        print(f"Saved predictions: {preds_path}")

        # Save fold metrics
        df_metrics = pd.DataFrame(fold_metrics)
        metrics_path = METRICS_DIR / "rf_logo15_fixed_dbz_fold_metrics.csv"
        df_metrics.to_csv(metrics_path, index=False)
        print(f"Saved fold metrics: {metrics_path}")

        # Save split manifest
        df_split = pd.DataFrame(split_manifest_rows)
        split_path = TABLES_DIR / "rf_logo15_fixed_dbz_split_manifest.csv"
        df_split.to_csv(split_path, index=False)
        print(f"Saved split manifest: {split_path}")

        # Summary statistics across folds
        condition_maes = [m["fold_mae"] for m in fold_metrics]
        mean_mae = float(np.mean(condition_maes))
        median_mae = float(np.median(condition_maes))
        std_mae = float(np.std(condition_maes, ddof=1))
        min_mae = float(np.min(condition_maes))
        max_mae = float(np.max(condition_maes))
        max_cond = int(unique_conditions[int(np.argmax(condition_maes))])
        trimmed_mean = float(stats.trim_mean(condition_maes, 0.1))

        summary_rows = [{
            "experiment_id": EXPERIMENT_ID,
            "model": "RandomForestRegressor",
            "representation": REPRESENTATION,
            "n_conditions": 16,
            "n_samples": n_samples,
            "mean_mae": mean_mae,
            "median_condition_mae": median_mae,
            "std_condition_mae": std_mae,
            "min_condition_mae": min_mae,
            "max_condition_mae": max_mae,
            "max_condition": max_cond,
            "trimmed_mean_10": trimmed_mean,
        }]
        df_sum = pd.DataFrame(summary_rows)
        summary_path = TABLES_DIR / "rf_logo15_fixed_dbz_summary.csv"
        df_sum.to_csv(summary_path, index=False)
        print(f"Saved summary: {summary_path} (Mean MAE = {mean_mae:.5f})")

        # Save protocol JSON
        protocol = {
            "experiment_id": EXPERIMENT_ID,
            "evidence_class": EVIDENCE_CLASS,
            "evidence_version": EVIDENCE_VERSION,
            "git_commit": get_git_commit(),
            "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
            "model": "RandomForestRegressor",
            "representation": REPRESENTATION,
            "cache_files": [
                "data/intermediate/cached_specs/mean_specs.npz",
                "data/intermediate/cached_specs/alternative_reps.npz",
            ],
            "cache_sha256": {
                "ae_logspec": "33e9bade3f4b8eeb234e0b952a77f15eaacf024fc4b3446bd72b88547bbc05ed",
                "vib_logspec": "eaf5bd9e879ffe0d00ef9008093d248f6c02d3503a9d98f4f687110d936843ae",
            },
            "outer_split": "leave-one-condition-out",
            "n_outer_folds": 16,
            "n_training_conditions": 15,
            "n_validation_conditions": 0,
            "hyperparameters": {
                "n_estimators": 200,
                "max_depth": 8,
                "min_samples_leaf": 1,
                "random_state": SEED,
            },
            "random_seed": SEED,
            "software_environment": "conda env ai (python 3.11)",
            "script": "scripts/rf_logo15_primary.py",
            "role": "primary fixed",
        }
        protocol_path = PROTOCOLS_DIR / "rf_logo15_fixed_dbz_protocol.json"
        with open(protocol_path, "w", encoding="utf-8") as f:
            json.dump(protocol, f, indent=2)
        print(f"Saved protocol: {protocol_path}")

        # Write success sentinel
        with open(sentinel_done, "w", encoding="utf-8") as f:
            f.write(f"DONE: {EXPERIMENT_ID}\n")
        print(f"Sentinel written: {sentinel_done}")
        return 0

    except Exception as e:
        traceback.print_exc()
        with open(sentinel_failed, "w", encoding="utf-8") as f:
            f.write(f"FAILED: {EXPERIMENT_ID}\n{traceback.format_exc()}\n")
        print(f"Sentinel written: {sentinel_failed}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
