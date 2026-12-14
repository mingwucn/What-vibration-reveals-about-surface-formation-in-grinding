#!/usr/bin/env python3
"""Standard 15-condition outer LOGO modality and representation ablation suite.

Compares:
Modality:
- Vib-dB-z only (rf-logo15-modality-vib-v1)
- AE-dB-z only (rf-logo15-modality-ae-v1)
- AE-dB-z + Vib-dB-z (rf-logo15-fixed-dbz-v1)

Representation:
- AE-dB + Vib-dB (rf-logo15-repr-db-v1)
- AE-dB-z + Vib-dB-z (rf-logo15-fixed-dbz-v1)
- AE implemented-log-mel + Vib implemented-log-mel (rf-logo15-repr-logmel-v1)

Generates:
- reports/evidence/predictions/rf_logo15_modality_ablation_predictions.csv
- reports/evidence/tables/rf_logo15_modality_ablation.csv
- reports/evidence/protocols/rf_logo15_modality_protocol.json
- reports/evidence/.sentinels/rf_logo15_modality_ablation.done
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "intermediate" / "cached_specs"
EVIDENCE_DIR = ROOT / "reports" / "evidence"
PREDICTIONS_DIR = EVIDENCE_DIR / "predictions"
TABLES_DIR = EVIDENCE_DIR / "tables"
PROTOCOLS_DIR = EVIDENCE_DIR / "protocols"
SENTINELS_DIR = EVIDENCE_DIR / ".sentinels"

EVIDENCE_CLASS = "PRIMARY"
EVIDENCE_VERSION = "review-v4"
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
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)

    sentinel_done = SENTINELS_DIR / "rf_logo15_modality_ablation.done"
    sentinel_failed = SENTINELS_DIR / "rf_logo15_modality_ablation.failed"

    if sentinel_failed.exists():
        sentinel_failed.unlink()

    print("Starting 15-condition Modality & Representation Ablation...")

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

        ae_dbz = np.asarray(alt_data["ae_logspec"], dtype=np.float32).reshape(n_samples, -1)
        vib_dbz = np.asarray(alt_data["vib_logspec"], dtype=np.float32).reshape(n_samples, -1)
        fusion_dbz = np.concatenate([ae_dbz, vib_dbz], axis=1)

        ae_db = np.asarray(mean_data["ae_spec"], dtype=np.float32).reshape(n_samples, -1)
        vib_db = np.asarray(mean_data["vib_spec"], dtype=np.float32).reshape(n_samples, -1)
        fusion_db = np.concatenate([ae_db, vib_db], axis=1)

        ae_mel = np.asarray(alt_data["ae_mel"], dtype=np.float32).reshape(n_samples, -1)
        vib_mel = np.asarray(alt_data["vib_mel"], dtype=np.float32).reshape(n_samples, -1)
        fusion_mel = np.concatenate([ae_mel, vib_mel], axis=1)

        configs = [
            ("rf-logo15-modality-vib-v1", "Vib-dB-z", "modality", vib_dbz),
            ("rf-logo15-modality-ae-v1", "AE-dB-z", "modality", ae_dbz),
            ("rf-logo15-modality-fusion-v1", "AE-dB-z + Vib-dB-z", "modality", fusion_dbz),
            ("rf-logo15-repr-db-v1", "AE-dB + Vib-dB", "representation", fusion_db),
            ("rf-logo15-repr-logmel-v1", "AE implemented-log-mel + Vib implemented-log-mel", "representation", fusion_mel),
        ]

        unique_conditions = sorted(list(set(conditions)))
        all_prediction_rows = []
        summary_rows = []

        for exp_id, rep_label, sweep_type, X in configs:
            print(f"\nEvaluating {exp_id} ({rep_label})...")
            fold_maes = []

            for fold_idx, test_cond in enumerate(unique_conditions, start=1):
                test_mask = conditions == test_cond
                train_mask = conditions != test_cond

                X_train, y_train = X[train_mask], targets[train_mask]
                X_test, y_test = X[test_mask], targets[test_mask]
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
                fold_maes.append(fold_mae)

                for sid, yt, yp, ae, se in zip(sids_test, y_test, y_pred, abs_err, signed_err):
                    sample_str = f"C{test_cond:02d}_S{sid:02d}"
                    all_prediction_rows.append({
                        "experiment_id": exp_id,
                        "sweep_type": sweep_type,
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

            mean_mae = float(np.mean(fold_maes))
            median_mae = float(np.median(fold_maes))
            std_mae = float(np.std(fold_maes, ddof=1))
            min_mae = float(np.min(fold_maes))
            max_mae = float(np.max(fold_maes))
            max_cond = int(unique_conditions[int(np.argmax(fold_maes))])
            trimmed_mean = float(stats.trim_mean(fold_maes, 0.1))

            print(f"  Result: Mean MAE = {mean_mae:.5f}, Max Fold {max_cond:02d} = {max_mae:.5f}")

            summary_rows.append({
                "experiment_id": exp_id,
                "sweep_type": sweep_type,
                "model": "RandomForestRegressor",
                "representation": rep_label,
                "n_conditions": 16,
                "n_samples": n_samples,
                "mean_mae": mean_mae,
                "median_condition_mae": median_mae,
                "std_condition_mae": std_mae,
                "min_condition_mae": min_mae,
                "max_condition_mae": max_mae,
                "max_condition": max_cond,
                "trimmed_mean_10": trimmed_mean,
            })

            # Save individual protocol for each configuration
            proto = {
                "experiment_id": exp_id,
                "evidence_class": EVIDENCE_CLASS,
                "evidence_version": EVIDENCE_VERSION,
                "git_commit": git_commit,
                "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
                "model": "RandomForestRegressor",
                "representation": rep_label,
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
                "script": "scripts/rf_logo15_modality_ablation.py",
                "role": f"primary {sweep_type} ablation",
            }
            pfile = PROTOCOLS_DIR / f"{exp_id.replace('-', '_')}_protocol.json"
            with open(pfile, "w", encoding="utf-8") as f:
                json.dump(proto, f, indent=2)

        # Save all predictions
        df_preds = pd.DataFrame(all_prediction_rows)
        preds_path = PREDICTIONS_DIR / "rf_logo15_modality_ablation_predictions.csv"
        df_preds.to_csv(preds_path, index=False)
        print(f"\nSaved ablation predictions: {preds_path}")

        # Save summary table
        df_sum = pd.DataFrame(summary_rows)
        sum_path = TABLES_DIR / "rf_logo15_modality_ablation.csv"
        df_sum.to_csv(sum_path, index=False)
        print(f"Saved ablation summary table: {sum_path}")

        # Master protocol
        master_proto = {
            "experiment_id": "rf-logo15-modality-suite",
            "evidence_class": EVIDENCE_CLASS,
            "evidence_version": EVIDENCE_VERSION,
            "git_commit": git_commit,
            "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
            "model": "RandomForestRegressor",
            "representation": "multiple",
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
            "script": "scripts/rf_logo15_modality_ablation.py",
            "role": "modality and representation ablation suite",
        }
        master_proto_path = PROTOCOLS_DIR / "rf_logo15_modality_protocol.json"
        with open(master_proto_path, "w", encoding="utf-8") as f:
            json.dump(master_proto, f, indent=2)

        with open(sentinel_done, "w", encoding="utf-8") as f:
            f.write("DONE: rf_logo15_modality_ablation\n")
        print(f"Sentinel written: {sentinel_done}")
        return 0

    except Exception as e:
        traceback.print_exc()
        with open(sentinel_failed, "w", encoding="utf-8") as f:
            f.write(f"FAILED: rf_logo15_modality_ablation\n{traceback.format_exc()}\n")
        print(f"Sentinel written: {sentinel_failed}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
