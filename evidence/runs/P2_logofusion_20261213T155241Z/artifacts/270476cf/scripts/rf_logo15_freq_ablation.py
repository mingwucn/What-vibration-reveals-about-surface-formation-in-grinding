#!/usr/bin/env python3
"""Standard 15-condition outer LOGO frequency band ablation suite.

Evaluates:
1. Full dB-z recomputed from dB (rf-logo15-freq-full-v1)
2. Remove Vib >15 kHz before z-score (rf-logo15-freq-rm-gt15khz-v1)
3. Remove Vib 16-24 kHz before z-score (rf-logo15-freq-rm-16-24khz-v1)

Uses exact 15-condition outer LOGO (16 folds, 1 test condition, 15 train conditions).

Generates:
- reports/evidence/predictions/rf_logo15_freq_ablation_predictions.csv
- reports/evidence/metrics/rf_logo15_freq_ablation_fold_metrics.csv
- reports/evidence/tables/rf_logo15_freq_ablation.csv
- reports/evidence/protocols/rf_logo15_freq_ablation_protocol.json
- reports/evidence/.sentinels/rf_logo15_freq_ablation.done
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


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        return out
    except Exception:
        return "unknown"


def retained_zscore(x: np.ndarray, keep: np.ndarray) -> np.ndarray:
    retained = x[:, :, keep, :]
    mean = retained.mean(axis=(2, 3), keepdims=True)
    std = retained.std(axis=(2, 3), keepdims=True)
    return ((retained - mean) / np.maximum(std, 1e-8)).astype(np.float32)


def flatten(ae: np.ndarray, vib: np.ndarray) -> np.ndarray:
    return np.concatenate((ae.reshape(len(ae), -1), vib.reshape(len(vib), -1)), axis=1)


def paired_bootstrap_ci(values: np.ndarray, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(20_000, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> int:
    SENTINELS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)

    sentinel_done = SENTINELS_DIR / "rf_logo15_freq_ablation.done"
    sentinel_failed = SENTINELS_DIR / "rf_logo15_freq_ablation.failed"

    if sentinel_failed.exists():
        sentinel_failed.unlink()

    print("Starting 15-condition Frequency Band Ablation Suite...")

    try:
        git_commit = get_git_commit()
        mean_path = CACHE_DIR / "mean_specs.npz"
        mean_data = np.load(mean_path, allow_pickle=True)

        ae_db = np.asarray(mean_data["ae_spec"], dtype=np.float32)
        vib_db = np.asarray(mean_data["vib_spec"], dtype=np.float32)
        targets = np.asarray(mean_data["targets"], dtype=np.float32)
        conditions = np.asarray(mean_data["condition_ids"], dtype=int)
        sample_ids = np.asarray(mean_data["sample_ids"], dtype=int)
        n_samples = len(targets)

        ae_all = np.ones(ae_db.shape[2], bool)
        vib_all = np.ones(vib_db.shape[2], bool)
        vib_gt15 = np.arange(vib_db.shape[2]) <= 150
        vib_16_24 = ~((np.arange(vib_db.shape[2]) >= 160) & (np.arange(vib_db.shape[2]) <= 240))

        variants = [
            ("rf-logo15-freq-full-v1", "Full dB-z recomputed from dB", ae_all, vib_all),
            ("rf-logo15-freq-rm-gt15khz-v1", "Remove Vib >15 kHz before z-score", ae_all, vib_gt15),
            ("rf-logo15-freq-rm-16-24khz-v1", "Remove Vib 16-24 kHz before z-score", ae_all, vib_16_24),
        ]

        unique_conditions = sorted(list(set(conditions)))
        all_predictions = []
        all_fold_metrics = []
        variant_fold_maes: Dict[str, np.ndarray] = {}
        summary_rows = []

        for exp_id, var_name, ae_keep, vib_keep in variants:
            print(f"\nEvaluating variant: {exp_id} ({var_name})...")
            X = flatten(retained_zscore(ae_db, ae_keep), retained_zscore(vib_db, vib_keep))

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
                fold_rmse = float(np.sqrt(np.mean((y_test - y_pred) ** 2)))
                fold_maes.append(fold_mae)

                all_fold_metrics.append({
                    "experiment_id": exp_id,
                    "variant": var_name,
                    "fold": fold_idx,
                    "test_condition": test_cond,
                    "n_test": int(test_mask.sum()),
                    "n_train": int(train_mask.sum()),
                    "fold_mae": fold_mae,
                    "fold_rmse": fold_rmse,
                })

                for sid, yt, yp, ae, se in zip(sids_test, y_test, y_pred, abs_err, signed_err):
                    sample_str = f"C{test_cond:02d}_S{sid:02d}"
                    all_predictions.append({
                        "experiment_id": exp_id,
                        "variant": var_name,
                        "fold": fold_idx,
                        "test_condition": test_cond,
                        "sample_id": sample_str,
                        "y_true": float(yt),
                        "y_pred": float(yp),
                        "absolute_error": float(ae),
                        "signed_error": float(se),
                        "seed": SEED,
                        "model": "RandomForestRegressor",
                        "representation": "pre-norm band ablation",
                    })

            variant_fold_maes[exp_id] = np.asarray(fold_maes)
            mean_mae = float(np.mean(fold_maes))
            print(f"  {var_name}: Mean MAE = {mean_mae:.5f}")

        # Compute differences vs baseline
        baseline_maes = variant_fold_maes["rf-logo15-freq-full-v1"]
        for exp_id, var_name, _, _ in variants:
            maes = variant_fold_maes[exp_id]
            diff = maes - baseline_maes
            mean_diff = float(diff.mean())
            ci_low, ci_high = paired_bootstrap_ci(diff)
            mean_mae = float(np.mean(maes))
            std_mae = float(np.std(maes, ddof=1))
            max_mae = float(np.max(maes))
            max_cond = int(unique_conditions[int(np.argmax(maes))])
            trimmed_mean = float(stats.trim_mean(maes, 0.1))

            summary_rows.append({
                "experiment_id": exp_id,
                "variant": var_name,
                "model": "RandomForestRegressor",
                "outer_protocol": "15-condition LOGO",
                "n_conditions": 16,
                "n_samples": n_samples,
                "mean_mae": mean_mae,
                "std_condition_mae": std_mae,
                "max_condition_mae": max_mae,
                "max_condition": max_cond,
                "trimmed_mean_10": trimmed_mean,
                "mean_difference_vs_full": mean_diff,
                "ci95_diff_low": ci_low,
                "ci95_diff_high": ci_high,
            })

            # Save individual protocol JSON
            proto = {
                "experiment_id": exp_id,
                "evidence_class": EVIDENCE_CLASS,
                "evidence_version": EVIDENCE_VERSION,
                "git_commit": git_commit,
                "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
                "model": "RandomForestRegressor",
                "representation": f"AE-dB-z + Vib-dB-z ({var_name})",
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
                "script": "scripts/rf_logo15_freq_ablation.py",
                "role": "frequency band ablation",
            }
            pfile = PROTOCOLS_DIR / f"{exp_id.replace('-', '_')}_protocol.json"
            with open(pfile, "w", encoding="utf-8") as f:
                json.dump(proto, f, indent=2)

        # Save predictions
        df_preds = pd.DataFrame(all_predictions)
        preds_path = PREDICTIONS_DIR / "rf_logo15_freq_ablation_predictions.csv"
        df_preds.to_csv(preds_path, index=False)
        print(f"\nSaved freq ablation predictions: {preds_path}")

        # Save metrics
        df_metrics = pd.DataFrame(all_fold_metrics)
        metrics_path = METRICS_DIR / "rf_logo15_freq_ablation_fold_metrics.csv"
        df_metrics.to_csv(metrics_path, index=False)
        print(f"Saved freq ablation fold metrics: {metrics_path}")

        # Save summary
        df_sum = pd.DataFrame(summary_rows)
        sum_path = TABLES_DIR / "rf_logo15_freq_ablation.csv"
        df_sum.to_csv(sum_path, index=False)
        print(f"Saved freq ablation summary table: {sum_path}")

        # Master protocol
        master_proto = {
            "experiment_id": "rf-logo15-freq-suite",
            "evidence_class": EVIDENCE_CLASS,
            "evidence_version": EVIDENCE_VERSION,
            "git_commit": git_commit,
            "target_manifest_sha256": "bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4",
            "model": "RandomForestRegressor",
            "representation": "frequency-band-ablation",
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
            "script": "scripts/rf_logo15_freq_ablation.py",
            "role": "frequency band ablation suite",
        }
        master_proto_path = PROTOCOLS_DIR / "rf_logo15_freq_ablation_protocol.json"
        with open(master_proto_path, "w", encoding="utf-8") as f:
            json.dump(master_proto, f, indent=2)

        with open(sentinel_done, "w", encoding="utf-8") as f:
            f.write("DONE: rf_logo15_freq_ablation\n")
        print(f"Sentinel written: {sentinel_done}")
        return 0

    except Exception as e:
        traceback.print_exc()
        with open(sentinel_failed, "w", encoding="utf-8") as f:
            f.write(f"FAILED: rf_logo15_freq_ablation\n{traceback.format_exc()}\n")
        print(f"Sentinel written: {sentinel_failed}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
