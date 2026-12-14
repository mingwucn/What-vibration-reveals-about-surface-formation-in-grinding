#!/usr/bin/env python3
"""Out-of-fold TreeSHAP explainability for the 15-condition primary Random Forest.

Explains: rf-logo15-fixed-dbz-v1
Fitted on 15 training conditions per outer fold, explaining the held-out condition.

Outputs:
- reports/evidence/xai/rf_logo15_oof_shap_per_fold.csv
- reports/evidence/xai/rf_logo15_oof_shap_frequency_ae.csv
- reports/evidence/xai/rf_logo15_oof_shap_frequency_vibration.csv
- reports/evidence/xai/rf_logo15_oof_shap_band_mass.csv
- reports/evidence/xai/rf_logo15_oof_shap_protocol.json
"""
from __future__ import annotations

import json
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "intermediate" / "cached_specs"
OUT_DIR = ROOT / "reports" / "evidence" / "xai"
PROTOCOLS_DIR = ROOT / "reports" / "evidence" / "protocols"

PARENT_EXPERIMENT_ID = "rf-logo15-fixed-dbz-v1"
EVIDENCE_CLASS = "PRIMARY"
EVIDENCE_VERSION = "review-v4"

AE_SHAPE = (2, 300, 47)
VIB_SHAPE = (3, 257, 13)
AE_SR, AE_NFFT = 4_000_000.0, 598
VIB_SR, VIB_NFFT = 51_200.0, 512
SEED = 42


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
        return out
    except Exception:
        return "unknown"


def flatten(ae: np.ndarray, vib: np.ndarray) -> np.ndarray:
    return np.concatenate((ae.reshape(len(ae), -1), vib.reshape(len(vib), -1)), axis=1)


def frequency_profile(values: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Pool mean absolute SHAP over samples, channels, and STFT frames."""
    return np.abs(values.reshape(len(values), *shape)).mean(axis=(0, 1, 3))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PROTOCOLS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Running 15-condition OOF TreeSHAP for {PARENT_EXPERIMENT_ID}...")

    mean_path = CACHE_DIR / "mean_specs.npz"
    alt_path = CACHE_DIR / "alternative_reps.npz"

    mean_data = np.load(mean_path, allow_pickle=True)
    alt_data = np.load(alt_path, allow_pickle=True)

    ae = np.asarray(alt_data["ae_logspec"], dtype=np.float32)
    vib = np.asarray(alt_data["vib_logspec"], dtype=np.float32)
    y = np.asarray(mean_data["targets"], dtype=np.float32)
    conditions = np.asarray(mean_data["condition_ids"], dtype=int)
    X = flatten(ae, vib)
    ae_n = int(np.prod(AE_SHAPE))

    fold_profiles = []
    pooled_ae = np.zeros(AE_SHAPE[1], dtype=np.float64)
    pooled_vib = np.zeros(VIB_SHAPE[1], dtype=np.float64)
    balanced_ae = []
    balanced_vib = []
    weighted_n = 0

    unique_conditions = sorted(list(set(conditions)))

    for fold_idx, test_cond in enumerate(unique_conditions, start=1):
        train_mask = conditions != test_cond
        test_mask = conditions == test_cond

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=1,
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(X[train_mask], y[train_mask])
        pred = model.predict(X[test_mask])

        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        values = np.asarray(explainer.shap_values(X[test_mask], approximate=True))

        ae_prof = frequency_profile(values[:, :ae_n], AE_SHAPE)
        vib_prof = frequency_profile(values[:, ae_n:], VIB_SHAPE)
        n_test = int(test_mask.sum())

        pooled_ae += ae_prof * n_test
        pooled_vib += vib_prof * n_test
        balanced_ae.append(ae_prof / max(ae_prof.sum(), np.finfo(float).eps))
        balanced_vib.append(vib_prof / max(vib_prof.sum(), np.finfo(float).eps))
        weighted_n += n_test

        ae_bin = int(np.argmax(ae_prof))
        vib_bin = int(np.argmax(vib_prof))
        fold_mae = float(np.mean(np.abs(pred - y[test_mask])))

        fold_profiles.append({
            "fold": fold_idx,
            "test_condition": test_cond,
            "n_test": n_test,
            "fold_mae": fold_mae,
            "dominant_ae_bin": ae_bin,
            "dominant_ae_khz": float(ae_bin * AE_SR / AE_NFFT / 1e3),
            "dominant_vib_bin": vib_bin,
            "dominant_vib_khz": float(vib_bin * VIB_SR / VIB_NFFT / 1e3),
        })
        print(f"  Fold {fold_idx:02d}/16 (Condition {test_cond:02d}): MAE={fold_mae:.5f}, Vib peak={vib_bin * VIB_SR / VIB_NFFT / 1e3:.1f} kHz")

    pooled_ae /= weighted_n
    pooled_vib /= weighted_n
    balanced_ae_arr = np.asarray(balanced_ae)
    balanced_vib_arr = np.asarray(balanced_vib)

    # 1. Save fold summary
    df_folds = pd.DataFrame(fold_profiles)
    folds_path = OUT_DIR / "rf_logo15_oof_shap_per_fold.csv"
    df_folds.to_csv(folds_path, index=False)
    print(f"Saved fold profiles: {folds_path}")

    # 2. Save frequency profiles (AE and Vib)
    ae_freqs = np.arange(len(pooled_ae)) * AE_SR / AE_NFFT / 1e3
    vib_freqs = np.arange(len(pooled_vib)) * VIB_SR / VIB_NFFT / 1e3

    df_ae = pd.DataFrame({
        "frequency_khz": ae_freqs,
        "pooled_abs_shap": pooled_ae,
        "balanced_importance": balanced_ae_arr.mean(axis=0),
        "balanced_importance_no_c7": np.delete(balanced_ae_arr, 6, axis=0).mean(axis=0),
    })
    ae_path = OUT_DIR / "rf_logo15_oof_shap_frequency_ae.csv"
    df_ae.to_csv(ae_path, index=False)
    print(f"Saved AE frequency profile: {ae_path}")

    df_vib = pd.DataFrame({
        "frequency_khz": vib_freqs,
        "pooled_abs_shap": pooled_vib,
        "balanced_importance": balanced_vib_arr.mean(axis=0),
        "balanced_importance_no_c7": np.delete(balanced_vib_arr, 6, axis=0).mean(axis=0),
    })
    vib_path = OUT_DIR / "rf_logo15_oof_shap_frequency_vibration.csv"
    df_vib.to_csv(vib_path, index=False)
    print(f"Saved Vib frequency profile: {vib_path}")

    # 3. Calculate Band Mass (>15 kHz in vibration)
    vib_gt15_mask = vib_freqs > 15.0
    mass_pooled = float(pooled_vib[vib_gt15_mask].sum() / max(pooled_vib.sum(), 1e-12))
    mass_balanced = float(balanced_vib_arr.mean(axis=0)[vib_gt15_mask].sum())
    mass_balanced_no_c7 = float(np.delete(balanced_vib_arr, 6, axis=0).mean(axis=0)[vib_gt15_mask].sum())

    band_mass_rows = [
        {"metric": "vibration_mass_gt_15khz_pooled", "fraction": mass_pooled},
        {"metric": "vibration_mass_gt_15khz_balanced", "fraction": mass_balanced},
        {"metric": "vibration_mass_gt_15khz_balanced_no_condition7", "fraction": mass_balanced_no_c7},
    ]
    df_mass = pd.DataFrame(band_mass_rows)
    mass_path = OUT_DIR / "rf_logo15_oof_shap_band_mass.csv"
    df_mass.to_csv(mass_path, index=False)
    print(f"Saved band mass: {mass_path} (Condition-balanced >15 kHz = {mass_balanced * 100:.2f}%)")

    # 4. Save protocol
    git_commit = get_git_commit()
    protocol = {
        "experiment_id": "rf-logo15-oof-shap-v1",
        "parent_experiment_id": PARENT_EXPERIMENT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "evidence_version": EVIDENCE_VERSION,
        "git_commit": git_commit,
        "method": "TreeSHAP (tree_path_dependent, approximate=True)",
        "aggregation": "Out-of-fold leave-one-condition-out (15 training conditions per fold)",
        "n_outer_folds": 16,
        "n_training_conditions": 15,
        "n_samples": weighted_n,
        "role": "primary explainability",
    }
    prot_path = OUT_DIR / "rf_logo15_oof_shap_protocol.json"
    with open(prot_path, "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
    print(f"Saved XAI protocol: {prot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
