#!/usr/bin/env python3
"""
Generate per-sample OOB-calibrated RF intervals for the figure.
Matches the global OOB-scaled strategy in rf_condition_aware_conformal.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.data.dataset import (
    INTERMEDIATE_DIR,
    get_roughness_for_sample,
    load_surface_roughness,
)


def flatten_sample(ae: np.ndarray, vib: np.ndarray) -> np.ndarray:
    return np.concatenate([ae.reshape(-1), vib.reshape(-1)])


def oob_mean_std(model: RandomForestRegressor, X: np.ndarray):
    n_samples, n_est = X.shape[0], len(model.estimators_)
    all_preds = np.full((n_samples, n_est), np.nan, dtype=np.float32)
    for t, tree in enumerate(model.estimators_):
        in_bag = set(model.estimators_samples_[t])
        oob_idx = np.array([i for i in range(n_samples) if i not in in_bag])
        if len(oob_idx) == 0:
            continue
        all_preds[oob_idx, t] = tree.predict(X[oob_idx])
    return np.nanmean(all_preds, axis=1), np.nanstd(all_preds, axis=1)


def main():
    roughness = load_surface_roughness()
    alt_cache = np.load(INTERMEDIATE_DIR / "cached_specs" / "alternative_reps.npz", allow_pickle=True)
    mean_cache = np.load(INTERMEDIATE_DIR / "cached_specs" / "mean_specs.npz", allow_pickle=True)
    condition_ids = np.asarray(mean_cache["condition_ids"])
    sample_ids = np.asarray(mean_cache["sample_ids"])
    y = np.array(
        [get_roughness_for_sample(roughness, int(cid), int(sid)) for cid, sid in zip(condition_ids, sample_ids)],
        dtype=np.float32,
    )
    X = np.array(
        [flatten_sample(ae, vib) for ae, vib in zip(alt_cache["ae_logspec"], alt_cache["vib_logspec"])]
    )

    records = []
    for c in range(1, 17):
        train = condition_ids != c
        test = condition_ids == c
        X_train, X_test = X[train], X[test]
        y_train, y_test = y[train], y[test]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        model.fit(X_train_s, y_train)

        oob_mean, oob_std = oob_mean_std(model, X_train_s)
        abs_scaled = np.abs(y_train - oob_mean) / (oob_std + 1e-8)
        q = float(np.quantile(abs_scaled[np.isfinite(abs_scaled)], 0.95))

        y_pred = model.predict(X_test_s)
        sigma_test = np.array([tree.predict(X_test_s) for tree in model.estimators_]).std(axis=0)
        lower = y_pred - q * sigma_test
        upper = y_pred + q * sigma_test

        for i in range(len(y_test)):
            records.append({
                "condition_id": c,
                "y_true": y_test[i],
                "y_pred": y_pred[i],
                "lower": lower[i],
                "upper": upper[i],
                "interval_width": upper[i] - lower[i],
                "covered": (y_test[i] >= lower[i]) and (y_test[i] <= upper[i]),
            })

    df = pd.DataFrame(records)
    out = ROOT / "reports" / "evidence" / "tables" / "supp_rf_oob_intervals.csv"
    df.to_csv(out, index=False)
    print(f"Saved {out}")
    print(f"coverage={df['covered'].mean():.3f}, width={df['interval_width'].mean():.5f}")

    mean_cache.close()
    alt_cache.close()


if __name__ == "__main__":
    main()
