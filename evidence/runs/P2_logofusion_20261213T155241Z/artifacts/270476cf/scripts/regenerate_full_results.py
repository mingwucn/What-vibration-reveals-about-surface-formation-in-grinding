#!/usr/bin/env python3
"""
Regenerate reports/evidence/tables/full_results.csv from the authoritative
per-fold prediction CSVs in reports/evidence/predictions/.

This script recomputes all metrics directly from the hold-out predictions
produced by the grouped/LOGO CV training campaign. It is agnostic to the exact
CV strategy as long as per-fold prediction CSVs are present.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_DIR = ROOT / "reports" / "evidence" / "predictions"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"

VALID_TOKENS = [
    "ae_spec", "vib_spec", "ae_features", "vib_features", "physics", "pp", "all",
    "ae_mel", "vib_mel", "ae_logspec", "vib_logspec",
    "ae_wst", "vib_wst",
]

# Model names from src/grinding_physic_fusion/models/architectures.py
MODEL_NAMES = [
    "RandomForestModel", "XGBoostModel", "LightGBMModel",
    "RidgeRegressionModel", "ShallowMLPModel",
    "AECNN", "VibCNN",
    "PhysicsMLP", "ParamsMLP", "ResNetAECNN", "ResNetVibCNN", "ResNetFusion",
    "MultiscaleSpectrogramCNN", "ChannelAttentionCNN", "SelfSupervisedPretrainedCNN",
    "TabNetRegressor", "LSTMPhysicsModel", "TCNPhysicsModel", "FusionModel",
    "FeatureOnlyModel", "CrossModalTransformer", "PhysicsInformedFusionNet",
    "GatedMultimodalFusionNet", "MultiHeadSelfAttention", "TransformerEncoderFusion",
    "CrossAttentionFusionV1", "SqueezeExcitationFusionV1", "AttentionMLP",
    "ModalityGatedTransformer", "SpectrogramViT", "PhysicsGuidedAttentionNet",
    "HierarchicalFusionNet", "DynamicWeightedFusion", "MultiHeadAttentionFusion",
    "CrossAttentionFusion", "SqueezeExcitationFusion", "BilinearFusionNetwork",
    "GraphNeuralNetworkFusion", "HierarchicalAttentionNetwork",
    "PhysicsGuidedAttentionNetwork", "TabTransformerRegressor",
]


def parse_config_from_stem(stem: str, model_name: str) -> str:
    """Recover the '+'-separated config from an underscore-delimited filename stem."""
    prefix = f"{model_name}_"
    if not stem.startswith(prefix):
        raise ValueError(f"Stem '{stem}' does not start with model '{model_name}'")
    suffix = stem[len(prefix) :]
    if suffix == "all":
        return "all"

    parts = suffix.split("_")
    tokens: list[str] = []
    i = 0
    while i < len(parts):
        # Prefer two-part tokens (e.g., ae_spec, vib_features)
        if i + 1 < len(parts):
            candidate = f"{parts[i]}_{parts[i+1]}"
            if candidate in VALID_TOKENS:
                tokens.append(candidate)
                i += 2
                continue
        if parts[i] in VALID_TOKENS:
            tokens.append(parts[i])
            i += 1
        else:
            raise ValueError(f"Cannot parse config from suffix '{suffix}' (unknown token '{parts[i]}')")
    return "+".join(tokens)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(np.mean(np.abs(y_pred - y_true)))
    mse = float(np.mean((y_pred - y_true) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"mae": mae, "mse": mse, "r2": r2}


def main() -> None:
    if not PREDICTIONS_DIR.exists():
        raise FileNotFoundError(f"Predictions directory not found: {PREDICTIONS_DIR}")

    records: dict[tuple[str, str], dict] = {}
    fold_repeat_re = re.compile(r"_fold(?P<fold>\d+)_repeat(?P<repeat>\d+)\.csv$")

    for csv_path in sorted(PREDICTIONS_DIR.glob("*.csv")):
        m = fold_repeat_re.search(csv_path.name)
        if not m:
            continue
        fold_str = f"fold{m.group('fold')}"
        repeat_str = f"repeat{m.group('repeat')}"
        # Strip trailing _foldN_repeatM.csv to get model_config
        stem = csv_path.name[: -len(f"_{fold_str}_{repeat_str}.csv")]
        # Identify model prefix
        model_name = None
        for name in sorted(MODEL_NAMES, key=lambda n: -len(n)):
            if stem.startswith(name + "_") or stem == name:
                model_name = name
                break
        if model_name is None:
            raise ValueError(f"Cannot identify model in filename: {csv_path.name}")
        config = parse_config_from_stem(stem, model_name)

        df = pd.read_csv(csv_path)
        y_true = df["y_true"].to_numpy(dtype=float)
        y_pred = df["y_pred"].to_numpy(dtype=float)
        metrics = compute_metrics(y_true, y_pred)
        fold_record = {
            "mae": metrics["mae"],
            "mse": metrics["mse"],
            "r2": metrics["r2"],
            "fold": int(fold_str.replace("fold", "")),
            "repeat": int(repeat_str.replace("repeat", "")),
        }

        key = (model_name, config)
        if key not in records:
            records[key] = {
                "model": model_name,
                "config": config,
                "folds": [],
            }
        records[key]["folds"].append(fold_record)

    # Also ingest cv_results JSON files (covers models that save only JSONs)
    for json_path in sorted(METRICS_DIR.glob("cv_results_*.json")):
        with open(json_path) as f:
            cv_data = json.load(f)
        model_name = cv_data.get("model_name", "")
        config = cv_data.get("config", "")
        if not model_name or not config:
            continue
        key = (model_name, config)
        # Skip if we already have predictions for this model/config
        if key in records and records[key]["folds"]:
            continue
        fold_records = cv_data.get("fold_records", cv_data.get("folds", []))
        if not fold_records:
            continue
        records[key] = {
            "model": model_name,
            "config": config,
            "folds": [
                {
                    "mae": float(fr.get("mae", 0.0)),
                    "mse": float(fr.get("mse", 0.0)),
                    "r2": float(fr.get("r2", 0.0)),
                    "fold": int(fr.get("fold", 0)),
                    "repeat": int(fr.get("repeat", 0)),
                }
                for fr in fold_records
            ],
        }

    # Aggregate
    rows = []
    for (model, config), rec in records.items():
        folds = rec["folds"]
        folds.sort(key=lambda f: (f["repeat"], f["fold"]))
        maes = [f["mae"] for f in folds]
        mses = [f["mse"] for f in folds]
        r2s = [f["r2"] for f in folds]
        rows.append({
            "model": model,
            "config": config,
            "mae_mean": float(np.mean(maes)),
            "mae_std": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
            "mse_mean": float(np.mean(mses)),
            "mse_std": float(np.std(mses, ddof=1)) if len(mses) > 1 else 0.0,
            "r2_mean": float(np.mean(r2s)),
            "r2_std": float(np.std(r2s, ddof=1)) if len(r2s) > 1 else 0.0,
            "n_folds": len(folds),
            "n_params": np.nan,
            "n_folds_completed": len(folds),
            "folds": str(folds),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["mae_mean", "mse_mean"]).reset_index(drop=True)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLES_DIR / "full_results.csv"
    df.to_csv(out_path, index=False)
    print(f"Regenerated {out_path} with {len(df)} rows from {sum(len(r['folds']) for r in records.values())} fold predictions.")

    # Also write a summary JSON compatible with the CV reporting contract
    summary = {
        "schema_version": 1,
        "record_type": "CrossValidationSummary",
        "record_id": "CVSUMMARY-ACADEMIC-0001",
        "results": [
            {
                "model_name": r["model"],
                "model_key": r["model"],
                "config": r["config"],
                "mae_mean": r["mae_mean"],
                "mae_std": r["mae_std"],
                "mse_mean": r["mse_mean"],
                "mse_std": r["mse_std"],
                "r2_mean": r["r2_mean"],
                "r2_std": r["r2_std"],
                "n_folds": r["n_folds"],
            }
            for r in rows
        ],
        "best_model_by_mae": f"{df.iloc[0]['model']} / {df.iloc[0]['config']}",
        "metric_units": {"mae": "micrometer", "mse": "micrometer^2", "r2": "unitless"},
    }
    summary_path = METRICS_DIR / "cv_results_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote summary JSON to {summary_path}")


if __name__ == "__main__":
    import json
    main()
