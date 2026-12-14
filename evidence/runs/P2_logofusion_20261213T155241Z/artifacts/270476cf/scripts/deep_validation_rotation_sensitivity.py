#!/usr/bin/env python3
"""Quantify CNN sensitivity to the held-out validation condition in LOGO.

This intentionally fixes architecture and optimisation settings while changing
only the whole-condition validation assignment. It is a diagnostic of
early-stopping sensitivity, not a nested model-selection experiment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.extend([str(ROOT / "src"), str(ROOT / "scripts")])

from grinding_physic_fusion.models.architectures import model_factory  # noqa: E402
from train_and_evaluate import (  # noqa: E402
    InputPreparer,
    SimpleGrindingDataset,
    evaluate_model,
    scale_data_dict,
    select_batch_size,
    smart_load_data,
)
from tune_dl_logo import build_model_kwargs, train_pytorch_model_hparams  # noqa: E402


EXPERIMENTS = (("ResNetVibCNN", "vib_spec"), ("ResNetAECNN", "ae_spec"))
ROTATIONS = ("canonical_seed42", "cyclic_next")
TRAINING = {"lr": 1e-3, "weight_decay": 1e-4, "epochs": 100, "patience": 15}


def validation_condition(test_condition: int, rotation: str, groups: np.ndarray, rng: np.random.RandomState) -> int:
    conditions = np.unique(groups)
    remaining = conditions[conditions != test_condition]
    if rotation == "canonical_seed42":
        return int(rng.choice(remaining))
    if rotation == "cyclic_next":
        return int(conditions[(np.where(conditions == test_condition)[0][0] + 1) % len(conditions)])
    raise ValueError(rotation)


def run_one(model_name: str, config: str, rotation: str) -> list[dict[str, float | int | str]]:
    full = smart_load_data([model_name], [config])
    groups = np.asarray(full["condition_ids"], dtype=int)
    batch_size = select_batch_size(model_name)
    rng = np.random.RandomState(42)
    rows: list[dict[str, float | int | str]] = []

    for test_condition in np.unique(groups):
        val_condition = validation_condition(int(test_condition), rotation, groups, rng)
        train_idx = np.where((groups != test_condition) & (groups != val_condition))[0]
        val_idx = np.where(groups == val_condition)[0]
        test_idx = np.where(groups == test_condition)[0]
        scaled, target_scaler = scale_data_dict(full, train_idx, scale_specs=False, scale_target=False)
        train_ds = SimpleGrindingDataset(scaled, train_idx, config)
        val_ds = SimpleGrindingDataset(scaled, val_idx, config)
        test_ds = SimpleGrindingDataset(scaled, test_idx, config)
        train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)

        torch.manual_seed(42 + int(test_condition))
        model_kwargs = build_model_kwargs(model_name, config, {})
        model = model_factory(model_name, **model_kwargs)
        preparer = InputPreparer(model)
        val_mae, history = train_pytorch_model_hparams(
            model, train_loader, val_loader, preparer, torch.device("cpu"), **TRAINING
        )
        metrics = evaluate_model(model, test_loader, preparer, torch.device("cpu"), target_scaler)
        rows.append({
            "model": model_name,
            "config": config,
            "rotation": rotation,
            "test_condition": int(test_condition),
            "validation_condition": val_condition,
            "test_mae": float(metrics["mae"]),
            "validation_mae": float(val_mae),
            "selected_epochs": len(history["val_mae"]),
            **TRAINING,
        })
        print(f"{model_name} {rotation} test={test_condition:02d} val={val_condition:02d} MAE={metrics['mae']:.4f}", flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=[name for name, _ in EXPERIMENTS])
    args = parser.parse_args()
    selected = [(name, config) for name, config in EXPERIMENTS if name in args.models]
    rows: list[dict[str, float | int | str]] = []
    for model_name, config in selected:
        for rotation in ROTATIONS:
            rows.extend(run_one(model_name, config, rotation))
    folds = pd.DataFrame(rows)
    summary = folds.groupby(["model", "config", "rotation"], as_index=False).agg(
        mean_mae=("test_mae", "mean"),
        fold_sd=("test_mae", "std"),
        mean_selected_epochs=("selected_epochs", "mean"),
    )
    out = ROOT / "reports" / "evidence" / "tables"
    folds.to_csv(out / "deep_validation_rotation_sensitivity_folds.csv", index=False)
    summary.to_csv(out / "deep_validation_rotation_sensitivity.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
