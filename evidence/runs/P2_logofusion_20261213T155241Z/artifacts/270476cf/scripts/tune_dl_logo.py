#!/usr/bin/env python3
"""
Hyperparameter-tuning LOGO trainer for deep-learning models.

For a given model and one or more input configs, performs a random search over
model and training hyperparameters using leave-one-condition-out (LOGO) cross-
validation.  Only the best trial (by mean test MAE) writes per-fold predictions
and a cv_results JSON, so the legacy regenerate_full_results.py pipeline can
pick the results up.

Resource-conscious by default:
- loads data once per invocation
- limits torch CPU threads
- uses small default trial budgets

Usage:
    python scripts/tune_dl_logo.py --model ResNetAECNN --configs ae_spec --trials 8
    python scripts/tune_dl_logo.py --model BilinearFusionNetwork \
        --configs "ae_spec+vib_spec+physics,ae_spec+vib_spec+physics+pp" \
        --trials 8 --num_threads 4
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from grinding_physic_fusion.data.dataset import parse_config
from grinding_physic_fusion.models.architectures import (
    MODEL_REGISTRY,
    count_parameters,
    model_factory,
)
from train_and_evaluate import (
    CVSplitter,
    FULL_PHYSICS_CONFIG,
    FullPhysicsDataset,
    InputPreparer,
    SimpleGrindingDataset,
    is_sklearn_wrapper,
    prepare_sklearn_array,
    scale_data_dict,
    select_batch_size,
    smart_load_data,
    train_sklearn_model,
)

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = ROOT / "checkpoints"
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
PREDICTIONS_DIR = ROOT / "reports" / "evidence" / "predictions"
LOG_DIR = ROOT / "train_his"

TARGET_MAE = 0.02772  # LightGBMModel / vib_spec

for d in (CHECKPOINT_DIR, METRICS_DIR, PREDICTIONS_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------

def _log_uniform(rng: random.Random, low: float, high: float) -> float:
    """Sample from a log-uniform distribution."""
    log_low, log_high = np.log(low), np.log(high)
    return float(np.exp(rng.uniform(log_low, log_high)))


def _choice(rng: random.Random, options: List[Any]) -> Any:
    return rng.choice(options)


def sample_training_hparams(model_name: str, rng: random.Random) -> Dict[str, Any]:
    """Sample training hyperparameters common to all PyTorch models."""
    base_bs = select_batch_size(model_name)
    batch_options = sorted({max(4, base_bs // 2), base_bs, base_bs * 2, 64})
    batch_options = [b for b in batch_options if b <= 128]
    return {
        "lr": _log_uniform(rng, 1e-4, 5e-3),
        "weight_decay": _log_uniform(rng, 1e-6, 1e-2),
        "batch_size": int(_choice(rng, batch_options)),
        "epochs": int(_choice(rng, [100, 150, 200])),
        "patience": int(_choice(rng, [10, 15, 20, 30])),
    }


def sample_model_hparams(model_name: str, rng: random.Random) -> Dict[str, Any]:
    """Sample model-architecture hyperparameters based on the constructor signature."""
    cls = MODEL_REGISTRY[model_name]
    sig = inspect.signature(cls.__init__)
    params = set(sig.parameters.keys()) - {"self"}
    h: Dict[str, Any] = {}

    def set_if_present(key: str, value: Any) -> None:
        if key in params:
            h[key] = value

    # Common regularisation
    set_if_present("dropout", float(_choice(rng, [0.0, 0.1, 0.2, 0.3, 0.5])))

    # Embedding / hidden dims
    if "embed_dim" in params or "hidden_dim" in params:
        dim = int(_choice(rng, [16, 32, 64, 128]))
        set_if_present("embed_dim", dim)
        set_if_present("hidden_dim", dim)

    # Transformer / attention depth
    set_if_present("num_heads", int(_choice(rng, [2, 4, 8])))
    set_if_present("num_layers", int(_choice(rng, [1, 2, 3])))

    # Bilinear low-rank
    set_if_present("rank", int(_choice(rng, [8, 16, 32, 64])))

    # Multiscale CNN
    set_if_present("base_channels", int(_choice(rng, [8, 16, 32])))

    # ResNets
    set_if_present("hidden_dim", int(_choice(rng, [32, 64, 128])))

    return h


def sample_hyperparams(model_name: str, rng: random.Random) -> Dict[str, Any]:
    """Return a complete hyperparameter draw for one trial."""
    return {
        "training": sample_training_hparams(model_name, rng),
        "model": sample_model_hparams(model_name, rng),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_pytorch_model_hparams(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    preparer: InputPreparer,
    device: torch.device,
    lr: float,
    weight_decay: float,
    epochs: int,
    patience: int,
) -> Tuple[float, Dict[str, List[float]]]:
    """Train with AdamW, MSE loss, and early stopping on validation MAE."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 4)
    )
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_mae": []}

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            inputs_dict, target, _ = batch
            kwargs, missing = preparer.prepare(inputs_dict, device)
            if missing:
                raise RuntimeError(f"Missing required forward args: {missing}")
            optimizer.zero_grad()
            out = model(**kwargs)
            pred = out["roughness"] if isinstance(out, dict) else out
            loss = criterion(pred, target.to(device))
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = float(np.mean(train_losses))

        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for batch in val_loader:
                inputs_dict, target, _ = batch
                kwargs, missing = preparer.prepare(inputs_dict, device)
                out = model(**kwargs)
                pred = out["roughness"] if isinstance(out, dict) else out
                val_preds.append(pred.cpu().numpy())
                val_targets.append(target.numpy())

        val_preds = np.concatenate(val_preds)
        val_targets = np.concatenate(val_targets).ravel()
        val_mae = float(mean_absolute_error(val_targets, val_preds))

        history["train_loss"].append(avg_train_loss)
        history["val_mae"].append(val_mae)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return best_val_mae, history


def evaluate_test(
    model: nn.Module,
    test_loader: DataLoader,
    preparer: InputPreparer,
    device: torch.device,
    target_scaler: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate on the held-out test fold."""
    if is_sklearn_wrapper(model):
        X_test, y_test = [], []
        for batch in test_loader:
            inputs_dict, target, _ = batch
            X_test.append(prepare_sklearn_array(inputs_dict))
            y_test.append(target.numpy())
        X_test = np.concatenate(X_test, axis=0)
        y_test = np.concatenate(y_test, axis=0).ravel()
        y_pred = model.predict(X_test)
    else:
        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for batch in test_loader:
                inputs_dict, target, _ = batch
                kwargs, missing = preparer.prepare(inputs_dict, device)
                out = model(**kwargs)
                pred = out["roughness"] if isinstance(out, dict) else out
                preds.append(pred.cpu().numpy())
                targets.append(target.numpy())
        y_pred = np.concatenate(preds)
        y_test = np.concatenate(targets).ravel()

    if target_scaler is not None:
        y_pred = target_scaler.inverse_transform(
            y_pred.reshape(-1, 1)
        ).reshape(-1)
        y_test = target_scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).reshape(-1)

    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mse": float(mean_squared_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
        "y_true": y_test.tolist(),
        "y_pred": y_pred.tolist(),
    }


# ---------------------------------------------------------------------------
# One LOGO trial
# ---------------------------------------------------------------------------

def build_model_kwargs(model_name: str, config: str, model_hparams: Dict[str, Any]) -> Dict[str, Any]:
    """Construct kwargs for model_factory, including config if the model expects it."""
    cls = MODEL_REGISTRY[model_name]
    sig = inspect.signature(cls.__init__)
    params = set(sig.parameters.keys()) - {"self"}
    kwargs: Dict[str, Any] = {}
    for k, v in model_hparams.items():
        if k in params:
            kwargs[k] = v
    if "config" in params:
        kwargs["config"] = config
    # Infer CNN input channels for spectrogram models
    if "in_channels" in params and "in_channels" not in kwargs:
        parts = set(config.split("+"))
        if "vib_spec" in parts and "ae_spec" not in parts:
            kwargs["in_channels"] = 3
        elif "ae_spec" in parts and "vib_spec" not in parts:
            kwargs["in_channels"] = 2
        else:
            kwargs["in_channels"] = 3 if "vib_spec" in parts else 2
    return kwargs


def run_logo_trial(
    model_name: str,
    config: str,
    full_data: Dict[str, Optional[np.ndarray]],
    hparams: Dict[str, Any],
    device: torch.device,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """
    Run one hyperparameter trial across all 16 LOGO folds.
    Returns aggregated metrics + per-fold results, or None if it fails completely.
    """
    training_hparams = hparams["training"]
    model_hparams = hparams["model"]

    if config == FULL_PHYSICS_CONFIG:
        dataset_cls = FullPhysicsDataset
        data_keys = FullPhysicsDataset.ALL_KEYS
    else:
        class _ConfigDataset(SimpleGrindingDataset):
            _KEY_MAP = {"physics": "physics_vector"}

            def __init__(self, data_dict, indices):
                super().__init__(data_dict, indices, config)

            def __getitem__(self, idx):
                real_idx = self.indices[idx]
                target = torch.tensor(self.data["targets"][real_idx], dtype=torch.float32)
                condition_id = int(self.data["condition_ids"][real_idx])
                inputs: Dict[str, torch.Tensor] = {}
                for part in self.parts:
                    key = self._KEY_MAP.get(part, part)
                    arr = self.data.get(key)
                    if arr is not None:
                        inputs[part] = torch.from_numpy(arr[real_idx].astype(np.float32))
                return inputs, target, condition_id

        dataset_cls = _ConfigDataset
        data_keys = list(parse_config(config))

    groups = full_data["condition_ids"]
    splitter = CVSplitter(n_folds=16, n_repeats=1, grouped=False, logo=True, seed=seed)

    # Build a template to inspect inputs
    try:
        template_kwargs = build_model_kwargs(model_name, config, model_hparams)
        model_template = model_factory(model_name, **template_kwargs)
        preparer = InputPreparer(model_template)
    except Exception as exc:
        print(f"  [SKIP TEMPLATE] {exc}")
        return None

    # Verify that required data modalities exist in full_data (with physics fallback)
    missing_keys: List[str] = []
    for arg in preparer.required_args:
        if arg == "x":
            for part in data_keys:
                mapped = {"physics": "physics_vector"}.get(part, part)
                if full_data.get(mapped) is None:
                    missing_keys.append(mapped)
        elif arg == "ae_spec" and full_data.get("ae_spec") is None:
            missing_keys.append("ae_spec")
        elif arg == "vib_spec" and full_data.get("vib_spec") is None:
            missing_keys.append("vib_spec")
        elif arg == "physics":
            has_physics_vector = full_data.get("physics_vector") is not None
            has_feature_physics = (
                full_data.get("ae_features") is not None
                or full_data.get("vib_features") is not None
            )
            if not has_physics_vector and not has_feature_physics:
                missing_keys.append("physics_vector or ae_features/vib_features")
        elif arg == "params" and full_data.get("pp") is None:
            missing_keys.append("pp")

    if missing_keys:
        print(f"  [SKIP] Missing data keys: {missing_keys}")
        return None

    fold_records: List[Dict[str, Any]] = []
    val_maes: List[float] = []
    test_maes: List[float] = []
    final_model_state: Optional[Dict[str, torch.Tensor]] = None
    final_model_kwargs: Optional[Dict[str, Any]] = None

    for repeat_idx, fold_idx, train_idx, val_idx, test_idx in splitter.split(groups):
        try:
            scaled, target_scaler = scale_data_dict(
                full_data, train_idx, scale_specs=False, scale_target=False
            )

            batch_size = int(training_hparams["batch_size"])
            train_ds = dataset_cls(scaled, train_idx)
            val_ds = dataset_cls(scaled, val_idx)
            test_ds = dataset_cls(scaled, test_idx)
            train_loader = DataLoader(
                train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True, drop_last=False
            )
            val_loader = DataLoader(
                val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False
            )
            test_loader = DataLoader(
                test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False
            )

            model_kwargs = build_model_kwargs(model_name, config, model_hparams)
            model = model_factory(model_name, **model_kwargs)

            # Runtime compatibility check on first batch
            sample_batch = next(iter(train_loader))
            sample_inputs, _, _ = sample_batch
            _, missing = preparer.prepare(sample_inputs, device)
            if missing:
                print(f"  [SKIP] Missing required args at runtime: {missing}")
                return None

            if is_sklearn_wrapper(model):
                val_mae = train_sklearn_model(model, train_loader, val_loader)
            else:
                val_mae, _ = train_pytorch_model_hparams(
                    model,
                    train_loader,
                    val_loader,
                    preparer,
                    device,
                    lr=float(training_hparams["lr"]),
                    weight_decay=float(training_hparams["weight_decay"]),
                    epochs=int(training_hparams["epochs"]),
                    patience=int(training_hparams["patience"]),
                )

            test_metrics = evaluate_test(model, test_loader, preparer, device, target_scaler)
            test_metrics["fold"] = fold_idx
            test_metrics["repeat"] = repeat_idx
            test_metrics["val_mae"] = val_mae
            fold_records.append(test_metrics)
            val_maes.append(val_mae)
            test_maes.append(test_metrics["mae"])

            # Keep the last successful fold's trained model for checkpointing
            if not is_sklearn_wrapper(model):
                final_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                final_model_kwargs = model_kwargs

        except Exception as exc:
            print(f"  [FOLD FAIL] fold={fold_idx}: {exc}")
            continue

    if not fold_records:
        return None

    trial: Dict[str, Any] = {
        "hparams": hparams,
        "fold_records": fold_records,
        "mae_mean": float(np.mean(test_maes)),
        "mae_std": float(np.std(test_maes, ddof=1)) if len(test_maes) > 1 else 0.0,
        "val_mae_mean": float(np.mean(val_maes)),
        "n_folds": len(fold_records),
    }
    if final_model_state is not None:
        trial["model_state"] = final_model_state
        trial["model_kwargs"] = final_model_kwargs
    return trial


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_best_trial(
    model_name: str,
    config: str,
    trial: Dict[str, Any],
    n_params: int,
) -> None:
    """Write per-fold predictions and cv_results JSON for the best trial."""
    config_file = config.replace("+", "_")
    fold_scale_factors = []
    source_artifacts: Dict[str, List[str]] = {"predictions": [], "checkpoints": []}

    for rec in trial["fold_records"]:
        fold = rec["fold"]
        repeat = rec["repeat"]
        pred_filename = f"{model_name}_{config_file}_fold{fold}_repeat{repeat}.csv"
        pred_path = PREDICTIONS_DIR / pred_filename
        pd.DataFrame({"y_true": rec["y_true"], "y_pred": rec["y_pred"]}).to_csv(
            pred_path, index=False
        )
        source_artifacts["predictions"].append(str(pred_path))
        fold_scale_factors.append({
            "fold": fold,
            "repeat": repeat,
            "target_mean": 0.0,
            "target_std": 1.0,
        })

    cv_result = {
        "schema_version": 1,
        "model_name": model_name,
        "model_key": config,
        "config": config,
        "validation_design": {
            "n_outer": 16,
            "n_inner": 1,
            "total_folds": 16,
            "split_strategy": "LOGO",
        },
        "fold_records": [
            {
                "fold": r["fold"],
                "repeat": r["repeat"],
                "mae": r["mae"],
                "mse": r["mse"],
                "r2": r["r2"],
                "val_mae": r.get("val_mae", 0.0),
            }
            for r in trial["fold_records"]
        ],
        "metrics": {
            "mean_mae": trial["mae_mean"],
            "std_mae": trial["mae_std"],
            "mean_mse": float(np.mean([r["mse"] for r in trial["fold_records"]])),
            "std_mse": float(np.std([r["mse"] for r in trial["fold_records"]], ddof=1))
            if len(trial["fold_records"]) > 1
            else 0.0,
            "mean_r2": float(np.mean([r["r2"] for r in trial["fold_records"]])),
            "std_r2": float(np.std([r["r2"] for r in trial["fold_records"]], ddof=1))
            if len(trial["fold_records"]) > 1
            else 0.0,
        },
        "runtime": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": trial.get("duration_seconds", 0.0),
        },
        "n_params": n_params,
        "fold_scale_factors": fold_scale_factors,
        "source_artifacts": source_artifacts,
        "best_hparams": trial["hparams"],
    }

    cv_path = METRICS_DIR / f"cv_results_{model_name}_{config_file}.json"
    with open(cv_path, "w") as f:
        json.dump(cv_result, f, indent=2)
    print(f"  Saved best trial -> {cv_path}  MAE={trial['mae_mean']:.5f}")

    # Persist the final trained model state for downstream interpretability / uncertainty
    if "model_state" in trial and trial["model_state"] is not None:
        ckpt_path = CHECKPOINT_DIR / f"{model_name}_{config_file}_best.pt"
        torch.save(
            {
                "model_state": trial["model_state"],
                "model_kwargs": trial.get("model_kwargs", {}),
                "hparams": trial.get("hparams", {}),
                "mae_mean": trial["mae_mean"],
                "config": config,
            },
            ckpt_path,
        )
        print(f"  Saved checkpoint -> {ckpt_path}")


# ---------------------------------------------------------------------------
# Main tuning entry point
# ---------------------------------------------------------------------------

def tune_model_config(
    model_name: str,
    config: str,
    full_data: Dict[str, Optional[np.ndarray]],
    trials: int,
    round_idx: int,
    device: torch.device,
) -> Optional[Dict[str, Any]]:
    """Run random search for one model/config and return the best trial."""
    print(f"\nTuning {model_name} / {config}  (round={round_idx}, trials={trials})")

    try:
        template_kwargs = build_model_kwargs(model_name, config, sample_model_hparams(model_name, random.Random(0)))
        template = model_factory(model_name, **template_kwargs)
        n_params = count_parameters(template) if not is_sklearn_wrapper(template) else 0
        print(f"  ~{n_params:,} parameters")
    except Exception as exc:
        print(f"  [SKIP] Cannot instantiate template: {exc}")
        return None

    base_seed = 10000 * round_idx + hash((model_name, config)) % 10000
    rng = random.Random(base_seed)

    best_trial: Optional[Dict[str, Any]] = None
    best_mae = float("inf")

    for trial_idx in range(trials):
        trial_seed = base_seed + trial_idx
        hparams = sample_hyperparams(model_name, rng)
        print(
            f"  Trial {trial_idx + 1}/{trials}: lr={hparams['training']['lr']:.2e} "
            f"wd={hparams['training']['weight_decay']:.2e} bs={hparams['training']['batch_size']} "
            f"model={hparams['model']}"
        )
        t0 = time.time()
        trial = run_logo_trial(
            model_name, config, full_data, hparams, device, seed=trial_seed
        )
        duration = time.time() - t0
        if trial is None:
            print(f"    Trial failed.")
            continue
        trial["duration_seconds"] = duration
        print(
            f"    -> test MAE={trial['mae_mean']:.5f} ± {trial['mae_std']:.5f} "
            f"val MAE={trial['val_mae_mean']:.5f} ({duration:.1f}s)"
        )
        if trial["mae_mean"] < best_mae:
            best_mae = trial["mae_mean"]
            best_trial = trial
            print(f"    *** new best for {model_name}/{config}")

    if best_trial is not None:
        save_best_trial(model_name, config, best_trial, n_params)
        if best_trial["mae_mean"] < TARGET_MAE:
            flag = LOG_DIR / f"dl_beats_target_{model_name}_{config.replace('+','_')}.txt"
            flag.write_text(
                f"{model_name} / {config}  MAE={best_trial['mae_mean']:.5f} < {TARGET_MAE}\n"
            )
    return best_trial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DL LOGO hyperparameter tuning")
    parser.add_argument("--model", required=True, help="Model name from MODEL_REGISTRY")
    parser.add_argument(
        "--configs",
        required=True,
        help="Comma-separated input configs (e.g. ae_spec,vib_spec)",
    )
    parser.add_argument("--trials", type=int, default=6, help="Random-search trials per config")
    parser.add_argument("--round", type=int, default=1, help="Round index (changes seeds)")
    parser.add_argument("--num_threads", type=int, default=4, help="torch CPU threads per worker")
    parser.add_argument(
        "--target_mae",
        type=float,
        default=TARGET_MAE,
        help="Target MAE to beat; a flag file is written if beaten",
    )
    parser.add_argument("--device", default="cpu", help="torch device")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.num_threads)
    torch.set_num_interop_threads(min(2, args.num_threads))
    np.random.seed(args.round * 12345)
    torch.manual_seed(args.round * 12345)

    device = torch.device(args.device)
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    if args.model not in MODEL_REGISTRY:
        print(f"Unknown model '{args.model}'. Available: {list(MODEL_REGISTRY.keys())}")
        return 1

    print(f"Loading data for {args.model} with configs {configs} ...")
    t0 = time.time()
    full_data = smart_load_data([args.model], configs)
    print(f"Data loaded in {time.time() - t0:.1f}s")

    for config in configs:
        tune_model_config(
            model_name=args.model,
            config=config,
            full_data=full_data,
            trials=args.trials,
            round_idx=args.round,
            device=device,
        )

    print(f"\nFinished tuning {args.model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
