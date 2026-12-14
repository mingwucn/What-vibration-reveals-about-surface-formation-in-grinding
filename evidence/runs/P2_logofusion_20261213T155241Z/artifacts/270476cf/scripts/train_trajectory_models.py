#!/usr/bin/env python3
"""
Standalone training script for WP-7 temporal-dynamics side test.

Trains LSTM/GRU/TCN/CNN/MLP models on time-resolved sub-band energy
trajectories under 16-fold leave-one-condition-out (LOGO) cross-validation.

Outputs are written as `cv_results_<model_name>_<config>.json` files
compatible with the main benchmark table-rebuilding script.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from functools import partial
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

sys.path.insert(0, "src")
from grinding_physic_fusion.models.architectures import model_factory
from grinding_physic_fusion.data.dataset import load_process_parameters

ROOT = Path(__file__).resolve().parent.parent
INTERMEDIATE_DIR = ROOT / "data" / "intermediate"
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
TABLES_DIR = ROOT / "reports" / "evidence" / "tables"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def downsample_traj(traj: np.ndarray, factor: int) -> np.ndarray:
    """Average-pool a trajectory over time to reduce sequence length."""
    if factor <= 1:
        return traj
    T, D = traj.shape
    new_T = T // factor
    if new_T == 0:
        return traj
    # Reshape and average
    return traj[: new_T * factor].reshape(new_T, factor, D).mean(axis=1)


def collate_trajectories(
    batch: list,
    downsample_factor: int = 1,
    ae_input_dim: int | None = None,
    vib_input_dim: int | None = None,
) -> dict:
    """Pad variable-length trajectories to the max length in the batch."""
    ae_list = []
    vib_list = []
    pp_list = []
    target_list = []
    lengths_ae = []
    lengths_vib = []

    for item in batch:
        target_list.append(item["target"])
        pp_list.append(item["pp"])
        if "ae_trajectory" in item:
            traj = item["ae_trajectory"]
            if downsample_factor > 1:
                traj = downsample_traj(traj, downsample_factor)
            ae_list.append(torch.from_numpy(traj))
            lengths_ae.append(traj.shape[0])
        if "vib_trajectory" in item:
            traj = item["vib_trajectory"]
            if downsample_factor > 1:
                traj = downsample_traj(traj, downsample_factor)
            vib_list.append(torch.from_numpy(traj))
            lengths_vib.append(traj.shape[0])

    result = {
        "target": torch.tensor(target_list, dtype=torch.float32),
        "pp": torch.tensor(np.stack(pp_list), dtype=torch.float32),
    }

    if ae_list:
        max_len = max(lengths_ae)
        ae_padded = torch.zeros(len(ae_list), max_len, ae_input_dim or ae_list[0].size(-1), dtype=torch.float32)
        for i, traj in enumerate(ae_list):
            ae_padded[i, : traj.size(0)] = traj
        result["ae_trajectory"] = ae_padded
        result["lengths_ae"] = torch.tensor(lengths_ae, dtype=torch.long)

    if vib_list:
        max_len = max(lengths_vib)
        vib_padded = torch.zeros(len(vib_list), max_len, vib_input_dim or vib_list[0].size(-1), dtype=torch.float32)
        for i, traj in enumerate(vib_list):
            vib_padded[i, : traj.size(0)] = traj
        result["vib_trajectory"] = vib_padded
        result["lengths_vib"] = torch.tensor(lengths_vib, dtype=torch.long)

    return result


class TrajectoryDataset(Dataset):
    """Dataset for time-resolved sub-band energy trajectories (preloaded in memory)."""

    def __init__(
        self,
        config: str,
        intermediate_dir: Path = INTERMEDIATE_DIR,
        trajectory_suffix: str = "",
    ) -> None:
        self.config = config
        self.intermediate_dir = intermediate_dir
        self.trajectory_suffix = trajectory_suffix
        self.parts = set(config.split("+"))

        # Load process parameters once
        self.process_params = load_process_parameters(ROOT / "data" / "parameters.xlsx")

        # Discover trajectory files
        pattern = f"*_trajectory{trajectory_suffix}.npz"
        self.files = sorted(intermediate_dir.glob(pattern))
        if not self.files:
            raise RuntimeError(f"No trajectory files found in {intermediate_dir} matching {pattern}")

        self.ae_input_dim: int | None = None
        self.vib_input_dim: int | None = None

        # Preload all trajectory data into memory
        self.samples = []
        for p in tqdm(self.files, desc="Preloading trajectories"):
            try:
                data = np.load(p)
                condition_id = int(data["condition_id"])
                sample_id = int(data["sample_id"])
                target = float(data["target"])
                pp = self.process_params[condition_id - 1]
                sample = {
                    "condition_id": condition_id,
                    "sample_id": sample_id,
                    "target": target,
                    "pp": pp,
                }
                if "ae_trajectory" in self.parts:
                    arr = data["ae_trajectory"].astype(np.float32)
                    sample["ae_trajectory"] = arr
                    if self.ae_input_dim is None:
                        self.ae_input_dim = arr.shape[-1]
                if "vib_trajectory" in self.parts:
                    arr = data["vib_trajectory"].astype(np.float32)
                    sample["vib_trajectory"] = arr
                    if self.vib_input_dim is None:
                        self.vib_input_dim = arr.shape[-1]
                self.samples.append(sample)
                data.close()
            except Exception as exc:
                print(f"Warning: skipping {p}: {exc}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


class EarlyStopping:
    def __init__(self, patience: int = 20, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_score is None:
            self.best_score = val_loss
            return False
        if val_loss < self.best_score - self.delta:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def split_indices_by_condition(dataset: TrajectoryDataset, test_condition: int, val_ratio: float = 0.15, seed: int = 42, val_condition: int | None = None):
    """Return train, validation, test indices for one LOGO fold.

    When ``val_condition`` is given (pinned canonical validation), the split
    matches the canonical 14/1/1 LOGO protocol: training excludes both the
    test and the validation condition, and the validation set is exactly the
    pinned condition.  Otherwise the legacy behaviour applies: a shuffled
    sample-level ~15% of the non-test passes forms the validation set.
    """
    test_indices = [i for i, s in enumerate(dataset.samples) if s["condition_id"] == test_condition]
    if val_condition is not None:
        val_indices = [i for i, s in enumerate(dataset.samples) if s["condition_id"] == val_condition]
        train_indices = [
            i for i, s in enumerate(dataset.samples)
            if s["condition_id"] not in (test_condition, val_condition)
        ]
        return train_indices, val_indices, test_indices
    train_val_indices = [i for i, s in enumerate(dataset.samples) if s["condition_id"] != test_condition]

    rng = np.random.default_rng(seed)
    rng.shuffle(train_val_indices)
    n_val = max(1, int(len(train_val_indices) * val_ratio))
    val_indices = train_val_indices[:n_val]
    train_indices = train_val_indices[n_val:]

    return train_indices, val_indices, test_indices


def train_one_fold(
    model_name: str,
    config: str,
    fold: int,
    dataset: TrajectoryDataset,
    device: torch.device,
    epochs: int = 200,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    seed: int = 42,
    downsample_factor: int = 1,
    val_condition: int | None = None,
) -> dict:
    """Train and evaluate one LOGO fold."""
    set_seed(seed + fold)

    train_indices, val_indices, test_indices = split_indices_by_condition(
        dataset, fold + 1, seed=seed + fold, val_condition=val_condition
    )

    collate_fn = partial(
        collate_trajectories,
        downsample_factor=downsample_factor,
        ae_input_dim=dataset.ae_input_dim,
        vib_input_dim=dataset.vib_input_dim,
    )

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Compute training target statistics for standardisation
    train_targets = np.array([dataset.samples[i]["target"] for i in train_indices])
    target_mean = float(train_targets.mean())
    target_std = float(train_targets.std())

    model_kwargs = {
        "use_ae": "ae_trajectory" in config,
        "use_vib": "vib_trajectory" in config,
        "use_pp": "pp" in config,
        "ae_input_dim": dataset.ae_input_dim or 6,
        "vib_input_dim": dataset.vib_input_dim or 9,
    }
    if model_name == "MeanTrajectoryMLP":
        model_kwargs["hidden_dim"] = 128
    model = model_factory(model_name, **model_kwargs).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    early_stop = EarlyStopping(patience=patience)

    best_state: dict | None = None
    best_val_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            target = batch["target"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "target"}
            # Standardise target
            target_stdized = (target - target_mean) / (target_std + 1e-8)
            pred = model(**inputs)
            loss = criterion(pred, target_stdized)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * target.size(0)
        train_loss /= len(train_indices)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                target = batch["target"].to(device)
                inputs = {k: v.to(device) for k, v in batch.items() if k != "target"}
                target_stdized = (target - target_mean) / (target_std + 1e-8)
                pred = model(**inputs)
                loss = criterion(pred, target_stdized)
                val_loss += loss.item() * target.size(0)
        val_loss /= len(val_indices)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if early_stop(val_loss):
            break

        scheduler.step()

    # Load best model and evaluate on test fold
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for batch in test_loader:
            target = batch["target"]
            inputs = {k: v.to(device) for k, v in batch.items() if k != "target"}
            pred_std = model(**inputs).cpu()
            pred = pred_std * target_std + target_mean
            all_preds.append(pred.numpy())
            all_targets.append(target.numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)

    mae = float(np.mean(np.abs(preds - targets)))
    mse = float(np.mean((preds - targets) ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum((targets - preds) ** 2))
    ss_tot = float(np.sum((targets - targets.mean()) ** 2))
    r2 = float(1 - ss_res / (ss_tot + 1e-10))

    return {
        "fold": fold,
        "test_condition": fold + 1,
        "validation_condition": val_condition,
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test": len(test_indices),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
        "predictions": preds.tolist(),
        "targets": targets.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train WP-7 trajectory models.")
    parser.add_argument("--model", type=str, default="TrajectoryLSTM", help="Model name.")
    parser.add_argument("--config", type=str, default="vib_trajectory", help="Config string.")
    parser.add_argument("--folds", type=int, default=16, help="Number of LOGO folds.")
    parser.add_argument("--epochs", type=int, default=200, help="Max epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto/cpu/cuda.")
    parser.add_argument(
        "--downsample",
        type=int,
        default=1,
        help="Average-pool trajectories over this many time steps to reduce length (default: 1).",
    )
    parser.add_argument(
        "--trajectory-suffix",
        type=str,
        default="",
        help="Suffix used when trajectory files were extracted, e.g. '_bands10'.",
    )
    parser.add_argument(
        "--pin-canonical-validation",
        action="store_true",
        help="Pin each fold's validation condition to the canonical LOGO "
        "assignment (canonical 14/1/1 protocol) instead of a sample-level "
        "15%% split of the non-test passes.",
    )
    parser.add_argument(
        "--output-suffix",
        type=str,
        default="",
        help="Extra suffix for the cv_results output filename (e.g. '_seed42'), "
        "used so seed repeats do not clobber the canonical artifact.",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    val_map = None
    if args.pin_canonical_validation:
        assignments = pd.read_csv(TABLES_DIR / "canonical_logo_assignments.csv")
        val_map = dict(
            zip(
                assignments["test_condition"].astype(int),
                assignments["validation_condition"].astype(int),
            )
        )
        print(f"Pinned canonical validation assignment ({len(val_map)} folds)")

    print(f"Training {args.model} / {args.config} on {device}")
    dataset = TrajectoryDataset(args.config, trajectory_suffix=args.trajectory_suffix)
    print(f"Loaded {len(dataset)} samples")
    print(f"AE input dim: {dataset.ae_input_dim}, VIB input dim: {dataset.vib_input_dim}")

    fold_results = []
    for fold in tqdm(range(args.folds), desc="LOGO folds"):
        result = train_one_fold(
            args.model,
            args.config,
            fold,
            dataset,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=args.seed,
            downsample_factor=args.downsample,
            val_condition=val_map[fold + 1] if val_map else None,
        )
        fold_results.append(result)
        print(
            f"Fold {fold+1} (cond {result['test_condition']}): "
            f"MAE={result['mae']:.5f}, RMSE={result['rmse']:.5f}, R²={result['r2']:.3f}"
        )

    mae_mean = float(np.mean([r["mae"] for r in fold_results]))
    mae_std = float(np.std([r["mae"] for r in fold_results]))
    rmse_mean = float(np.mean([r["rmse"] for r in fold_results]))
    rmse_std = float(np.std([r["rmse"] for r in fold_results]))
    r2_mean = float(np.mean([r["r2"] for r in fold_results]))
    r2_std = float(np.std([r["r2"] for r in fold_results]))

    summary = {
        "model_name": args.model,
        "config": args.config,
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "r2_mean": r2_mean,
        "r2_std": r2_std,
        "folds": fold_results,
    }

    suffix = args.trajectory_suffix + args.output_suffix
    out_path = METRICS_DIR / f"cv_results_{args.model}_{args.config}{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")
    print(
        f"Summary: MAE={mae_mean:.5f} ± {mae_std:.5f}, "
        f"RMSE={rmse_mean:.5f} ± {rmse_std:.5f}, R²={r2_mean:.3f} ± {r2_std:.3f}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
