#!/usr/bin/env python3
"""Quantify archived dB-cache differences between Conditions 7 and 10.

The two conditions are a near-matched process-parameter contrast.  Results
are cache-level descriptive comparisons, not a validation of a physical
mechanism or sensor transfer function.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.data.dataset import INTERMEDIATE_DIR  # noqa: E402


def bootstrap_difference(first: np.ndarray, second: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    observed = float(first.mean() - second.mean())
    draws = 20_000
    first_means = first[rng.integers(0, len(first), size=(draws, len(first)))].mean(axis=1)
    second_means = second[rng.integers(0, len(second), size=(draws, len(second)))].mean(axis=1)
    differences = first_means - second_means
    return observed, float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))


def main() -> int:
    rng = np.random.default_rng(42)
    with np.load(INTERMEDIATE_DIR / "cached_specs" / "mean_specs.npz", allow_pickle=True) as cache:
        condition_ids = np.asarray(cache["condition_ids"], dtype=int)
        ae = np.asarray(cache["ae_spec"], dtype=np.float32)
        vib = np.asarray(cache["vib_spec"], dtype=np.float32)

    masks = {condition: condition_ids == condition for condition in (7, 10)}
    # Per-pass mean dB values within reviewer-relevant display bands.
    bands = [
        ("AE 0.1-1.0 MHz", ae[:, :, 15:150, :]),
        ("AE >1.0 MHz", ae[:, :, 151:, :]),
        ("Vib 0.5-2 kHz", vib[:, :, 5:20, :]),
        ("Vib 2-15 kHz", vib[:, :, 20:151, :]),
        ("Vib >15 kHz", vib[:, :, 151:, :]),
    ]
    rows = []
    for label, values in bands:
        per_pass = values.mean(axis=(1, 2, 3))
        difference, lo, hi = bootstrap_difference(per_pass[masks[7]], per_pass[masks[10]], rng)
        rows.append({
            "band": label,
            "condition7_mean_db": float(per_pass[masks[7]].mean()),
            "condition10_mean_db": float(per_pass[masks[10]].mean()),
            "condition7_minus_condition10_db": difference,
            "bootstrap_ci95_low_db": lo,
            "bootstrap_ci95_high_db": hi,
            "n_condition7": int(masks[7].sum()),
            "n_condition10": int(masks[10].sum()),
            "interpretation": "archived dB-cache contrast only; not a calibrated spectral or causal comparison",
        })
    out = ROOT / "reports" / "evidence" / "tables" / "condition7_condition10_band_contrast.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
