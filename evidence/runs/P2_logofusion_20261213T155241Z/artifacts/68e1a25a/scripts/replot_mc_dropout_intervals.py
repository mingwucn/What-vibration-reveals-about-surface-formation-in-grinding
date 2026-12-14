#!/usr/bin/env python3
"""Replot archived full-LOGO MC-dropout intervals with publication labels."""
from pathlib import Path
import sys
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.visualization import FigureProfiles, MutableFigure, PublicationPlotter

PublicationPlotter.set_style()


def main() -> int:
    source = ROOT / "reports/evidence/uncertainty/mc_dropout_ResNetVibCNN_vib_spec_logo_all.csv"
    frame = pd.read_csv(source).sort_values("y_pred").reset_index(drop=True)
    if len(frame) != 319 or set(frame["condition_id"]) != set(range(1, 17)):
        raise ValueError("Expected the retained full319-pass, 16-condition neural diagnostic")
    # The CSV serializes float32-derived bands separately from their means and
    # SDs. Allow only their observed sub-3e-8 rounding, and plot retained bounds
    # unchanged rather than reconstructing intervals.
    if not (np.allclose(frame["lower"], frame["y_pred"] - 1.96 * frame["y_std"], rtol=0, atol=5e-8)
            and np.allclose(frame["upper"], frame["y_pred"] + 1.96 * frame["y_std"], rtol=0, atol=5e-8)):
        raise ValueError("Retained bands do not match mean +/-1.96 dropout standard deviations")
    managed = MutableFigure(
        "mc_dropout_intervals_ResNetVibCNN_vib_spec.png",
        profile=FigureProfiles.DOUBLE,
        out_dir=ROOT / "reports/evidence/uncertainty",
        manuscript_p1_dir=ROOT / "Manuscript_P1/images",
        metadata={
            "generator": "scripts/replot_mc_dropout_intervals.py",
            "operation": "plot-only from retained full319 neural MC-dropout CSV; no inference or calibration",
            "source_sha256": {str(source.relative_to(ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()},
            "n_records": len(frame),
            "band_definition": "Stochastic-mean prediction +/-1.96 MC-dropout standard deviations; epistemic dispersion, not calibrated predictive coverage",
        },
    )
    fig, ax = managed.create()
    index = np.arange(len(frame))
    ax.fill_between(
        index, frame["lower"], frame["upper"], alpha=0.3,
        label="Dropout mean ±1.96 dropout SD",
    )
    ax.scatter(index, frame["y_true"], s=13, label=r"Observed $R_a$")
    ax.set_xlabel("Sample index (sorted by stochastic-mean prediction)", fontsize=9.5)
    ax.set_ylabel(r"$R_a$ ($\mu$m)", fontsize=9.5)
    ax.set_title("MC-dropout spread: full LOGO (ResNetVibCNN / Vib-dB)", fontsize=10)
    ax.tick_params(labelsize=9.5)
    ax.legend(loc="upper left", fontsize=9.5)
    managed.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
