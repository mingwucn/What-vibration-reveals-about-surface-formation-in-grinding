#!/usr/bin/env python3
"""Plot the retained historical fixed-input comparison; never fit models.

The six inputs and three selected learners remain separate from the primary
15-condition RF analyses.  Cells report the original mean condition MAE and
fold SD, not confidence intervals.  ``--check`` validates the retained inputs
and rendered evidence without writing any files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from grinding_physic_fusion.visualization import (  # noqa: E402
    FigureProfiles,
    PublicationFigure,
    PublicationPlotter,
)


TABLE = ROOT / "reports" / "evidence" / "tables" / "fixed_input_representation_comparison.csv"
PLOTS = ROOT / "reports" / "evidence" / "plots" / "results"
MANUSCRIPT_P1 = ROOT / "Manuscript_P1" / "images"
METADATA = ROOT / "reports/evidence/figure_metadata/representation_controlled_comparison.json"
WIDTH_MM = 164.6
HEIGHT_MM = 116.0
INK = "#263238"
MUTED = "#66747C"
BLUE = "#3C5488"

FAMILIES = ["dB", "dB-z", "log-mel", "WST", "time-domain", "process parameters"]
FAMILY_LABELS = {
    "dB": "AE-dB + Vib-dB",
    "dB-z": "AE-dB-z + Vib-dB-z",
    "log-mel": "AE-log-mel + Vib-log-mel",
    "WST": "AE-WST + Vib-WST",
    "time-domain": "AE/Vib time-domain\nfeatures",
    "process parameters": "Process parameters",
}
LEARNERS = ["RandomForestModel", "RidgeRegressionModel", "LightGBMModel"]
LEARNER_LABELS = {
    "RandomForestModel": "Random forest",
    "RidgeRegressionModel": "Ridge",
    "LightGBMModel": "LightGBM",
}
CONFIGS = {
    "dB": "ae_spec+vib_spec",
    "dB-z": "ae_logspec+vib_logspec",
    "log-mel": "ae_mel+vib_mel",
    "WST": "ae_wst+vib_wst",
    "time-domain": "ae_features+vib_features",
    "process parameters": "pp",
}


def source_sha256(path: Path = TABLE) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_data(data: pd.DataFrame) -> pd.DataFrame:
    """Require the exact six-by-three retained selection, with no aggregation."""
    required = {"family", "config", "learner", "mean_mae", "std_mae"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing retained CSV columns: {sorted(required - set(data.columns))}")
    selected = data[data["learner"].isin(LEARNERS)].copy()
    expected = {(family, learner) for family in FAMILIES for learner in LEARNERS}
    actual = list(zip(selected["family"], selected["learner"]))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Expected exactly one retained row for each of six inputs and three learners")
    if any(row.config != CONFIGS[row.family] for row in selected.itertuples()):
        raise ValueError("A retained row does not use its named fixed input configuration")
    values = selected[["mean_mae", "std_mae"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Retained means and fold SDs must be finite and nonnegative")
    return selected


def load_plot_data(path: Path = TABLE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing retained plot input: {path}; no analysis is run by this script")
    return validate_data(pd.read_csv(path, float_precision="round_trip"))


def plotted_evidence(data: pd.DataFrame) -> dict:
    selected = data.set_index(["family", "learner"])
    return {
        "family_order": FAMILIES,
        "learner_order": LEARNERS,
        "mean_mae": [[float(selected.loc[(family, learner), "mean_mae"])
                      for learner in LEARNERS] for family in FAMILIES],
        "std_mae": [[float(selected.loc[(family, learner), "std_mae"])
                     for learner in LEARNERS] for family in FAMILIES],
    }


class FixedInputRepresentationHeatmap(PublicationFigure):
    """Journal-width historical matrix with directly readable retained values."""

    profile = replace(FigureProfiles.DOUBLE_TALL, name="p1_controlled_representation",
                      width_mm=WIDTH_MM, ratio=HEIGHT_MM / WIDTH_MM)

    def __init__(self, data: pd.DataFrame) -> None:
        super().__init__(
            "representation_controlled_comparison.png",
            profile=self.profile,
            out_dir=PLOTS,
            manuscript_p1_dir=MANUSCRIPT_P1,
            metadata={
                "generator": "scripts/generate_fixed_input_representation_figure.py",
                "plot_type": "fixed-input representation heatmap",
                "input": "fixed_input_representation_comparison.csv",
                "source_path": str(TABLE.relative_to(ROOT)),
                "source_sha256": source_sha256(),
                "requires_model_runs": False,
                "evidence_family": "HISTORICAL; separate from primary 15-condition RF",
                "protocol": "16 seed-42 held-out-condition folds; named input fixed within each row",
                "uncertainty": "condition-fold SD; not uncertainty in the mean",
                "plotted_evidence": plotted_evidence(data),
                "minimum_font_size_pt": 9.0,
                "final_size_mm": [WIDTH_MM, HEIGHT_MM],
                "palette": {"sequential_high": BLUE, "ink": INK, "muted": MUTED},
                "colour_scale": "linear, low=white, high=NPG blue; lower mean MAE is preferable",
            },
        )
        self.data = data

    def _validate_profile(self) -> None:
        # This CAS manuscript has a 164.6 mm text block, not the shared Nature
        # profile's 183 mm block.  Permit only this explicit one-axis override.
        if (self.profile.width_mm, self.profile.nrows, self.profile.ncols) != (WIDTH_MM, 1, 1):
            raise ValueError("This journal-specific matrix requires the exact 164.6 mm one-axis profile")

    def draw(self) -> None:
        assert self.fig is not None and self.axes is not None
        ax = self.axes
        evidence = plotted_evidence(self.data)
        matrix = np.array(evidence["mean_mae"])
        std = np.array(evidence["std_mae"])
        image = ax.imshow(
            matrix,
            cmap=LinearSegmentedColormap.from_list("p1_white_blue", ["#FFFFFF", "#CCD6E8", BLUE]),
            norm=Normalize(vmin=float(matrix.min()), vmax=float(matrix.max())),
            aspect="auto",
        )
        ax.set_xticks(np.arange(len(LEARNERS)), [LEARNER_LABELS[key] for key in LEARNERS])
        ax.set_yticks(np.arange(len(FAMILIES)), [FAMILY_LABELS[key] for key in FAMILIES])
        ax.set_xlabel("Fixed learner", fontsize=9, color=MUTED, labelpad=10)
        ax.tick_params(axis="both", which="both", length=0, labelsize=9, colors=INK, pad=8)
        ax.set_xticks(np.arange(-0.5, len(LEARNERS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(FAMILIES), 1), minor=True)
        ax.grid(visible=False, which="major")
        ax.grid(visible=True, which="minor", color="white", linewidth=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        self.fig.text(0.035, 0.965, "Historical fixed-input representation comparison",
                      ha="left", va="top", fontsize=11, fontweight="semibold", color=INK)
        self.fig.text(0.035, 0.905, "16 held-out conditions · mean ± condition-fold SD (µm)",
                      ha="left", va="top", fontsize=9, color=MUTED)

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                rgba = image.cmap(image.norm(matrix[row, col]))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                colour = INK if luminance > 0.52 else "white"
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:.4f}\n± {std[row, col]:.4f}",
                    ha="center",
                    va="center",
                    color=colour,
                    fontsize=9,
                )
        cax = self.fig.add_axes([0.875, 0.19, 0.022, 0.60])
        cbar = self.fig.colorbar(image, cax=cax, ticks=[0.03, 0.05, 0.07])
        cbar.set_label("Mean MAE (µm)", fontsize=9, color=INK, labelpad=7)
        cbar.ax.tick_params(labelsize=9, colors=INK, length=2)
        cbar.outline.set_visible(False)
        self.fig.subplots_adjust(left=0.345, right=0.835, bottom=0.165, top=0.82)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only validation; do not render or write")
    args = parser.parse_args(argv)
    before = source_sha256()
    data = load_plot_data()
    if args.check:
        metadata = json.loads(METADATA.read_text())["metadata"]
        if metadata["source_sha256"] != before or metadata["plotted_evidence"] != plotted_evidence(data):
            raise ValueError("Rendered matrix metadata does not match the retained source CSV")
        for extension in ("pdf", "png"):
            name = f"representation_controlled_comparison.{extension}"
            if (PLOTS / name).read_bytes() != (MANUSCRIPT_P1 / name).read_bytes():
                raise ValueError(f"P1 and canonical {extension.upper()} copies differ")
        print("PASS: six inputs, three learners, all 18 retained mean/SD pairs and PDF/PNG copies match")
        return 0
    figure = FixedInputRepresentationHeatmap(data)
    figure.render()
    saved = figure.save()
    shutil.copyfile(saved["pdf"], MANUSCRIPT_P1 / saved["pdf"].name)
    if source_sha256() != before:
        raise RuntimeError("Retained source CSV changed during plotting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
