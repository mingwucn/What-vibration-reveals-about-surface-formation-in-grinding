#!/usr/bin/env python3
"""Hash every fold prediction file used by the canonical 14-test family."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "reports/evidence/predictions"
OUT = ROOT / "reports/evidence/tables/canonical_prediction_manifest.csv"

STEMS = [
    "RandomForestModel_ae_logspec_vib_logspec",
    "ResNetVibCNN_vib_spec",
    "LightGBMModel_vib_wst",
    "RandomForestModel_ae_spec_vib_spec",
    "RidgeRegressionModel_ae_spec_vib_spec",
    "RandomForestModel_vib_wst",
    "RidgeRegressionModel_vib_wst",
    "ShallowMLPModel_ae_features_vib_features_pp",
    "RandomForestModel_vib_spec",
    "RandomForestModel_vib_logspec",
    "LightGBMModel_vib_logspec",
    "BilinearFusionNetwork_ae_spec_vib_spec_physics_pp",
    "RandomForestModel_ae_spec",
    "ResNetAECNN_ae_spec",
    "ChannelAttentionCNN_ae_spec",
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    rows = []
    for stem in STEMS:
        files = sorted(PRED.glob(f"{stem}_fold*_repeat0.csv"))
        if len(files) != 16:
            raise RuntimeError(f"Expected 16 fold files for {stem}, found {len(files)}")
        for path in files:
            rows.append({
                "experiment_stem": stem,
                "prediction_file": str(path.relative_to(ROOT)),
                "sha256": digest(path),
            })
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {OUT} ({len(rows)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
