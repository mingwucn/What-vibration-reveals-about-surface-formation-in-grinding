#!/usr/bin/env python3
"""Check whether all seed-repeat runs have finished and finalize if so."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"
EXPECTED = [
    "seed_repeat_RandomForestModel_ae_logspec_vib_logspec.json",
    "seed_repeat_ResNetVibCNN_vib_spec.json",
    "seed_repeat_TrajectoryCNN_vib_trajectory.json",
    "seed_repeat_BilinearFusionNetwork_ae_spec_vib_spec_physics_pp.json",
    "seed_repeat_ResNetFusion_ae_spec_vib_spec_physics.json",
]


def main() -> int:
    missing = [f for f in EXPECTED if not (METRICS_DIR / f).exists()]
    if missing:
        print(f"Still waiting for {len(missing)} result file(s): {missing}")
        return 0

    print("All seed-repeat results found. Running aggregation...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "aggregate_seed_repeats.py")], check=True)
    print("Aggregation complete. Ready to update manuscript.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
