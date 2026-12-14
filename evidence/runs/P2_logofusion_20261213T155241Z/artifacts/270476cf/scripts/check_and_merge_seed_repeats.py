#!/usr/bin/env python3
"""Check whether all per-seed seed-repeat runs finished and merge them."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = ROOT / "reports" / "evidence" / "metrics"

EXPECTED = []
for model, config in [
    ("ResNetVibCNN", "vib_spec"),
    ("TrajectoryCNN", "vib_trajectory"),
    ("BilinearFusionNetwork", "ae_spec+vib_spec+physics+pp"),
    ("ResNetFusion", "ae_spec+vib_spec+physics"),
]:
    for seed in [42, 43, 44, 45, 46]:
        tag = f"{model}_{config.replace('+', '_')}_seeds{seed}"
        EXPECTED.append(METRICS_DIR / f"seed_repeat_{tag}.json")


def main() -> int:
    missing = [p.name for p in EXPECTED if not p.exists()]
    if missing:
        print(f"Still waiting for {len(missing)} per-seed result file(s).")
        return 0

    print("All per-seed results found. Merging...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "merge_seed_repeat_results.py")], check=True)
    print("Merge complete. Ready to update manuscript.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
