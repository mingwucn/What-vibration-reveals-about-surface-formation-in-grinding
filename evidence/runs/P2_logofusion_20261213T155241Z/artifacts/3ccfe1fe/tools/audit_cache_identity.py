#!/usr/bin/env python3
"""Read-only spectral-cache identity check; requires actual archived input caches.

A digest generated now does not demonstrate that a historical training run
used that input. Supply a separate trusted digest manifest to test identity.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / "evidence/source/final_evaluation_targets.csv"
EXPECTED = {
    "ae_spec": (319, 2, 300, 47), "vib_spec": (319, 3, 257, 13),
    "ae_logspec": (319, 2, 300, 47), "vib_logspec": (319, 3, 257, 13),
    "ae_mel": (319, 2, 64, 47), "vib_mel": (319, 3, 64, 13),
}

def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def inspect(cache_dir: Path, trusted: Path | None) -> dict:
    mean_path, alt_path = cache_dir / "mean_specs.npz", cache_dir / "alternative_reps.npz"
    if not mean_path.is_file() or not alt_path.is_file():
        raise FileNotFoundError("Retained mean_specs.npz and alternative_reps.npz are required")
    with TARGETS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 319:
        raise ValueError("Target CSV count differs from n=319")
    report = {
        "status": "present_cache_identities_audited_not_training_reproduced",
        "file_sha256": {p.name: file_hash(p) for p in (mean_path, alt_path)},
        "array_sha256_c_contiguous": {}, "array_shape_dtype": {},
        "n_targets": 319,
        "not_verified": ["raw-to-cache reconstruction", "historical training-time cache identity",
                         "historical checkpoints or fitted model predictions"],
    }
    with np.load(mean_path, allow_pickle=False) as mean, np.load(alt_path, allow_pickle=False) as alt:
        for key, shape in EXPECTED.items():
            a = mean[key] if key in ("ae_spec", "vib_spec") else alt[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Wrong shape or nonfinite cache: {key} {a.shape}")
            report["array_shape_dtype"][key] = {"shape": list(a.shape), "dtype": str(a.dtype)}
            report["array_sha256_c_contiguous"][key] = hashlib.sha256(
                np.ascontiguousarray(a).tobytes(order="C")).hexdigest()
        ci = [int(c) for c in mean["condition_ids"]]
        si = [int(c) for c in mean["sample_ids"]]
        y = [float(v) for v in mean["targets"]]
        expected_pairs = [(int(row["condition_id"]), int(row["sample_id"])) for row in rows]
        if list(zip(ci, si)) != expected_pairs or len(set(expected_pairs)) != 319:
            raise ValueError("Retained target/sample/condition index does not match expected order")
        if (1, 1) in expected_pairs or Counter(ci) != Counter({1: 19, **{c: 20 for c in range(2, 17)}}):
            raise ValueError("Unexpected excluded pass or condition counts")
        if any(abs(v-float(row["measured_ra_um"])) > 1e-6 for v, row in zip(y, rows)):
            raise ValueError("Target values differ from pinned target CSV")
        report["array_sha256_c_contiguous"]["targets"] = hashlib.sha256(
            np.ascontiguousarray(mean["targets"]).tobytes(order="C")).hexdigest()
    if trusted:
        comparison = json.loads(trusted.read_text(encoding="utf-8"))["array_sha256_c_contiguous"]
        for key, expected_hash in comparison.items():
            if report["array_sha256_c_contiguous"].get(key) != expected_hash:
                raise ValueError(f"Trusted digest mismatch: {key}")
        report["status"] = "cache_identities_match_supplied_trusted_manifest"
    return report

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--trusted-reference", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = inspect(args.cache_dir, args.trusted_reference)
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
