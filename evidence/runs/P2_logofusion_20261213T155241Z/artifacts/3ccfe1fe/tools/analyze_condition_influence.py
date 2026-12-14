#!/usr/bin/env python3
"""Reaggregate 16 archived held-out condition errors without refitting models.

Produces 64 omission means (4 contrasts x 16 deleted conditions), a summary,
and the two TeX artifacts referenced by the revised manuscript. A --check
invocation is read-only and fails on stale or missing outputs.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evidence/derived/primary_paired_condition_differences.csv"
SOURCE_GIT_BLOB = "9428fa445a871e15530ba12d9c23e6c6e417d525"
KEYS = ("vib_minus_fusion", "nested_db_minus_dbz",
        "nested_logmel_minus_dbz", "high_band_removed_minus_full")
LABELS = (r"Vibration $-$ fusion", r"Nested dB $-$ dB-z",
          r"Nested log-mel $-$ dB-z", r"Remove $>15$ kHz $-$ full")

def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

def signed(v: float) -> str:
    return f"{v:+.6f}"

def outputs() -> dict[Path, str]:
    content = SOURCE.read_bytes()
    if git_blob(content) != SOURCE_GIT_BLOB:
        raise ValueError("Source Git blob changed; re-evaluate before regenerating.")
    with SOURCE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 64:
        raise ValueError("Expected four contrast groups each with 16 rows.")
    omissions = ["contrast_id,excluded_condition,mean_diff_um"]
    summary = ["contrast_id,all_conditions_mean_um,omit_c7_mean_um,omit_c8_mean_um,n_a_lower,n_b_lower,c7_contribution_to_net_sum_percent"]
    table = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Contrast ($A-B$) & All 16 & Without C7 & Without C8 & $A$ lower & $B$ lower \\",
             r"\midrule"]
    info = {}
    for k, label in zip(KEYS, LABELS):
        group = sorted((x for x in rows if x["contrast_id"] == k),
                       key=lambda x: int(x["condition_id"]))
        if [int(x["condition_id"]) for x in group] != list(range(1,17)):
            raise ValueError(f"Unexpected condition IDs for {k}")
        diffs = [float(x["difference_um"]) for x in group]
        if any(abs(float(x["mae_a_um"]) - float(x["mae_b_um"]) - d) > 2e-9
               for x, d in zip(group, diffs)):
            raise ValueError(f"Difference arithmetic failed for {k}")
        tot = sum(diffs)
        all_mean, omit7, omit8 = tot / 16, (tot - diffs[6]) / 15, (tot - diffs[7]) / 15
        na, nb = sum(v < 0 for v in diffs), sum(v > 0 for v in diffs)
        share = 100 * diffs[6] / tot if k == "high_band_removed_minus_full" else None
        info[k] = (all_mean, omit7, omit8, share)
        summary.append(",".join([
            k, f"{all_mean:.9f}", f"{omit7:.9f}", f"{omit8:.9f}",
            str(na), str(nb), "" if share is None else f"{share:.2f}"
        ]))
        for j, v in enumerate(diffs, start=1):
            omissions.append(f"{k},{j},{(tot-v)/15:.9f}")
        table.append(f"{label} & {signed(all_mean)} & {signed(omit7)} & "
                     + f"{signed(omit8)} & {na} & {nb} " + r"\\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    a, b, c, d = (info[k] for k in KEYS)
    macro = [
        "% Derived from evidence/derived/primary_paired_condition_differences.csv",
        r"\newcommand{\InfluenceFusionNoEight}{" + signed(a[2]) + "}",
        r"\newcommand{\InfluenceFusionNoSeven}{" + signed(a[1]) + "}",
        r"\newcommand{\InfluenceNestedDBAll}{" + signed(b[0]) + "}",
        r"\newcommand{\InfluenceNestedDBNoEight}{" + signed(b[2]) + "}",
        r"\newcommand{\InfluenceNestedMelAll}{" + signed(c[0]) + "}",
        r"\newcommand{\InfluenceNestedMelNoEight}{" + signed(c[2]) + "}",
        r"\newcommand{\InfluenceBandNoSeven}{" + signed(d[1]) + "}",
        r"\newcommand{\InfluenceCSevenBandShare}{" + f"{d[3]:.2f}" + "}",
    ]
    return {
        ROOT / "evidence/derived/condition_influence_per_omission.csv": "\n".join(omissions) + "\n",
        ROOT / "evidence/derived/condition_influence_summary.csv": "\n".join(summary) + "\n",
        ROOT / "main/generated/condition_influence_table.tex": "\n".join(table) + "\n",
        ROOT / "main/generated/condition_influence_macros.tex": "\n".join(macro) + "\n",
    }

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path, body in outputs().items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != body:
                raise SystemExit(f"STALE or MISSING: {path.relative_to(ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8", newline="\n")
        print(("PASS " if args.check else "WROTE ") + str(path.relative_to(ROOT)))
    print("Source SHA256:", hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
