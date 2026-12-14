#!/usr/bin/env python3
"""Build target-only leave-one-condition-out baselines from the pinned targets.

No model training, network access, or test-target leakage: the constant prediction
for each outer fold is the mean/median of the other 15 conditions' targets.
This script is independent of the older upstream naive-baselines artifact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TARGET_SHA256 = 'bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4'


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def load_targets(root: Path) -> dict[int, list[float]]:
    target_file = root / 'evidence/source/final_evaluation_targets.csv'
    raw = target_file.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EXPECTED_TARGET_SHA256,
            'Target-file SHA-256 mismatch')
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    require(len(records) == 319, 'Expected 319 target records')
    expected = {(c, s) for c in range(1, 17) for s in range(1, 21)}
    expected.remove((1, 1))
    seen: set[tuple[int, int]] = set()
    groups: dict[int, list[float]] = {c: [] for c in range(1, 17)}
    for i, row in enumerate(records):
        c, s = int(row['condition_id']), int(row['sample_id'])
        require((c, s) in expected and (c, s) not in seen,
                f'Invalid or duplicate target identity C{c:02d}_S{s:02d}')
        require(int(row['evaluation_index']) == i, 'Wrong evaluation order')
        require(int(row['source_index']) == i + 1, 'Wrong source order')
        y = float(row['measured_ra_um'])
        require(math.isfinite(y) and y >= 0, 'Non-finite or negative target')
        seen.add((c, s))
        groups[c].append(y)
    require(seen == expected, 'Incomplete condition/sample coverage')
    return groups


def compute(groups: dict[int, list[float]]) -> tuple[list[dict], list[dict]]:
    require(len(groups) >= 2, 'At least two conditions are required')
    result: list[dict] = []
    summary: list[dict] = []
    # fmean uses math.fsum explicitly, keeping boundary rounding consistent
    # with the pinned floating-point baseline exports across Python versions.
    for name, statistic in [('mean', statistics.fmean),
                            ('median', statistics.median)]:
        errors: list[float] = []
        for condition in sorted(groups):
            test = groups[condition]
            train = [y for other, samples in groups.items()
                     if other != condition for y in samples]
            require(bool(test) and bool(train), 'Empty fold')
            prediction = statistic(train)
            error = statistics.fmean(abs(y - prediction) for y in test)
            errors.append(error)
            result.append({
                'baseline': name,
                'condition_id': condition,
                'n_train': len(train),
                'n_test': len(test),
                'prediction_um': prediction,
                'fold_mae_um': error,
            })
        summary.append({
            'baseline': name,
            'mean_condition_mae_um': statistics.fmean(errors),
            'median_condition_mae_um': statistics.median(errors),
            'max_condition_mae_um': max(errors),
            'n_conditions': len(groups),
            'n_samples': sum(map(len, groups.values())),
        })
    return result, summary


def csv_output(rows: list[dict], keys: list[str], digits: set[str]) -> str:
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=keys, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({key: f'{row[key]:.9f}' if key in digits else row[key] for key in keys})
    return out.getvalue()


def render_outputs(root: Path) -> dict[str, str]:
    per_condition, summary = compute(load_targets(root))
    require(len(per_condition) == 32, 'Expected 32 baseline-fold results')
    require(len(summary) == 2 and summary[0]['n_samples'] == 319,
            'Expected 16 folds for each baseline')
    with (root/'evidence/source/primary_results_logo15.csv').open(
            encoding='utf-8', newline='') as handle:
        main = list(csv.DictReader(handle))
    fixed = [r for r in main if r['experiment_id'] == 'rf-logo15-fixed-dbz-v1']
    require(len(fixed) == 1, 'Primary fixed RF summary missing or duplicated')
    fixed = fixed[0]
    with (root/'evidence/source/rf_logo15_fixed_dbz_fold_metrics.csv').open(
            encoding='utf-8', newline='') as handle:
        fold = list(csv.DictReader(handle))
    require(len(fold) == 16 and
            {int(r['test_condition']) for r in fold} == set(range(1, 17)),
            'Incomplete primary RF fold metrics')
    require(abs(statistics.mean(float(r['fold_mae']) for r in fold) -
                float(fixed['mean_mae'])) < 1e-12,
            'Primary RF mean does not match its 16-fold evidence')
    fmt = lambda number: f'{float(number):.5f}'
    lines = [
        '% Generated by scripts/build_logo_constant_baselines.py from the pinned 319-target file.',
        r'\begin{tabular}{@{}lrrr@{}}',
        r'\toprule',
        r'Predictor & Mean & Median & Maximum \\',
        r'\midrule',
    ]
    for label, row in [('Training-target mean', summary[0]),
                       ('Training-target median', summary[1])]:
        lines.append(f"{label} & {fmt(row['mean_condition_mae_um'])} & "
                     f"{fmt(row['median_condition_mae_um'])} & "
                     f"{fmt(row['max_condition_mae_um'])} " + r'\\')
    lines.append('Fixed fused dB-z RF & ' + ' & '.join(
        fmt(fixed[key]) for key in ('mean_mae','median_condition_mae','max_condition_mae')
    ) + ' ' + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    macros = [
        '% Generated by scripts/build_logo_constant_baselines.py.',
        r'\newcommand{\LOGOMeanBaselineMAE}{' + fmt(summary[0]['mean_condition_mae_um']) + '}',
        r'\newcommand{\LOGOMedianBaselineMAE}{' + fmt(summary[1]['mean_condition_mae_um']) + '}',
        r'\newcommand{\LOGOMedianBaselineMaximum}{' + fmt(summary[1]['max_condition_mae_um']) + '}',
    ]
    return {
        'evidence/derived/logo_constant_baselines_per_condition.csv':
            csv_output(per_condition,
                ['baseline','condition_id','n_train','n_test','prediction_um','fold_mae_um'],
                {'prediction_um','fold_mae_um'}),
        'evidence/derived/logo_constant_baselines_summary.csv':
            csv_output(summary,
                ['baseline','mean_condition_mae_um','median_condition_mae_um',
                 'max_condition_mae_um','n_conditions','n_samples'],
                {'mean_condition_mae_um','median_condition_mae_um','max_condition_mae_um'}),
        'main/generated/logo_constant_baselines_table.tex': '\n'.join(lines) + '\n',
        'main/generated/logo_constant_baselines_macros.tex': '\n'.join(macros) + '\n',
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check outputs without modifying files')
    args = parser.parse_args()
    try:
        for relative, text in render_outputs(ROOT).items():
            path = ROOT/relative
            if args.check:
                require(path.is_file() and path.read_text(encoding='utf-8') == text,
                        f'Missing or stale output: {relative}')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding='utf-8')
        print('PASS: 16 leave-one-condition-out constant baselines; target SHA-256 verified')
        return 0
    except (ValueError, KeyError, OSError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
