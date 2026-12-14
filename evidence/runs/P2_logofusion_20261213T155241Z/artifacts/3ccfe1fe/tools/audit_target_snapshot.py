#!/usr/bin/env python3
"""Check the pinned target snapshot and the explicitly limited C7 prediction audit.

No training or remote access. Default: regenerate derived evidence. --check:
verify that source hashes and all generated files agree without writing files.
This is not the full 12-experiment prediction audit; use audit_prediction_bundle.py
for that. Source excerpts are never claimed to be complete upstream files.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = '270476cfb3823f74bae18a57ce8df583df099256'
TARGET_SHA256 = 'bb38470120d61894a7f5b83a800e343eb6edbc3529a4fc88fc21b0e636a221d4'
EXPERIMENT = 'rf-logo15-fixed-dbz-v1'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: str) -> float:
    number = float(value)
    require(math.isfinite(number), f'Non-finite number: {value}')
    return number


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def verify_sources(root: Path) -> dict:
    manifest = json.loads((root / 'evidence/target_snapshot_manifest.json').read_text())
    require(manifest['source_commit'] == SOURCE_COMMIT, 'Source commit mismatch')
    expected = {
        'evidence/source/final_evaluation_targets.csv': 'complete',
        'evidence/source/final_evaluation_targets_manifest.json': 'complete',
        'evidence/source/rf_logo15_fixed_dbz_condition7_excerpt.csv': 'excerpt',
        'evidence/source/rf_logo15_fixed_dbz_fold_metrics.csv': 'complete',
    }
    require(len(manifest['files']) == len(expected), 'Source manifest must list all four files')
    require({item['local_path'] for item in manifest['files']} == set(expected), 'Source manifest inventory mismatch')
    checked = []
    for item in manifest['files']:
        require(item['copy_kind'] == expected[item['local_path']], 'Incorrect full-file/excerpt classification')
        data = (root / item['local_path']).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        require(digest == item['sha256'], f"Digest mismatch: {item['local_path']}")
        if item['copy_kind'] == 'complete':
            blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
            require(blob == item['source_git_blob'], f"Git blob mismatch: {item['local_path']}")
        else:
            require(item['copy_kind'] == 'excerpt', 'Unknown copy type')
            require(item['source_lines_inclusive'] == [[1, 1], [121, 140]], 'Excerpt range mismatch')
        checked.append({'path': item['local_path'], 'copy_kind': item['copy_kind'], 'sha256': digest})
    target_bytes = (root / 'evidence/source/final_evaluation_targets.csv').read_bytes()
    require(hashlib.sha256(target_bytes).hexdigest() == TARGET_SHA256, 'Unexpected target vector')
    upstream = json.loads((root / 'evidence/source/final_evaluation_targets_manifest.json').read_text())
    require(upstream['sha256'] == TARGET_SHA256, 'Upstream target digest mismatch')
    require(upstream['n_evaluation_samples'] == 319, 'Upstream target count mismatch')
    require(upstream['excluded_sample'] == {'condition_id': 1, 'sample_id': 1}, 'Exclusion mismatch')
    return {'source_commit': SOURCE_COMMIT, 'files': checked}


def verify_targets(records: list[dict[str, str]]) -> dict[str, tuple[int, float]]:
    require(len(records) == 319, f'Expected 319 targets, got {len(records)}')
    targets: dict[str, tuple[int, float]] = {}
    expected = {(c, s) for c in range(1, 17) for s in range(1, 21)} - {(1, 1)}
    actual = set()
    for index, record in enumerate(records):
        c, s = int(record['condition_id']), int(record['sample_id'])
        require((c, s) in expected, f'Unexpected target identity {(c, s)}')
        require((c, s) not in actual, f'Duplicate target identity {(c, s)}')
        actual.add((c, s))
        require(int(record['evaluation_index']) == index, 'Evaluation-index mismatch')
        require(int(record['source_index']) == (c - 1) * 20 + s - 1, 'Source-index mismatch')
        require(int(record['source_index']) == index + 1, 'Source/evaluation-order mismatch')
        target = finite(record['measured_ra_um'])
        require(target >= 0, 'Negative measured roughness')
        targets[f'C{c:02d}_S{s:02d}'] = (c, target)
    require(actual == expected, 'Target identity coverage mismatch')
    return targets


def target_support(targets: dict[str, tuple[int, float]]) -> list[dict]:
    """Descriptive target support; not a prediction-time OOD detector."""
    output = []
    for condition in range(1, 17):
        test = [y for c, y in targets.values() if c == condition]
        train = [y for c, y in targets.values() if c != condition]
        lower, upper = min(train), max(train)
        distances = [max(lower - y, 0.0, y - upper) for y in test]
        output.append({
            'condition_id': condition, 'n_test': len(test), 'n_train': len(train),
            'test_min_um': min(test), 'test_mean_um': statistics.mean(test),
            'test_max_um': max(test), 'test_population_sd_um': statistics.pstdev(test),
            'train_min_um': lower, 'train_max_um': upper,
            'n_test_outside_training_target_range': sum(d > 0 for d in distances),
            'constant_leaf_rf_mae_lower_bound_um': statistics.mean(distances),
        })
    return output


def verify_c7(records: list[dict[str, str]], targets: dict[str, tuple[int, float]],
              expected_fold_mae: float) -> dict:
    require(len(records) == 20, f'C7 excerpt: expected 20 rows, got {len(records)}')
    require(math.isfinite(expected_fold_mae), 'Non-finite reference fold MAE')
    expected_ids = {f'C07_S{s:02d}' for s in range(1, 21)}
    seen, errors, predictions, measured = set(), [], [], []
    for record in records:
        sid = record['sample_id']
        require(sid in expected_ids and sid not in seen, f'Invalid or duplicate C7 pass: {sid}')
        seen.add(sid)
        require(record['experiment_id'] == EXPERIMENT, f'{sid}: wrong experiment')
        require(int(record['fold']) == 7 and int(record['test_condition']) == 7, f'{sid}: wrong fold')
        require(int(record['seed']) == 42, f'{sid}: wrong seed')
        require(record['model'] == 'RandomForestRegressor', f'{sid}: wrong model')
        y, prediction = finite(record['y_true']), finite(record['y_pred'])
        require(abs(y - targets[sid][1]) <= 3e-8, f'{sid}: target mismatch')
        error, signed = abs(y - prediction), prediction - y
        require(abs(error - finite(record['absolute_error'])) <= 1e-12, f'{sid}: error mismatch')
        require(abs(signed - finite(record['signed_error'])) <= 1e-12, f'{sid}: signed-error mismatch')
        errors.append(error); predictions.append(prediction); measured.append(y)
    require(seen == expected_ids, 'Incomplete C7 sample coverage')
    mae = statistics.mean(errors)
    require(abs(mae - expected_fold_mae) <= 1e-12, 'C7 excerpt/fold-metric mismatch')
    return {
        'experiment_id': EXPERIMENT, 'condition_id': 7, 'n_audited_predictions': 20,
        'n_underpredicted': sum(p < y for p, y in zip(predictions, measured)),
        'mean_measured_um': statistics.mean(measured),
        'mean_predicted_um': statistics.mean(predictions),
        'min_predicted_um': min(predictions), 'max_predicted_um': max(predictions),
        'mae_um': mae, 'mean_signed_error_um': statistics.mean([p-y for p,y in zip(predictions,measured)]),
        'scope': 'All 20 C7 predictions only; other primary passes and other experiment predictions remain unaudited here.',
    }


def csv_text(records: list[dict]) -> str:
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=list(records[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(records)
    return output.getvalue()


def render_outputs(root: Path) -> dict[str, str]:
    source_report = verify_sources(root)
    targets = verify_targets(read_rows(root / 'evidence/source/final_evaluation_targets.csv'))
    support = target_support(targets)
    fold_rows = read_rows(root / 'evidence/source/rf_logo15_fixed_dbz_fold_metrics.csv')
    match = [r for r in fold_rows if int(r['test_condition']) == 7]
    require(len(match) == 1, 'Missing or duplicate reference C7 fold')
    c7 = verify_c7(read_rows(root / 'evidence/source/rf_logo15_fixed_dbz_condition7_excerpt.csv'),
                   targets, finite(match[0]['fold_mae']))
    report = {
        'status': 'PASS: target snapshot and C7-only prediction audit',
        'sources': source_report, 'n_targets': 319, 'n_conditions': 16,
        'excluded_pass': 'C01_S01', 'condition_7_predictions': c7,
        'condition_7_target_support': support[6], 'condition_10_target_support': support[9],
        'interpretation': 'The bound applies to constant-leaf RF predictions constrained to the training-response range. It is not an error floor for extrapolating models, a physical explanation, or a target-blind alarm.',
        'not_performed': ['full 12-experiment samplewise audit', 'raw-cache identity audit', 'model retraining', 'primary uncertainty validation'],
    }
    table = [r'\begin{tabular}{@{}rrrrrr@{}}', r'\toprule',
             r'Condition & Test passes & Target mean & Train min & Train max & RF MAE bound \\', r'\midrule']
    for row in support:
        table.append(f"{row['condition_id']} & {row['n_test']} & {row['test_mean_um']:.5f} & {row['train_min_um']:.5f} & {row['train_max_um']:.5f} & {row['constant_leaf_rf_mae_lower_bound_um']:.5f} " + r'\\')
    table += [r'\bottomrule', r'\end{tabular}']
    macros = {
        'TargetSevenMean': support[6]['test_mean_um'],
        'TargetTenMean': support[9]['test_mean_um'],
        'TargetSevenMin': support[6]['test_min_um'],
        'TargetSevenMax': support[6]['test_max_um'],
        'TargetSevenTrainMax': support[6]['train_max_um'],
        'TargetSevenRFBound': support[6]['constant_leaf_rf_mae_lower_bound_um'],
        'TargetSevenPredictionMean': c7['mean_predicted_um'],
    }
    macro_text = '% Generated by scripts/audit_target_snapshot.py; micrometres.\n'
    macro_text += '\n'.join('\\newcommand{\\'+key+'}{'+f'{value:.5f}'+'}' for key,value in macros.items())+'\n'
    return {
        'evidence/target_audit_report.json': json.dumps(report, indent=2, allow_nan=False)+'\n',
        'evidence/derived/condition_target_support.csv': csv_text(support),
        'main/generated/condition_target_support_table.tex': '\n'.join(table)+'\n',
        'main/generated/target_support_macros.tex': macro_text,
    }


def generated_output_matches(relative: str, actual: str, expected: str) -> bool:
    """Keep generated text exact, except adjacent floats in the support CSV SD.

    Population SD can round to adjacent floats on different Python/platform
    builds. This exception never changes retained bytes: only that numeric token
    may vary. Every other character, including CSV structure, remains exact.
    Generated support rows contain unquoted numeric fields on single lines.
    """
    if relative != 'evidence/derived/condition_target_support.csv':
        return actual == expected
    actual_lines = actual.splitlines(keepends=True)
    expected_lines = expected.splitlines(keepends=True)
    if (len(expected_lines) < 2 or len(actual_lines) != len(expected_lines)
            or actual_lines[0] != expected_lines[0]):
        return False
    header = expected_lines[0].rstrip('\r\n').split(',')
    field = 'test_population_sd_um'
    if header.count(field) != 1:
        return False
    column = header.index(field)
    for actual_line, expected_line in zip(actual_lines[1:], expected_lines[1:]):
        actual_cells, expected_cells = actual_line.split(','), expected_line.split(',')
        if len(actual_cells) != len(header) or len(expected_cells) != len(header):
            return False
        actual_sd, expected_sd = actual_cells[column], expected_cells[column]
        actual_cells[column] = expected_sd
        if actual_cells != expected_cells:
            return False
        try:
            left, right = float(actual_sd), float(expected_sd)
        except ValueError:
            return False
        if not (math.isfinite(left) and math.isfinite(right) and left >= 0 and right >= 0):
            return False
        if left != right and math.nextafter(left, right) != right:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Fail if generated outputs are absent or stale; do not write.')
    args = parser.parse_args()
    try:
        outputs = render_outputs(ROOT)
        for relative, text in outputs.items():
            path = ROOT / relative
            if args.check:
                require(path.is_file() and generated_output_matches(relative, path.read_text(), text),
                        f'Missing or stale generated file: {relative}')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding='utf-8')
        print('PASS: 319 target identities; 20 C7 predictions; target-support arithmetic; generated evidence.')
        print('Scope: C7-only prediction audit, not the complete RF prediction bundle or retraining.')
        return 0
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
