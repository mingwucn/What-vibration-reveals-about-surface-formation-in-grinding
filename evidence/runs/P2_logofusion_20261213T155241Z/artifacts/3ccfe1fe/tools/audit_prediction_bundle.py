#!/usr/bin/env python3
"""Strict, read-only audit of sample-level predictions from the pinned code commit.

Reads the pinned commit in an existing local computational checkout, or exact
manifest-verified source bytes in the public scientific export. No network,
checkout change, training or file write is performed. Combined CSV suites are
split by exact experiment_id; missing/incomplete data fail closed. The verified
arithmetic scope is recorded in evidence/full_prediction_audit_report.json.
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
import subprocess
import sys

COMMIT = '270476cfb3823f74bae18a57ce8df583df099256'
ROOT = Path(__file__).resolve().parents[1]
PREDICTION_FILES = {
    'rf-logo15-fixed-dbz-v1': 'rf_logo15_fixed_dbz_predictions.csv',
    'rf-logo15-nested-dbz-v1': 'nested_logo15_dbz_predictions.csv',
    'rf-logo15-nested-logmel-v1': 'nested_logo15_logmel_predictions.csv',
    'rf-logo15-nested-db-v1': 'nested_logo15_db_predictions.csv',
    **{f'rf-logo15-modality-{name}-v1': 'rf_logo15_modality_ablation_predictions.csv' for name in ('ae','vib','fusion')},
    **{f'rf-logo15-repr-{name}-v1': 'rf_logo15_modality_ablation_predictions.csv' for name in ('db','logmel')},
    **{f'rf-logo15-freq-{name}-v1': 'rf_logo15_freq_ablation_predictions.csv' for name in ('full','rm-gt15khz','rm-16-24khz')},
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def rows(data: bytes) -> list[dict[str,str]]:
    return list(csv.DictReader(io.StringIO(data.decode('utf-8'))))


def git_file(repo: Path, path: str) -> bytes:
    try:
        result = subprocess.run(['git','-C',str(repo),'show',f'{COMMIT}:{path}'],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        result = None
    if result is not None and result.returncode == 0:
        return result.stdout
    # Public exports contain selected original blobs, not private Git history.
    # The explicit source manifest is the only permitted fallback authority.
    manifest_path = repo/'reports/evidence/primary_source_manifest.json'
    if not manifest_path.is_file():
        if result is None:
            raise FileNotFoundError('Git is unavailable and no public source manifest exists')
        raise subprocess.CalledProcessError(result.returncode, result.args,
                                            result.stdout, result.stderr)
    relative = Path(path)
    require(not relative.is_absolute() and '..' not in relative.parts,
            f'Unsafe exported source path: {path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    require(manifest['source_commit'] == COMMIT, 'Exported source commit mismatch')
    records = [record for record in manifest['files'] if record['path'] == path]
    require(len(records) == 1, f'Expected one exported source identity for {path}')
    record = records[0]
    source = repo/relative
    require(not source.is_symlink() and source.is_file(), f'Missing exported source: {path}')
    data = source.read_bytes()
    require(len(data) == record['bytes'], f'Exported source size mismatch: {path}')
    require(hashlib.sha256(data).hexdigest() == record['sha256'],
            f'Exported source SHA-256 mismatch: {path}')
    blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    require(blob == record['source_git_blob'], f'Exported Git blob mismatch: {path}')
    return data


def verify_predictions(records: list[dict[str,str]], experiment_id: str,
                       targets: dict[str,tuple[int,float]], expected_mean: float) -> dict:
    selected = [r for r in records if r.get('experiment_id') == experiment_id]
    require(len(selected) == 319, f'{experiment_id}: expected 319 rows, got {len(selected)}')
    require(len(targets) == 319, 'Target vector must contain 319 unique pass IDs')
    seen: set[str] = set()
    errors: dict[int,list[float]] = {c:[] for c in range(1,17)}
    for record in selected:
        sid = record['sample_id']
        require(sid not in seen, f'{experiment_id}: duplicate pass {sid}')
        require(sid in targets, f'{experiment_id}: unknown pass {sid}')
        seen.add(sid)
        condition, target = targets[sid]
        require(int(record['test_condition']) == condition, f'{sid}: condition mismatch')
        require(int(record['fold']) == condition, f'{sid}: outer-fold mismatch')
        y, prediction = float(record['y_true']), float(record['y_pred'])
        require(math.isfinite(y) and math.isfinite(prediction), f'{sid}: non-finite output')
        # Targets were cast to float32 by the generating scripts.
        require(abs(y-target) <= 3e-8, f'{sid}: target mismatch beyond float32 tolerance')
        error = abs(y-prediction)
        require(abs(error-float(record['absolute_error'])) < 1e-12, f'{sid}: absolute-error mismatch')
        require(abs((prediction-y)-float(record['signed_error'])) < 1e-12, f'{sid}: signed-error mismatch')
        errors[condition].append(error)
    require(seen == set(targets), f'{experiment_id}: incomplete target identity coverage')
    for c, values in errors.items():
        require(len(values) == (19 if c == 1 else 20), f'{experiment_id}: condition {c} count mismatch')
    means = [statistics.mean(errors[c]) for c in range(1,17)]
    mean = statistics.mean(means)
    require(abs(mean-expected_mean) <= 1e-12, f'{experiment_id}: condition-mean mismatch')
    return {'experiment_id':experiment_id, 'samples':len(seen), 'conditions':16,
            'condition_mean_mae':mean, 'sample_weighted_mae':statistics.mean([e for v in errors.values() for e in v])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-repo', type=Path, required=True)
    args = parser.parse_args()
    try:
        target_bytes = git_file(args.code_repo, 'reports/evidence/tables/final_evaluation_targets.csv')
        manifest = json.loads(git_file(args.code_repo, 'reports/evidence/tables/final_evaluation_targets_manifest.json'))
        require(hashlib.sha256(target_bytes).hexdigest() == manifest['sha256'], 'Target CSV digest mismatch')
        targets = {}
        for r in rows(target_bytes):
            c, s = int(r['condition_id']), int(r['sample_id'])
            sid = f'C{c:02d}_S{s:02d}'
            require(sid not in targets, f'Duplicate target {sid}')
            targets[sid] = (c,float(r['measured_ra_um']))
        summaries = []
        for name in ('primary_results_logo15.csv','rf_logo15_freq_ablation.csv'):
            summaries += rows((ROOT/'evidence/source'/name).read_bytes())
        expected = {r['experiment_id']:float(r['mean_mae']) for r in summaries}
        require(set(expected) == set(PREDICTION_FILES), 'Summary/expected experiment inventory mismatch')
        cached = {}
        report = []
        for eid, filename in PREDICTION_FILES.items():
            if filename not in cached:
                cached[filename] = rows(git_file(args.code_repo, 'reports/evidence/predictions/'+filename))
            report.append(verify_predictions(cached[filename], eid, targets, expected[eid]))
        print(json.dumps({'source_commit':COMMIT,'experiments':report,'status':'PASS: sample-level arithmetic and target identity'}, indent=2))
        return 0
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1

if __name__ == '__main__':
    raise SystemExit(main())
