#!/usr/bin/env python3
"""Verify and summarize condition-paired differences from the six pinned prediction files.

Requires an authorised local VibeGrinding checkout with the pinned commit.
No training or network access. The independent primary sample-level audit remains
available in audit_prediction_bundle.py; here all twelve experiments are verified
against the pinned 319-target vector before any paired summaries are generated.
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

import audit_prediction_bundle as audit

ROOT = Path(__file__).resolve().parents[1]
BLOBS = {
    'rf_logo15_fixed_dbz_predictions.csv': '320449ec03969899da57c0dd4b7e3a93ec1e0ac4',
    'nested_logo15_dbz_predictions.csv': '49c62a0c883bdc93d3fc0e7aabd58fce7fbd0727',
    'nested_logo15_db_predictions.csv': '3dfea834ffb979329365bd618707ddf6493bd3ab',
    'nested_logo15_logmel_predictions.csv': 'd771e3e5bbab3d9e0f065918e3dec4207d543a31',
    'rf_logo15_modality_ablation_predictions.csv': '6485edb9ef8f8410d172fe97014fb68281ad257c',
    'rf_logo15_freq_ablation_predictions.csv': 'f3d1268173f8f47346f823f0a70a0e069b5fae50',
}
CONTRASTS = [
    ('vib_minus_fusion', r'Vibration only $-$ fusion',
     'rf-logo15-modality-vib-v1', 'rf-logo15-fixed-dbz-v1'),
    ('nested_db_minus_dbz', r'Nested dB $-$ nested dB-z',
     'rf-logo15-nested-db-v1', 'rf-logo15-nested-dbz-v1'),
    ('nested_logmel_minus_dbz', r'Nested log-mel $-$ nested dB-z',
     'rf-logo15-nested-logmel-v1', 'rf-logo15-nested-dbz-v1'),
    ('high_band_removed_minus_full', r'Remove $>15$ kHz $-$ full',
     'rf-logo15-freq-rm-gt15khz-v1', 'rf-logo15-freq-full-v1'),
]


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def verified_predictions(code_repo: Path) -> dict[str, list[dict]]:
    target_bytes = audit.git_file(code_repo, 'reports/evidence/tables/final_evaluation_targets.csv')
    original = (ROOT/'evidence/source/final_evaluation_targets.csv').read_bytes()
    require(target_bytes == original, 'Pinned target source differs from manuscript snapshot')
    targets = {}
    for r in audit.rows(target_bytes):
        condition, sample = int(r['condition_id']), int(r['sample_id'])
        key = f'C{condition:02d}_S{sample:02d}'
        require(key not in targets, 'Duplicate target ID')
        targets[key] = (condition,float(r['measured_ra_um']))
    require(len(targets) == 319, 'Target vector must contain 319 passes')

    summary = {}
    for name in ('primary_results_logo15.csv','rf_logo15_freq_ablation.csv'):
        for r in audit.rows((ROOT/'evidence/source'/name).read_bytes()):
            require(r['experiment_id'] not in summary, 'Duplicate summary experiment')
            summary[r['experiment_id']] = float(r['mean_mae'])
    require(set(summary) == set(audit.PREDICTION_FILES), 'Primary experiment inventory mismatch')
    collected = {}
    for filename, expected_sha in BLOBS.items():
        content = audit.git_file(code_repo, 'reports/evidence/predictions/'+filename)
        blob = hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
        require(blob == expected_sha, f'Unexpected upstream source file {filename}')
        collected[filename] = audit.rows(content)
    output = {}
    for eid,filename in audit.PREDICTION_FILES.items():
        records = collected[filename]
        audit.verify_predictions(records,eid,targets,summary[eid])
        selected = [r for r in records if r['experiment_id'] == eid]
        require(all(r['model'] == 'RandomForestRegressor' and int(r['seed']) == 42
                    for r in selected), f'Unexpected model/seed for {eid}')
        output[eid] = selected
    return output


def fold_mae(records: list[dict]) -> list[float]:
    grouped = {c: [] for c in range(1,17)}
    for row in records:
        c = int(row['test_condition'])
        require(1 <= c <= 16, 'Test condition outside 1..16')
        grouped[c].append(abs(float(row['y_true'])-float(row['y_pred'])))
    require(all(len(vals) == (19 if c==1 else 20) for c,vals in grouped.items()),
            'Incomplete fold in primary prediction source')
    return [statistics.mean(grouped[c]) for c in range(1,17)]


def compute_pairs(predictions: dict[str,list[dict]]) -> tuple[list[dict],list[dict]]:
    per_condition,summary = [],[]
    for slug,_label,eid_a,eid_b in CONTRASTS:
        a,b=fold_mae(predictions[eid_a]),fold_mae(predictions[eid_b])
        differences = [x-y for x,y in zip(a,b)]
        for i, diff in enumerate(differences):
            per_condition.append({'contrast_id':slug,'condition_id':i+1,
                'mae_a_um':a[i],'mae_b_um':b[i],'difference_um':diff})
        summary.append({'contrast_id':slug,
            'experiment_a':eid_a,'experiment_b':eid_b,
            'mean_diff_um':statistics.mean(differences),
            'median_diff_um':statistics.median(differences),
            'n_a_lower':sum(d<0 for d in differences),
            'n_b_lower':sum(d>0 for d in differences),
            'n_tied':sum(d==0 for d in differences),
            'n_conditions':16})
    require(len(per_condition)==64 and len(summary)==4, 'Incomplete paired evidence')
    return per_condition,summary


def csv_text(rows: list[dict],keys: list[str],numeric: set[str]) -> str:
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n')
    writer.writeheader()
    for r in rows:
        writer.writerow({k:f'{r[k]:.9f}' if k in numeric else r[k] for k in keys})
    return f.getvalue()


def render_outputs(code_repo: Path) -> dict[str,str]:
    perf,stats=compute_pairs(verified_predictions(code_repo))
    require(stats[0]['n_a_lower']==9 and stats[0]['n_b_lower']==7,
            'Unexpected vibration/fusion condition counts')
    fmt=lambda x:f'{x:+.5f}'
    table=[
        '% Generated by scripts/build_primary_paired_evidence.py from pinned primary predictions.',
        r'\begin{tabular}{@{}lrrrr@{}}',
        r'\toprule',
        r'Contrast: A $-$ B & Mean $\Delta$ & Median $\Delta$ & A lower & B lower \\',
        r'\midrule',
    ]
    for (_slug,label,_a,_b),r in zip(CONTRASTS,stats):
        table.append(f"{label} & {fmt(r['mean_diff_um'])} & {fmt(r['median_diff_um'])} & "
                     f"{r['n_a_lower']} & {r['n_b_lower']} " + r'\\')
    table += [r'\bottomrule',r'\end{tabular}']
    macros=[
        '% Generated by scripts/build_primary_paired_evidence.py.',
        r'\newcommand{\VibrationWinsConditions}{'+str(stats[0]['n_a_lower'])+'}',
        r'\newcommand{\FusionWinsConditions}{'+str(stats[0]['n_b_lower'])+'}',
        r'\newcommand{\MedianPairedVibMinusFusion}{'
        + f"{stats[0]['median_diff_um']:.5f}" + '}',
    ]
    return {
      'evidence/derived/primary_paired_condition_differences.csv':
        csv_text(perf,['contrast_id','condition_id','mae_a_um','mae_b_um','difference_um'],
            {'mae_a_um','mae_b_um','difference_um'}),
      'evidence/derived/primary_paired_comparison_summary.csv':
        csv_text(stats,['contrast_id','experiment_a','experiment_b','mean_diff_um',
            'median_diff_um','n_a_lower','n_b_lower','n_tied','n_conditions'],
            {'mean_diff_um','median_diff_um'}),
      'main/generated/primary_paired_comparisons_table.tex':'\n'.join(table)+'\n',
      'main/generated/primary_paired_macros.tex':'\n'.join(macros)+'\n',
    }


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-repo',required=True,type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    try:
        for relative,content in render_outputs(args.code_repo).items():
            path=ROOT/relative
            if args.check:
                require(path.is_file() and path.read_text(encoding='utf-8')==content,
                        f'Stale or missing output: {relative}')
            else:
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(content,encoding='utf-8')
        print('PASS: twelve pinned prediction suites audited; four condition-paired contrasts generated')
        return 0
    except (ValueError, KeyError, OSError) as e:
        print(f'FAIL: {e}',file=sys.stderr)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
