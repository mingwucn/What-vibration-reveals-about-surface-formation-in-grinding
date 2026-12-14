"""Replay saved EVD-018 forecasts. Run with python3 -B inspection.py ROOT."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent
SRC = ROOT / 'evidence/runs/P2_pass5ml_20261213T081839Z'
POS = range(6, 21)
SCOPES = {'all': set(range(1, 17)), 'core': set(range(1, 17)) - {7, 8, 9}}
SPLITS = ('forward', 'block', 'rpm')
if not __debug__:
    raise RuntimeError('Assertions required')
for path, spec in json.loads((ROOT/'research/handoffs/TASK_003_INPUTS.json').read_text())['jobs']['inspection'].items():
    raw = (ROOT/path).read_bytes()
    assert len(raw) == spec['bytes'] and hashlib.sha256(raw).hexdigest() == spec['sha256']
    assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == spec['blob']


def rows(name):
    with (SRC/(name + '.csv')).open(newline='') as f:
        yield from csv.DictReader(f)


def key(r):
    return r['scope'], r['split'], int(r['fold']), r['clock']


bands = defaultdict(list)
for r in rows('selection'):
    bands[key(r)].append(r)
members = {}
folds = {}
for k, group in bands.items():
    s, split, fold, clock = k
    assert len(group) == len({r['band'] for r in group}) == 6
    (tr, te), = {(r['training_blocks'], r['test_blocks']) for r in group}
    train, test = [list(map(int, x.split())) for x in (tr, te)]
    assert sorted(train + test) == sorted(set(train + test))
    assert set(train + test) <= SCOPES[s]
    if split != 'forward':
        assert set(train + test) == SCOPES[s]
    assert members.setdefault(k[:3], (train, test)) == (train, test)
    for b in test:
        assert folds.setdefault((s, split, b), fold) == fold
assert len(bands) == 2 * len(members)
# The first six all-scope training blocks precede every test, internal order unknown.
rank = {b: folds.get(('all', 'forward', b), 0) for b in SCOPES['all']}
for s, blocks in SCOPES.items():
    for split in SPLITS:
        expected = {b for b in blocks if split != 'forward' or rank[b] > (9 if s == 'core' else 6)}
        assert {b for a, t, b in folds if (a, t) == (s, split)} == expected
        if split == 'forward':
            assert len(expected) == len(blocks) - 6
            for b in expected:
                tr, te = members[s, split, rank[b]]
                assert te == [b] and set(tr) == {i for i in blocks if rank[i] < rank[b]}

ridge = ('ridge', 'fixed', 'earlyClock')
models = [(*ridge, d) for d in ('base', 'nested', 'stylus', 'stylusPlus')]
models.append(('ridge', 'fixed', 'index', 'base'))
models.extend((l, seed, 'earlyClock', d) for l, seed in [('lightgbm', '42'), ('forest', 'ensemble')]
              for d in ('base', 'nested'))
truth, measured, forecasts = {}, {}, {}
for r in rows('predictions'):
    s, split, fold, clock = key(r)
    b, p = int(r['block']), int(r['position'])
    assert folds[s, split, b] == fold and key(r) in bands
    assert p in POS and r['pass_key'] == f'{b}-{p:02}'
    y, f = float(r['measured_nm']), float(r['predicted_nm'])
    assert math.isfinite(y) and math.isfinite(f) and measured.setdefault((b, p), y) == y
    if split == 'block':
        assert truth.setdefault((s, b, p), y) == y
    model = r['learner'], r['seed'], clock, r['design']
    if model in models:
        k = s, split, b, model, p
        assert k not in forecasts
        forecasts[k] = f
assert len(forecasts) == len(folds)*15*len(models)
assert len(truth) == 29*15
summary = list(rows('summary'))
for split, expected in [('block', (8.378, 6.359)), ('forward', (7.958, 7.462))]:
    ref, = [r for r in summary if (r['scope'], r['split'], r['learner'], r['seed'], r['clock'],
                                r['design'], r['control'], r['metric']) ==
            ('core', split, *ridge, 'nested', 'base', 'mae_nm')]
    for model, target, col in zip(models, expected, ('reference', 'value')):
        errors = [abs(f-truth[s,b,p]) for (s,t,b,m,p), f in forecasts.items()
                  if s == 'core' and t == split and m == model]
        assert len(errors) == int(ref['targets']) == (105 if split == 'forward' else 195)
        assert round(mean(errors), 3) == target and abs(mean(errors)-float(ref[col])) < 1e-10


def cutoff(s, split, fold, pct):
    train = members[s, split, fold][0]
    v = sorted(truth[s,b,p] for b in train for p in POS)
    i, rem = divmod((len(v)-1)*pct, 100)
    return (v[i]*(100-rem) + v[i+1]*rem)/100


def schedule(pred, threshold, n, rule):
    width = 15 // n
    selected = []
    for start in range(6, 21, width):
        window = range(start, start + width)
        mid = start + width//2
        if rule == 'uniform':
            selected.append(mid)
        elif rule == 'first':
            selected.append(next((p for p in window if pred[p] > threshold), mid))
        else:
            selected.append(max(window, key=pred.get))
    return selected


def average(values):
    return mean(values) if values else None


def aggregate(group):
    delays = [r['delay'] for r in group if r['delay'] is not None]
    misses = sum(r['misses'] for r in group)
    highs = sum(r['high_passes'] for r in group)
    n = len(group)
    never = sum(r['status']=='never' for r in group)
    return dict(runs=n, targets=15*n, total_checks=sum(r['early_checks']+r['late_checks'] for r in group),
                high_passes=highs, misses=misses, detected_runs=len(delays), missed_runs=never,
                no_high_runs=n-never-len(delays), high_runs=never+len(delays),
                mean_delay=average(delays), mean_misses=misses/n,
                detection='evaluable' if highs else 'unevaluable')


def paired(group, ref, suffix):
    pairs = list(zip(group, ref))
    assert all((a['block'], a['threshold_nm']) == (b['block'], b['threshold_nm']) for a,b in pairs)
    ds = [a['misses']-b['misses'] for a,b in pairs]
    dt = [a['delay']-b['delay'] for a,b in pairs if None not in (a['delay'], b['delay'])]
    metrics = dict(delta_misses=sum(ds), delta_mean_misses=mean(ds),
                   delta_detected_runs=sum((a['status']=='detected')-(b['status']=='detected') for a,b in pairs),
                   same_schedule_runs=sum(a['positions']==b['positions'] for a,b in pairs),
                   fewer_misses_runs=sum(x<0 for x in ds), more_misses_runs=sum(x>0 for x in ds),
                   both_detected_runs=len(dt), delta_delay=average(dt))
    return {f'{k}_{suffix}': v for k,v in metrics.items()}


def emit(file, row):
    if file not in writers:
        writers[file] = csv.DictWriter(file, fieldnames=row.keys(), lineterminator='\n')
        writers[file].writeheader()
    writers[file].writerow(row)


def replay(s, split, pct, budget):
    blocks = sorted((b for a,t,b in folds if (a,t)==(s,split)), key=lambda b: folds[s,split,b])
    uniform = ('none','none','none','uniform')
    groups = {}
    for model in [uniform]+models:
        learner, seed, clock, design = model
        early = 4 if design.startswith('stylus') else 0
        late = int(budget[-1]) - (early if budget == 'total5' else 0)
        for rule in (['uniform'] if model == uniform else ['first','max']):
            group = groups[model,rule] = []
            common = dict(scope=s, split=split, percentile=pct, budget=budget, learner=learner,
                          seed=seed, clock=clock, design=design, rule=rule, early_checks=early, late_checks=late)
            for b in blocks:
                fold = folds[s,split,b]
                threshold = cutoff(s,split,fold,pct)
                pred = {p:forecasts[s,split,b,model,p] for p in POS} if model != uniform else {}
                selected = schedule(pred, threshold, late, rule)
                meta = dict(common, fold=fold, block=b, threshold_nm=threshold)
                highs = [p for p in POS if truth[s,b,p] > threshold]
                found = [p for p in selected if p in highs]
                for p in POS:
                    emit(schedule_file, dict(meta, pass_key=f'{b}-{p:02}', position=p, predicted_nm=pred.get(p),
                        selected=int(p in selected), measured_nm=truth[s,b,p], high=int(p in highs),
                        missed=int(p in highs and p not in selected)))
                row = dict(meta, positions=' '.join(map(str,selected)), high_passes=len(highs),
                           misses=len(highs)-len(found), status='detected' if found else 'never' if highs else 'no_high',
                           delay=found[0]-highs[0] if found else None)
                emit(run_file, row)
                group.append(row)
            base = (learner,seed,'earlyClock','base')
            for omit in [None]+blocks:
                def keep(m, r=rule):
                    return [x for x in groups[m,r] if x['block'] != omit]
                scored = keep(model)
                result = dict(common, omitted_block=omit, **aggregate(scored))
                result.update(paired(scored, keep(uniform,'uniform'), 'uniform'))
                for name, comparator, applicable in [('base',base,model != uniform),
                    ('stylus',(*ridge,'stylus'), design=='stylusPlus')]:
                    comparison = paired(scored, keep(comparator) if applicable else scored, name)
                    result.update(comparison if applicable else dict.fromkeys(comparison))
                emit(summary_file, result)


writers = {}
with (OUT/'inspection_schedule.csv').open('w',newline='') as schedule_file, \
     (OUT/'inspection_runs.csv').open('w',newline='') as run_file, \
     (OUT/'inspection_summary.csv').open('w',newline='') as summary_file:
    for s in SCOPES:
        for split in SPLITS:
            for pct in (90,80):
                for budget in ('late3','late1','late5','total5'):
                    replay(s,split,pct,budget)
print('Inspection replay complete')
