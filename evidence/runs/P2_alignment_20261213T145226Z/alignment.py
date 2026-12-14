"""TASK-004 A. Exhaustive scoring of frozen forecasts on hypothetical maps."""
import csv
import hashlib
import itertools
import json
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Enable assertions")
ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent
D = '20239c3b414fc46dbf486774276b7beacfee8dc0'
print(platform.python_version(), np.__version__)


def git(*args):
    return subprocess.check_output(['git', '-C', ROOT, *args])


inventory = 'research/handoffs/TASK_004_INPUTS.json'
raw = git('show', D+':'+inventory)
assert raw == (ROOT/inventory).read_bytes()
files = {}
for path, spec in json.loads(raw)['jobs']['alignment'].items():
    file = ROOT/path
    data = git('show', D+':'+path)
    assert git('rev-parse', D+':'+path).decode().strip() == spec['blob']
    assert file.read_bytes() == data and len(data) == spec['bytes']
    assert hashlib.sha256(data).hexdigest() == spec['sha256']
    files[file.name] = file


def rows(name):
    with files[name+'.csv'].open(newline='', encoding='utf8') as f:
        yield from csv.DictReader(f)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9, equal_nan=False)


def ids(row):
    return row['scope'], row['split'], int(row['fold']), int(row['block'])


def model(row):
    if row['clock'] == 'earlyClock' and row['seed'] == seeds[row['learner']]:
        return row['learner']+'_'+row['design']


def unique(items):
    result = {}
    for key, value in items:
        assert key not in result, key
        result[key] = value
    return result


# Membership, measurement and schedule identity.
seeds = dict(ridge='fixed', forest='ensemble', lightgbm='42')
models = [l+'_'+d for l in seeds for d in ('base', 'nested')]
rules = ['uniform', 'base', 'nested']
obs = unique((r['pass_key'], 1000*float(r['archive_ra_um'])) for r in rows('linkage')
             if r['match_status'] != 'excluded')
assert len(obs) == 319 and '1-01' not in obs
members = defaultdict(list)
for r in rows('selection'):
    if r['clock'] == 'earlyClock':
        members[r['scope'], r['split'], int(r['fold'])].append(r)
folds = {}
for (s, t, f), bands in members.items():
    assert len(bands) == len({r['band'] for r in bands}) == 6
    (tr, te, band), = {(r['training_blocks'], r['test_blocks'], r['chosen_hz']) for r in bands}
    train, test = [list(map(int, a.split())) for a in (tr, te)]
    assert len(train+test) == len(set(train+test))
    blocks = set(range(1, 17)) - ({7, 8, 9} if s == 'core' else set())
    assert set(train+test) <= blocks
    if t != 'forward':
        assert set(train+test) == blocks
    for b in test:
        assert (s, t, b) not in folds
        folds[s, t, b] = f, band, train
assert len(folds) == 75
rank = {b: folds.get(('all', 'forward', b), [0])[0] for b in range(1, 17)}
for (s, t, b), (f, band, train) in folds.items():
    if t == 'forward':
        assert rank[b] == f and set(train) == {
            k for k in rank if (s, 'block', k) in folds and rank[k] < f}
    if t == 'block':
        assert f == b
pred = unique(((ids(r), model(r), int(r['position'])), r)
              for r in rows('predictions') if model(r) in models)
scores = unique(((ids(r), model(r)), r) for r in rows('by_block') if model(r) in models)
assert len(pred) == 15*len(scores) == 75*6*15
centred = unique(((ids(r), r['method']), float(r['centred_mse_nm2']))
                 for r in rows('h1_blocks') if r['method'] in models)
history = unique(((ids(r), r['method'], int(r['position'])),
                  [float(r['observed_centred_nm']), float(r['predicted_centred_nm'])])
                 for r in rows('trajectories') if r['method'] in models)
assert len(history) == len(centred)*15 == 58*6*15


def late(rows_in):
    for r in rows_in:
        if r['budget'] == 'late3' and r['percentile'] == '90' and (
            r['design'] == 'uniform' or
            (r['rule'] == 'first' and model(r) in models[:2])):
            yield r


schedule = unique(((ids(r), r['design'], int(r['position'])), r)
                  for r in late(rows('inspection_schedule')))
inspected = unique(((ids(r), r['design']), r) for r in late(rows('inspection_runs')))
assert len(schedule) == len(inspected)*15 == 75*3*15

# Map IDs 0, 1..14, 15..986, then two matched offset comparisons.
pos = np.arange(6, 21)
maps, families = [], []
for n in range(8):
    for edges in itertools.combinations(range(14), n):
        if any(j == i+1 for i, j in zip(edges, edges[1:])):
            continue
        p = pos.copy()
        for i in edges:
            p[i], p[i+1] = p[i+1], p[i]
        maps.append((pos, p))
        families.append(('identity' if n == 0 else 'single' if n == 1 else 'multiple', n))
assert len({tuple(p) for _, p in maps}) == len(maps) == 987
for step in (-1, 1):
    a = pos[1:] if step == -1 else pos[:-1]
    maps.extend([(a, a), (a, a+step)])
    families.extend([('matched_identity', ''), ('offset', '')])


def label(seq):
    return ' '.join(map(str, seq))


handles = []


def output(name, header):
    handle = (OUT/(name+'.csv')).open('w', newline='', encoding='utf8')
    handles.append(handle)
    writer = csv.writer(handle, lineterminator='\n')
    writer.writerow(header.split())
    return writer.writerow


scenarios = output('alignment_scenarios', 'map family swaps forecast_positions measured_positions')
for i, ((a, b), (family, n)) in enumerate(zip(maps, families)):
    scenarios([i, family, n, label(a), label(b)])
prefix = 'scope split fold block '
runs = output('alignment_by_run', prefix + 'map support model mae_nm squared_mean_nm2 centred_nm2 rank_mae gain_mae_nm gain_squared_mean_nm2 gain_centred_nm2')
inspection = output('inspection_alignment', prefix + 'map support schedule threshold_nm check_positions checks highs misses status delay_passes')
checks = output('invariance_checks', prefix + 'model maps measured_mean_nm squared_mean_nm2 max_mean_change_nm max_squared_mean_change_nm2 max_mse_residual_nm2 evd020_delta_nm2')
bounds = output('alignment_bounds', 'scope split blocks support family metric control candidate identity lower upper reversal lower_maps upper_maps blocks_in_order identity_rank lower_rank upper_rank')
cohorts = defaultdict(list)
metrics = ['mae_nm', 'squared_mean_nm2', 'centred_nm2']
for (s, t, b), (f, band, train) in sorted(folds.items()):
    key = s, t, f, b
    keys = [f'{b}-{p:02}' for p in pos]
    a = np.array([[pred[key, m, p] for p in pos] for m in models])
    y = np.array([float(r['measured_nm']) for r in a[0]])
    check(y, [obs[k] for k in keys])
    forecast = np.array([[float(r['predicted_nm']) for r in v] for v in a])
    assert np.isfinite(y).all() and np.isfinite(forecast).all()
    for i, (m, v) in enumerate(zip(models, a)):
        assert [r['pass_key'] for r in v] == keys
        assert {r['band_hz'] for r in v} == ({band} if i%2 else {'none'})
        check(y, [float(r['measured_nm']) for r in v])
        if t == 'rpm':
            assert f == int(scores[key, m]['rpm'])
        if t != 'forward':
            check(np.column_stack([y-y.mean(), forecast[i]-forecast[i].mean()]),
                  [history[key, m, p] for p in pos])
    threshold = float(inspected[key, 'uniform']['threshold_nm'])
    masks = []
    for i, rule in enumerate(rules):
        entries = [schedule[key, rule, p] for p in pos]
        assert [r['pass_key'] for r in entries] == keys
        check(y, [float(r['measured_nm']) for r in entries])
        check(threshold, [float(r['threshold_nm']) for r in entries])
        if i:
            check(forecast[i-1], [float(r['predicted_nm']) for r in entries])
        mask = np.array([r['selected'] == '1' for r in entries])
        assert mask.sum() == 3 and label(pos[mask]) == inspected[key, rule]['positions']
        masks.append(mask)
    out = []
    for start, end in [(0, 987), (987, 989), (989, 991)]:
        support = maps[start][0]
        truth = y[np.stack([q-6 for _, q in maps[start:end]])]
        err = truth[:, None, :] - forecast[None, :, support-6]
        mse = (err**2).mean(-1)
        vals = np.stack([abs(err).mean(-1), err.mean(-1)**2,
                         ((err-err.mean(-1, keepdims=True))**2).mean(-1)], axis=2)
        check(mse, vals[:, :, 1]+vals[:, :, 2])
        if start == 0:
            check(truth.mean(1), y.mean())
            check(vals[:, :, 1], np.broadcast_to(vals[0, :, 1], vals[:, :, 1].shape))
            for i, m in enumerate(models):
                row = scores[key, m]
                check(vals[0, i], [float(row[col]) for col in ['mae_nm', 'mean_nm2', 'within_nm2']])
                delta = ''
                if t != 'forward':
                    check(vals[0, i, 2], centred[key, m])
                    delta = vals[0, i, 2]-centred[key, m]
                checks([*key, m, 987, y.mean(), vals[0, i, 1],
                        max(abs(truth.mean(1)-y.mean())), max(abs(vals[:, i, 1]-vals[0, i, 1])),
                        max(abs(mse[:, i]-vals[:, i, 1]-vals[:, i, 2])), delta])
        ranks = (vals[:, None, :, 0] < vals[:, :, None, 0]-1e-9)
        same = np.arange(6)[:, None]%2 == np.arange(6)%2
        ranks = 1+(ranks*same).sum(-1)
        for i, m in enumerate(models):
            diff = vals[:, i-1]-vals[:, i] if i%2 else None
            for j, v in enumerate(vals[:, i]):
                runs([*key, j+start, len(support), m, *v, ranks[j, i],
                      *(diff[j] if i%2 else ['', '', ''])])
        high = truth > threshold
        totals = high.sum(1)
        extra = []
        for rule, mask in zip(rules, masks):
            at = mask[support-6]
            selected = label(support[at])
            detected = high & at
            misses = totals-detected.sum(1)
            any_hit = detected.any(1)
            delay = detected.argmax(1)-high.argmax(1)
            status = np.where(any_hit, 'detected', np.where(totals, 'never', 'no_high'))
            extra.extend([totals, misses, any_hit, status == 'never', np.full(len(high), at.sum())])
            for j in range(len(high)):
                lag = int(delay[j]) if any_hit[j] else ''
                if start+j == 0:
                    old = inspected[key, rule]
                    assert [str(v) for v in [totals[j], misses[j], status[j], lag]] == [
                        old[k] for k in ['high_passes', 'misses', 'status', 'delay']]
                inspection([*key, start+j, len(support), rule, threshold, selected, at.sum(),
                            totals[j], misses[j], status[j], lag])
        out.append(np.column_stack([vals.reshape(len(truth), -1), *extra]))
    cohorts[s, t].append((b, np.vstack(out)))

# Cohort extrema. Each witness vector supplies one index map per block.
for (s, t), group in sorted(cohorts.items()):
    blocks, arrays = zip(*group)
    data = np.stack(arrays)
    n = len(blocks)
    ii = np.arange(n)
    assert np.isfinite(data).all()
    assert n == (13 if s == 'core' else 16)-(6 if t == 'forward' else 0)
    if s == 'core' and t in ('block', 'forward'):
        expected = [8.378, 6.359] if t == 'block' else [7.958, 7.462]
        check(np.round(data[:, 0, [0, 3]].mean(0), 3), expected)
        check(data[:, 0, [19, 24, 29]].sum(0), [19, 20, 22] if t == 'block' else [3]*3)
        check(data[:, 0, [18, 23, 28]].sum(0), [24]*3 if t == 'block' else [3]*3)
        if t == 'forward':
            check(data[:, 0, [22, 27, 32]].sum(0), [21]*3)

    def ranking(ids, design):
        k = np.arange(design, 6, 2)
        mae = data[ii, ids][:, k*3].mean(0)
        return label(1+(mae[:, None] > mae+1e-9).sum(1))

    def summarize(metric, control, candidate, value, design=None):
        for family, ref, start, end in [
                ('all_maps', 0, 0, 987), ('single_each', 0, 1, 15),
                ('up_to_one_each', 0, 0, 15), ('one_total', 0, 1, 15),
                ('minus_one', 987, 988, 989), ('plus_one', 989, 990, 991)]:
            v = value[:, start:end]
            ids = [np.full(n, ref)]
            for select in (np.argmin, np.argmax):
                if family == 'one_total':
                    i, j = np.unravel_index(select(v-value[:, :1]), v.shape)
                    pick = np.zeros(n, int)
                    pick[i] = start+j
                else:
                    pick = start+select(v, axis=1)
                ids.append(pick)
            x, lo, hi = [value[ii, k].mean() for k in ids]
            reversal = '' if not control else int((x > 1e-9 and lo < -1e-9) or
                                                  (x < -1e-9 and hi > 1e-9))
            ranks = [ranking(k, design) for k in ids] if design is not None else ['']*3
            bounds([s, t, n, len(maps[ref][0]), family, metric, control, candidate,
                    x, lo, hi, reversal, label(ids[1]), label(ids[2]), label(blocks), *ranks])

    for j, metric in enumerate(metrics):
        for i, m in enumerate(models):
            v = data[:, :, 3*i+j]
            summarize(metric, '', m, v, i%2 if j == 0 else None)
            if i%2:
                summarize(metric, models[i-1], m, data[:, :, 3*i+j-3]-v)
            if j == 0:
                for k in range(i%2, i, 2):
                    summarize(metric, models[k], m, data[:, :, 3*k]-v, i%2)
    for j, metric in enumerate(['highs', 'misses', 'detected', 'never', 'checks']):
        for i, rule in enumerate(rules):
            v = data[:, :, 18+5*i+j]
            summarize(metric, '', rule, v)
            for k in range(i):
                summarize(metric, rules[k], rule, data[:, :, 18+5*k+j]-v)
for file in handles:
    file.close()
print('All checks passed')
