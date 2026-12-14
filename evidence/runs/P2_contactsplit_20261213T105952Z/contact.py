"""TASK-003 H3. Pass manuscript root as argument, working directory for outputs."""
import csv
import sys
from pathlib import Path
from itertools import product, combinations
import numpy as np

source = Path(sys.argv[1]) / 'evidence/runs/P2_bridge_20261213T005500Z'
eps = 1e-10
outcomes = ['Ra', 'V']


def read(name):
    with (source / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with open(Path(__file__).parent / (name + '.csv'), 'x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check(a, b):
    np.testing.assert_allclose(a, b, atol=1e-9, rtol=0, equal_nan=False)


def index(name, fields):
    rows = read(name)
    result = {tuple(row[k] for k in fields.split()): row for row in rows}
    assert len(result) == len(rows)
    return result


obs = index('observed', 'pass_key')
with np.load(source / 'operators.npz', allow_pickle=False) as op:
    ids = op['ids'].tolist()
    cases = op['case'].tolist()
    X = op['X']
assert len(obs) == 320 and not obs['1-01',]['Ra']
assert len(ids) == len(set(ids)) == 319
assert set(ids) == {k for k, in obs} - {'1-01'}
assert X.shape == (len(cases), 319, 2) and len(cases) == len(set(cases))
names = [m for m in cases if m.startswith('FE_') and '_3_' not in m]
assert names == [f'FE_{i}_{suffix}' for i in range(3)
                 for suffix in ['0_cut2', '200_cut2', '200_all2']]
X = X[[cases.index(m) for m in names]]
Y = np.array([[float(obs[k,][v]) for v in outcomes] for k in ids])
block, rpm = (np.array([float(obs[k,][v]) for k in ids]) for v in ('block', 'rpm'))
assert np.isfinite(Y).all() and np.isfinite(X).all()
fits = index('fits', 'scope split fold model')
training, choices, frozen = [], [], {}
pairs = list(product(range(9), repeat=2))
constraints = dict(joint=[p for p in pairs if p[0] == p[1]],
                   shared=[p for p in pairs if p[0] // 3 == p[1] // 3],
                   independent=pairs)

for scope, mask, n in [('core', ~np.isin(block, [7, 8, 9]), 259),
                       ('all', np.ones(len(ids), bool), 319)]:
    assert mask.sum() == n
    for split, group in [('block', block), ('rpm', rpm)]:
        for fold in np.unique(group[mask]):
            key = scope, split, str(fold)
            meta = dict(scope=scope, split=split, fold=fold)
            train = mask & (group != fold)
            held = np.unique(block[mask & ~train]).astype(int)
            assert not np.isin(block[train], held).any()
            y, x = Y[train], X[:, train]
            rows = [fits[key + (m,)] for m in names]

            def values(prefix):
                return np.array([[float(r[prefix + v]) for v in outcomes] for r in rows])

            mx, my, beta = map(values, ['meanX', 'mean', 'beta'])
            check(mx, x.mean(axis=1))
            check(my, np.tile(y.mean(axis=0), (9, 1)))
            dy = y - my[:, None]
            residual = dy - beta[:, None] * (x - mx[:, None])
            losses = np.abs(residual).mean(axis=1) / np.abs(dy).mean(axis=1)
            check(losses.mean(axis=1), [float(r['loss']) for r in rows])
            for i, m in enumerate(names):
                equiv = '|'.join(a for j, a in enumerate(names)
                                 if i != j and np.array_equal(X[i, :, 0], X[j, :, 0]))
                ties = [sum(abs(col - col[i]) <= eps) - 1 for col in losses.T]
                training.append(dict(**meta, model=m, n_train=len(y), lossRa=losses[i, 0],
                                     lossV=losses[i, 1], loss=losses[i].mean(),
                                     selected=rows[i]['selected'], equivalentRa=equiv,
                                     zeroRa=beta[i, 0] == 0, zeroV=beta[i, 1] == 0,
                                     tiesRa=ties[0], tiesV=ties[1]))
            selections = {}
            for selection, allowed in constraints.items():
                scores = {(i, j): (losses[i, 0] + losses[j, 1]) / 2 for i, j in allowed}
                a, b = min(scores, key=scores.get)
                best = scores[a, b]
                if selection == 'joint':
                    assert [r['selected'] for r in rows] == [str(i == a) for i in range(9)]
                selections[selection] = names[a], names[b]
                tied = '|'.join(f'{names[i]}/{names[j]}' for (i, j), val in scores.items()
                                if (i, j) != (a, b) and val - best <= eps)
                choices.append(dict(**meta, selection=selection, modelRa=names[a],
                                    modelV=names[b], loss=best, other_pairs_1e10=tied,
                                    exact_other=sum(v == best for v in scores.values()) - 1))
            frozen[key] = held, selections

assert len(frozen) == 37
assert {k for k, r in fits.items() if r['selected'] == 'True'} == {
    k + (s['joint'][0],) for k, (_, s) in frozen.items()}
# All choices fixed. Only archived held errors are used below.
errors = index('block_errors', 'scope split fold block model outcome')
archive = index('scores', 'scope split outcome model')
blocks, contrasts = [], []
for scope, split in product(['core', 'all'], ['block', 'rpm']):
    meta = dict(scope=scope, split=split)
    models = ['mean', 'progress', 'joint'] + names
    originals = {m: [] for m in models}
    methods = ['mean', 'progress', *constraints]
    data = {m: [] for m in methods}
    labels = []
    for key, (held, selections) in frozen.items():
        if key[:2] != (scope, split):
            continue
        for h in held:
            labels.append(h)
            for m in models:
                originals[m].append([float(errors[key + (str(h), m, v)]['mae']) for v in outcomes])
            for m in methods:
                if m in selections:
                    vals = [originals[c][-1][i] for i, c in enumerate(selections[m])]
                    if m == 'joint':
                        check(vals, originals[m][-1])
                else:
                    vals = originals[m][-1]
                row = [vals[0] * 1000, vals[1]]
                data[m].append(row)
                blocks.append(dict(**meta, fold=key[2], block=h, selection=m, Ra_nm=row[0], V=row[1]))
    assert len(labels) == len(set(labels)) == (13 if scope == 'core' else 16)
    for m in models:
        for v, col in zip(outcomes, np.array(originals[m]).T):
            rec = archive[scope, split, v, m]
            deleted = (col.sum() - col) / (len(col) - 1)
            check([col.mean(), col.sum(), len(col), col.min(), col.max(), deleted.min(), deleted.max()],
                  [float(rec[k]) for k in 'mean sum count min max min_deleted max_deleted'.split()])
    if (scope, split) == ('core', 'block'):
        assert np.round([np.mean(data[m], axis=0) for m in methods[1:3]], 3).tolist() == [
            [7.696, .288], [8.738, .366]]
    for ref, cand in combinations(methods, 2):
        for omit in [None, *labels]:
            keep = np.array(labels) != omit
            r, c = [np.array(data[m])[keep] for m in (ref, cand)]
            rr, rv = r.mean(axis=0)
            cr, cv = c.mean(axis=0)
            gr, gv = (r - c).mean(axis=0)
            if omit is None:
                full = np.array([gr, gv])
            contrasts.append(dict(**meta, omitted=omit, reference=ref, candidate=cand,
                                  n_blocks=len(r), reference_Ra_nm=rr, reference_V=rv,
                                  candidate_Ra_nm=cr, candidate_V=cv, gain_Ra_nm=gr, gain_V=gv,
                                  both_wins=((r - c > eps).all(axis=1)).sum(),
                                  both_improve=min(gr, gv) > eps,
                                  tiesRa=(abs(r[:, 0]-c[:, 0]) <= eps).sum(),
                                  tiesV=(abs(r[:, 1]-c[:, 1]) <= eps).sum(),
                                  reverseRa=min(abs(gr), abs(full[0])) > eps and gr*full[0] < 0,
                                  reverseV=min(abs(gv), abs(full[1])) > eps and gv*full[1] < 0))

write('training_losses', training)
write('choices', choices)
write('block_mae', blocks)
write('contrasts', contrasts)
