"""TASK-004 C. Run a private copy with Python 3 and the manuscript Git checkout as argument."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Enable assertions for verification.")
root = Path(sys.argv[1])
out = Path(__file__).resolve().parent
D = '20239c3b414fc46dbf486774276b7beacfee8dc0'
print(platform.python_version(), np.__version__, pd.__version__)


def git(*args):
    return subprocess.check_output(['git', '-C', root, *args])


inventory = json.loads(git('cat-file', 'blob', D + ':research/handoffs/TASK_004_INPUTS.json'))
paths = {}
for path, pin in inventory['jobs']['structure'].items():
    raw = git('cat-file', 'blob', D + ':' + path)
    assert raw == (root/path).read_bytes() and pin['bytes'] == len(raw)
    assert pin['sha256'] == hashlib.sha256(raw).hexdigest()
    for commit in (D, inventory['archive_commit']):
        assert git('rev-parse', commit + ':' + path).decode().strip() == pin['blob']
    if path.endswith('.csv'):
        assert Path(path).stem not in paths
        paths[Path(path).stem] = root/path


def read(name, keys):
    df = pd.read_csv(paths[name], float_precision='round_trip')
    assert np.isfinite(df.select_dtypes('number').to_numpy()).all()
    return df.set_index(keys.split(), verify_integrity=True).sort_index()


def eq(x, y):
    np.testing.assert_allclose(x, y, atol=1e-9, rtol=1e-9, equal_nan=False)


def ids(seq):
    return ' '.join(map(str, seq))


scenarios = ['reference', 'loss01', 'loss04', 'soft', 'stiff', 'mesh3', 'step25']
blocks = list(range(1, 17))
cohorts = {'core': [i for i in blocks if i not in (7, 8, 9)], 'all': blocks}
group = 'scenario cohort split'
index = group + ' block'
spectra = read('spectra', 'scenario block hz')
raw = read('scores', index + ' model')
array_ref = read('spectral_differences', index + ' hz')
mae_ref = read('h2_scores', index)
summary_ref = read('summary', group + ' control candidate')
assert len(spectra) == 7*16*2001 and len(array_ref) == 58*2001
assert len(raw) == 1218 and len(mae_ref) == 406 and len(summary_ref) == 84
assert raw.groupby(level='block').rpm.nunique().eq(1).all()
speed = raw.groupby(level='block').rpm.first().to_dict()
assert set(speed.values()) == {20, 40, 60, 80}
freq = np.arange(1000, 3001)
names = ['measured', 'structural', 'flat']
models = ['structural', 'flat', 'zero']
pairs = [('flat', 'structural'), ('zero', 'structural'), ('zero', 'flat')]
metrics = ['mae_db', 'mse_db2', 'magnitude_db2', 'pattern_db2']
components, checks = [], []
for scenario in scenarios:
    frame = spectra.loc[scenario]
    assert frame.index.equals(pd.MultiIndex.from_product([blocks, freq]))
    curves = frame[[n+'_db' for n in names]].to_numpy().reshape(16, 2001, 3)
    relative = frame[names].to_numpy()
    eq(relative.reshape(16, 2001, 3).mean(1), np.ones((16, 3)))
    eq(curves.reshape(-1, 3), 10*np.log10(np.maximum(relative, 1e-12)))
    if scenario == 'reference':
        measured = curves[:, :, 0].copy()
    np.testing.assert_array_equal(measured, curves[:, :, 0])
    for cohort, pool in cohorts.items():
        for split in ['block', 'rpm']:
            groups = speed if split == 'rpm' else {i: i for i in pool}
            for block in pool:
                k = scenario, cohort, split, block
                fold = groups[block]
                train = [i for i in pool if groups[i] != fold]
                if split == 'rpm':
                    assert speed[block] not in {speed[i] for i in train}
                meta = dict(scenario=scenario, cohort=cohort, split=split, fold=fold,
                            block=block, rpm=speed[block], training_blocks=ids(train),
                            training_count=len(train), bins=len(freq))
                held = curves[block-1]
                mean = curves[np.array(train)-1].mean(axis=0)
                delta = held - mean
                x, ring, flat = delta.T
                ref = mae_ref.loc[k]
                assert all(ref[n] == meta[n] for n in ('training_blocks', 'fold', 'rpm', 'bins'))
                bin_error = None
                if scenario == 'reference':
                    grid = array_ref.loc[k]
                    assert np.array_equal(grid.index, freq)
                    assert grid.fold.eq(fold).all() and grid.rpm.eq(speed[block]).all()
                    recorded = grid[[n+'_delta_db' for n in names]].to_numpy()
                    eq(delta, recorded)
                    bin_error = np.max(np.abs(delta - recorded))
                scores = {}
                for model, y, original in zip(models, [ring, flat, np.zeros_like(x)],
                                               [held[:, 1], held[:, 2], mean[:, 0]]):
                    archived = raw.loc[k + ('empirical' if model == 'zero' else model,)]
                    assert archived.empirical_training_blocks == ids(train)
                    assert archived.rpm == speed[block] and archived.fold == fold
                    raw_mae = np.mean(np.abs(held[:, 0] - original))
                    eq(raw_mae, archived.mae_db)
                    if model != 'zero':
                        eq(raw_mae, ref['raw_'+model+'_db'])
                    a, b = np.sqrt(np.mean(np.square([x, y]), axis=1))
                    mse = np.mean((x-y)**2)
                    mae = np.mean(np.abs(x-y))
                    defined = bool(a > 0 and b > 0)
                    cosine = float(np.mean(x*y)/(a*b)) if defined else None
                    assert not defined or abs(cosine) <= 1+1e-12
                    mag = (a-b)**2
                    pattern = 2*a*b*(1-cosine) if defined else 0.
                    eq(mag + pattern, mse)
                    eq(mae, ref[model+'_db'])
                    scores[model] = mae
                    residual = mse - mag - pattern
                    components.append(dict(**meta, candidate=model, raw_mae_db=raw_mae,
                                           a_db=a, b_db=b, cosine=cosine, defined=defined,
                                           mae_db=mae, mse_db2=mse, magnitude_db2=mag,
                                           pattern_db2=pattern, identity_residual_db2=residual))
                    checks.append(dict(**meta, candidate=model, identity_residual_db2=residual,
                                       raw_mae_difference_db=raw_mae-archived.mae_db,
                                       delta_mae_difference_db=mae-ref[model+'_db'],
                                       reference_grid_max_abs_db=bin_error, block_replay_passed=True))
                for control, candidate in pairs:
                    eq(scores[control]-scores[candidate], ref[control+'_minus_'+candidate+'_db'])
                assert (scores['structural'] < min(scores['flat'], scores['zero'])) == ref.beats_both

df = pd.DataFrame(components)
summaries, contrasts, alignment = [], [], []
for key, part in df.groupby(group.split(), sort=False):
    meta = dict(zip(group.split(), key))
    frames = {m: part[part.candidate == m].set_index('block', verify_integrity=True) for m in models}
    for model, v in frames.items():
        assert list(v.index) == cohorts[meta['cohort']]
        averages = v[['raw_mae_db', 'a_db', 'b_db', 'cosine'] + metrics].mean().to_dict()
        eq(averages['mse_db2'], averages['magnitude_db2']+averages['pattern_db2'])
        alignment.append(dict(**meta, candidate=model, blocks=len(v), bins_per_block=len(freq),
                              defined_blocks=v.defined.sum(), negative_cosine_ids=ids(v.index[v.cosine < 0]),
                              **averages))
    for control, model in pairs:
        u, v = frames[control], frames[model]
        saved = summary_ref.loc[key + (control, model)]
        for metric in metrics:
            g = u[metric] - v[metric]
            omit = pd.Series({b: g.drop(b).mean() for b in g.index})
            tag = dict(**meta, control=control, candidate=model, metric=metric)
            for block, row in v.iterrows():
                contrasts.append(dict(**tag, block=block, fold=row.fold, rpm=row.rpm, bins=row.bins,
                                      training_blocks=row.training_blocks, control_error=u.at[block, metric],
                                      candidate_error=row[metric], gain=g[block], omitted_gain=omit[block]))
            entry = dict(**tag, blocks=len(g), control_error=u[metric].mean(),
                         candidate_error=v[metric].mean(), gain=g.mean(),
                         wins=(g>0).sum(), losses=(g<0).sum(), ties=(g==0).sum(),
                         win_ids=ids(g.index[g>0]), loss_ids=ids(g.index[g<0]), tie_ids=ids(g.index[g==0]),
                         omit_min=omit.min(), omit_max=omit.max(),
                         omit_min_ids=ids(g.index[omit==omit.min()]), omit_max_ids=ids(g.index[omit==omit.max()]),
                         reversal_ids=ids(g.index[(omit*g.mean())<0]))
            if metric == 'mae_db':
                for col in ['blocks','wins','losses','ties','win_ids','loss_ids','omit_min_ids','omit_max_ids']:
                    assert str(entry[col]) == ('' if pd.isna(saved[col]) else str(saved[col]))
                for col in ['control_error', 'candidate_error', 'gain', 'omit_min', 'omit_max']:
                    eq(entry[col], saved[col.replace('_error','')+'_db'])
            summaries.append(entry)
a = pd.DataFrame(alignment)
primary = a.query("scenario == 'reference' and cohort == 'core'")
raw_display = primary.raw_mae_db.iloc[:2].round(3).tolist()
assert raw_display[0] == 9.104
flat_raw = primary.raw_mae_db.iloc[1]
flat_display_pass = raw_display[1] == 2.334
print('Flat raw MAE quoted 2.334 dB, computed', repr(float(flat_raw)), 'directly rounded', raw_display[1], 'quote match', flat_display_pass)
for item in checks:
    if item['scenario'] == 'reference' and item['cohort'] == 'core' and item['candidate'] == 'flat':
        item.update(cohort_raw_flat_db=flat_raw, quoted_db=2.334, direct_round_db=raw_display[1], quote_matches=flat_display_pass)
assert primary.mae_db.round(3).tolist() == [2.699, 1.069, 0.977, 2.656, 1.113, 1.027]
for name, data in [('spectral_components', df), ('spectral_alignment', a),
                   ('structural_scenarios', summaries), ('spectral_contrasts', contrasts),
                   ('identity_checks', checks)]:
    frame = pd.DataFrame(data)
    frame.to_csv(out/(name+'.csv'), index=False, lineterminator='\n')
    print(name, len(frame))
print(a.query("scenario == 'reference'").to_string(index=False))
print(pd.DataFrame(checks)[["identity_residual_db2","raw_mae_difference_db","delta_mae_difference_db","reference_grid_max_abs_db"]].abs().max())
