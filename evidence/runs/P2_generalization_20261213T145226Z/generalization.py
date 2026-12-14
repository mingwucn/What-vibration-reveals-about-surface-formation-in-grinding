"""Reconcile archived pass-5 forecasts and decompose cohort and timing effects."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

D = '20239c3b414fc46dbf486774276b7beacfee8dc0'
ROOT = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Assertions required')


def blob(rev, path):
    return subprocess.check_output(['git', '-C', ROOT, 'cat-file', 'blob', rev+':'+path])


inventory = json.loads(blob(D, 'research/handoffs/TASK_004_INPUTS.json'))
paths = {}
for path, pin in inventory['jobs']['generalization'].items():
    raw = blob(D, path)
    assert raw == (ROOT/path).read_bytes() == blob(inventory['archive_commit'], path)
    assert pin['bytes'] == len(raw) and pin['sha256'] == hashlib.sha256(raw).hexdigest()
    assert pin['blob'] == hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if path.endswith('.csv'):
        assert Path(path).stem not in paths
        paths[Path(path).stem] = ROOT/path
print('verified pins', len(inventory['jobs']['generalization']))


def read(name):
    return pd.read_csv(paths[name], float_precision='round_trip', dtype={'seed':str})


def eq(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=False)


def ids(seq):
    return ' '.join(map(str, seq))


def selected(df):
    return df[df.design.isin(designs) & ((df.learner == 'ridge') & (df.seed == 'fixed') |
                (df.learner == 'forest') & (df.seed == 'ensemble') |
                (df.learner == 'lightgbm') & (df.seed == '42'))].copy()


def match(a, b, cols, metrics):
    assert len(a) == len(b)
    v = a.merge(b, on=cols, validate='1:1', suffixes=('', '_ref'))
    assert len(v) == len(a)
    for k in metrics:
        eq(v[k], v[k+'_ref'])
    return v


def unique_map(df, key, value):
    z = df[[key,value]].drop_duplicates()
    assert z[key].is_unique
    return dict(z.values.tolist())


designs = ['base','nested','stylus','stylusPlus']
metrics = 'mae_nm signed_nm mse_nm2 mean_nm2 within_nm2 slope_nm2 remainder_nm2'.split()
outer = 'scope split fold clock'.split()
key = outer + 'block learner seed design band_hz'.split()
pred = selected(read('predictions')).sort_values(key+['position']).reset_index(drop=True)
orig = selected(read('by_block'))
assert len(orig) == 75*2*3*4 and len(pred) == len(orig)*15
assert np.isfinite(pred[['predicted_nm','measured_nm']]).all().all()
assert pred.pass_key.tolist() == [f'{b}-{p:02}' for b,p in zip(pred.block,pred.position)]
assert not pred.duplicated(key[:-1]+['position']).any()
eq(pred.position, np.tile(np.arange(6,21),len(orig)))
truth = unique_map(pred,'pass_key','measured_nm')
link = read('linkage')
assert len(link) == 320 and link.pass_key.is_unique
assert link.loc[link.match_status=='contradictory','row'].tolist() == list(range(158,163))
assert len(truth) == 240
eq(link.set_index('pass_key').loc[list(truth),'archive_ra_um']*1000,list(truth.values()))
rpm = unique_map(orig,'block','rpm')
parts = read('pass5_by_block')
parts = parts[parts.clock != 'time']
rank = unique_map(parts,'block','rank')
assert set(rank.values()) == set(range(4,17))
# 7–9 fill ranks 1–3 as a group. Their internal sequence never enters an outer test.
blocks = set(range(1,17))
core = blocks - {7,8,9}
assert set(rank) == core
folds = []
sel = read('selection')
assert np.isfinite(sel.inner_mae).all()
for (scope,split,fold,clock),g in sel.groupby(outer):
    assert len(g) == g.band.nunique() == 6
    (r,) = g.drop(columns=['band','inner_mae']).drop_duplicates().to_dict('records')
    tr,te = (list(map(int,r[col].split())) for col in ['training_blocks','test_blocks'])
    assert len(set(tr+te)) == len(tr+te)
    eligible = core if scope == 'core' else blocks
    if split == 'forward':
        assert set(tr) == {b for b in eligible if rank.get(b,0)<fold} and len(tr)>=6
        assert te == [b for b in eligible if rank.get(b)==fold]
    else:
        assert set(tr+te)==eligible
        assert set(te) == ({fold} if split=='block' else {b for b in eligible if rpm[b]==fold})
    win = min(g.itertuples(),key=lambda z:(z.inner_mae,*map(int,z.band.split('-'))))
    assert win.band == r['chosen_hz']
    for b in te:
        folds.append(dict(**r,block=b,rpm=rpm[b],rank=rank.get(b,'')))
f = pd.DataFrame(folds)
assert len(f)==150 and not f.duplicated(['scope','split','clock','block']).any()
assert f.groupby(['scope','split','block'])['training_blocks'].nunique().eq(1).all()
assert f.groupby(['scope','split','block'])['test_blocks'].nunique().eq(1).all()
assert f.groupby(['scope','split','block'])['clock'].nunique().eq(2).all()

# Exact balanced 15-position arrays, no model evaluation.
x = np.arange(-7.,8.)
y = pred.measured_nm.to_numpy().reshape(-1,15)
yh = pred.predicted_nm.to_numpy().reshape(-1,15)
e = y-yh
s = pred[key].iloc[::15].reset_index(drop=True)
assert len(s)==len(pred[key].drop_duplicates()) and not s.duplicated(key[:-1]).any()
s['passes'] = 15
s['keys'] = [ids(row) for row in pred.pass_key.to_numpy().reshape(-1,15)]
s['mae_nm'] = abs(e).mean(1)
s['signed_nm'] = e.mean(1)
s['mse_nm2'] = (e**2).mean(1)
s['mean_nm2'] = s.signed_nm**2
ec = e-e.mean(1, keepdims=True)
s['within_nm2'] = (ec**2).mean(1)
projection = np.outer(ec@x/(x@x),x)
s['slope_nm2'] = (projection**2).mean(1)
s['remainder_nm2'] = ((ec-projection)**2).mean(1)
eq(s.mse_nm2,s.mean_nm2+s.within_nm2)
eq(s.within_nm2,s.slope_nm2+s.remainder_nm2)
s = s.merge(f, on=outer+['block'],validate='m:1')
assert (s.band_hz == np.where(s.design.isin(['nested','stylusPlus']),s.chosen_hz,'none')).all()
assert s.groupby(outer+['block']).size().eq(12).all()
match(s,orig,key+['passes','rpm'],metrics)
match(s[(s.scope=='core')&(s.learner=='ridge')],parts,outer+['block','design','rpm','keys','passes'],metrics)
hkey = ['scope','split','fold','block','rpm','method','timing']
h = s[(s.clock=='earlyClock')&(s.split!='forward')&s.design.isin(['base','nested'])].copy()
h['method'] = h.learner+'_'+h.design
h['timing'] = h.clock
rename = dict(mean_error_nm='signed_nm',squared_mean_nm2='mean_nm2',centred_mse_nm2='within_nm2',n='passes')
match(h,read('forecast_blocks').rename(columns=rename),hkey+['passes'],metrics[:5])
hh = read('h1_blocks').rename(columns=rename)
match(h,hh[hh.method.isin(h.method)],hkey+['passes'],['within_nm2'])
traj = read('trajectories')
pr = pred.copy()
pr['observed_centred_nm'] = (y-y.mean(1,keepdims=True)).ravel()
pr['predicted_centred_nm'] = (yh-yh.mean(1,keepdims=True)).ravel()
pr = pr.merge(h[key+['rpm','method','timing']],on=key,validate='m:1')
match(pr,traj[traj.method.isin(h.method)],hkey+['pass_key','position'],['observed_centred_nm','predicted_centred_nm'])
print('component checks',len(s),len(parts),len(h),len(pr))

# Compare saved controls and designs on identical held vectors.
ix = 'scope split fold block rpm learner seed'.split()
score = s.melt(id_vars=ix+['clock','design','passes','band_hz','chosen_hz'],
               value_vars=metrics,var_name='metric',value_name='value')
pair = []
for design, control in [('nested','base'),('stylus','base'),('stylusPlus','base'),('stylusPlus','stylus')]:
    a = score[score.design==design].copy()
    b = score[score.design==control].rename(columns={'value':'reference','design':'control','band_hz':'control_hz'})
    z = a.merge(b, on=ix+['clock','metric','passes','chosen_hz'], validate='1:1')
    assert len(z)==len(a)==len(b)
    z['gain'] = z.reference-z.value
    pair.append(z)
traj_pairs = pd.concat(pair,ignore_index=True)
block_scores = score.assign(control='none',quantity='score')
block_gains = traj_pairs.drop(columns=['value','reference','control_hz']).rename(columns={'gain':'value'}).assign(quantity='gain')
data = pd.concat([block_scores,block_gains],ignore_index=True)
units = ['learner','seed','quantity','design','control','metric']
timing_key = ['scope','split','fold','block','rpm','passes']+units
def compare(name, left, right, order, frame, cols, how='inner'):
    views = []
    for side in [left,right]:
        sub = frame[frame[name]==side][cols+['value','chosen_hz','band_hz']]
        views.append(sub.rename(columns={v:side+'_'+v for v in ['value','chosen_hz','band_hz']}))
    z = views[0].merge(views[1],how=how,on=cols,indicator=True,validate='1:1')
    z['support'] = z.pop('_merge').map({'both':'common','left_only':left+'_only','right_only':right+'_only'})
    z['band_changed'] = np.where(z.support=='common', (z[left+'_chosen_hz']!=z[right+'_chosen_hz']).astype(int), np.nan)
    z[order] = z[right+'_value']-z[left+'_value']
    return z

timing = compare('clock','index','earlyClock','early_minus_index',data,timing_key)
assert len(timing)*2==len(data)
timing['effect'] = np.where(timing.quantity=='score',-timing.early_minus_index,timing.early_minus_index)
timing['comparator_clock'] = 'index'
timing['clock'] = 'earlyClock'
common = compare('scope','core','all','all_minus_core',data,
                 ['split','fold','block','rpm','passes','clock']+units,'outer')
assert not (common.support=='core_only').any()
assert set(common.loc[(common.split=='forward')&(common.support=='all_only'),'block'])=={13,14,15}
assert set(common.loc[(common.split=='forward')&(common.support=='common'),'block'])=={16,6,5,4,2,3,1}
for split in ['block','rpm']:
    assert set(common.loc[(common.split==split)&(common.support=='all_only'),'block'])=={7,8,9}
    assert set(common.loc[(common.split==split)&(common.support=='common'),'block'])==core


def summary(v, label):
    n = len(v)
    out = {'n_'+label:n, label:np.mean(v)}
    if n > 1:
        omitted = (v.sum()-v)/(n-1)
        out[label+'_min_delete'] = omitted.min()
        out[label+'_max_delete'] = omitted.max()
        out[label+'_omit_min'] = v.index[omitted.argmin()]
        out[label+'_omit_max'] = v.index[omitted.argmax()]
    out[label+'_positive'] = (v>1e-9).sum()
    out[label+'_negative'] = (v< -1e-9).sum()
    out[label+'_ties'] = (v.abs()<=1e-9).sum()
    return out


decomp = []
ck = ['split','clock']+units
for levels,g in common.groupby(ck):
    row = dict(zip(ck,levels))
    g = g.sort_values('block').set_index('block')
    matched = g[g.support=='common']
    extra = g[g.support=='all_only']
    row['common_ids'] = ids(matched.index)
    row['all_only_ids'] = ids(extra.index)
    row['targets_common'] = len(matched)*15
    for v,label in [(matched.core_value,'C'),(matched.all_value,'U'),(matched.all_minus_core,'U_minus_C')]:
        row.update(summary(v,label))
    if row['split']!='forward':
        row.update(summary(extra.all_value,'X'))
        row.update(summary(g.all_value,'all'))
        row['all_minus_C'] = row['all']-row['C']
        row['common_term'] = 13/16*row['U_minus_C']
        row['extra_term'] = 3/16*(row['X']-row['C'])
        row['identity_residual'] = row['all_minus_C']-row['common_term']-row['extra_term']
        # Delete each ID from every side where it appears, then adjust weights.
        transfers = {}
        for omitted in g.index:
            a = g.drop(omitted)
            core_mean = a.core_value.mean()
            delta = a.all_value.mean()-core_mean
            delta_common = a.all_minus_core.mean()
            delta_extra = a[a.support=='all_only'].all_value.mean()-core_mean
            weight = a.core_value.count()/len(a)
            assert np.isclose(delta,weight*delta_common+(1-weight)*delta_extra,atol=1e-9,rtol=1e-9)
            transfers[omitted] = delta
        row.update({k:v for k,v in summary(pd.Series(transfers),'all_minus_C').items() if '_omit_' in k or '_delete' in k})
    decomp.append(row)
decomp = pd.DataFrame(decomp)
grouped = decomp[decomp.split!='forward']
eq(grouped.all_minus_C,grouped.common_term+grouped.extra_term)
eq(decomp.U-decomp.C,decomp.U_minus_C)

# One scored block at a time for every error, signed quantity and paired contrast.
ik = ['scope','split','clock']+units
rows = []
for kind,frame,col in [('level',data,'value'),('timing',timing,'effect')]:
    for levels,g in frame.groupby(ik):
        row = dict(zip(ik,levels))
        row['contrast'] = kind
        g = g.sort_values('block').set_index('block')
        assert g.index.is_unique and np.isfinite(g[col]).all()
        row['block_ids'] = ids(g.index)
        row['targets'] = len(g)*15
        row.update(summary(g[col],'estimate'))
        row['positive_ids'] = ids(g.index[g[col]>1e-9])
        row['negative_ids'] = ids(g.index[g[col]< -1e-9])
        row['tie_ids'] = ids(g.index[g[col].abs()<=1e-9])
        if kind=='timing':
            row['band_switch_ids'] = ids(g.index[g.band_changed==1])
        rows.append(row)
influence = pd.DataFrame(rows)

# Validate archived equal-block summaries, including paired omission ranges.
summary_key = 'scope split clock learner seed design control metric'.split()
ref = selected(read('summary'))
part = read('pass5_summary')
part = part[(part.clock!='time')&(part.design!='base')].assign(learner='ridge',seed='fixed',scope='core')
for arc,tab in [(ref,traj_pairs),(part,traj_pairs[(traj_pairs.learner=='ridge')&(traj_pairs.scope=='core')])]:
    z = tab[tab.metric.isin(arc.metric)].groupby(summary_key)[['reference','value','gain']].mean().reset_index()
    checked = match(z,arc,summary_key,['reference','value','gain'])
    controls = influence[(influence.contrast=='level')&(influence.quantity=='gain')]
    checked = checked.merge(controls,on=summary_key,validate='1:1')
    assert len(checked)==len(arc)
    for k in ['min_delete','max_delete','positive','negative','ties']:
        eq(checked[k],checked['estimate_'+k])
    eq(checked.blocks,checked.n_estimate)
    eq(checked.targets_x,checked.targets_y)
for scope,learner,expected in [('core','ridge',(8.378,6.359)),('core','forest',(7.320,7.353)),
                               ('core','lightgbm',(7.826,7.806)),('all','ridge',(50.075,76.250))]:
    v = s[(s.scope==scope)&(s.learner==learner)&(s.clock=='earlyClock')&(s.split=='block')]
    assert tuple(round(v[v.design==d].mae_nm.mean(),3) for d in ['base','nested'])==expected
print('validation passed',len(ref),len(part))
for name,frame in [('learner_components',s),('cohort_decomposition',decomp),('common_run_comparison',common),
                   ('timing_contrasts',timing),('trajectory_contrasts',traj_pairs),('influence_summary',influence)]:
    frame.to_csv(OUT/(name+'.csv'),index=False)
    print(name,len(frame))
print('Versions',sys.version,np.__version__,pd.__version__)
