"""TASK-002 H2. Reproduce in a new empty directory by copying this file there."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

D = Path(__file__).parent
R = Path(sys.argv[1]) / 'evidence/runs/P2_lowfrf_20261213T081839Z'
spectra = pd.read_csv(R / 'spectra.csv', float_precision='round_trip')
folds = pd.read_csv(R / 'scores.csv', float_precision='round_trip')
cases = ['reference','loss01','loss04','soft','stiff','mesh3','step25']
blocks = list(range(1,17))
cohorts = {'core':[b for b in blocks if b not in (7,8,9)], 'all':blocks}
freq = np.arange(1000,3001)
models = ['measured','structural','flat']
cols = [m+'_db' for m in models]
assert set(spectra.scenario)==set(folds.scenario)==set(cases)
assert len(spectra)==len(cases)*len(blocks)*len(freq)
assert len(folds)==(13+16)*2*7*3 and set(folds.model)=={'flat','structural','empirical'}
assert folds.groupby('block').rpm.nunique().eq(1).all()
rpm = folds.groupby('block').rpm.first().to_dict()
assert set(rpm)==set(blocks) and set(rpm.values())=={20,40,60,80}
archive = folds.set_index(['scenario','cohort','split','block','model'],verify_integrity=True)
pairs = [('flat','structural'),('zero','structural'),('zero','flat')]
differences, results, errors = [], [], []
for scenario in cases:
    z = spectra[spectra.scenario==scenario].sort_values(['block','hz'])
    np.testing.assert_array_equal(z.block,np.repeat(blocks,len(freq)))
    np.testing.assert_array_equal(z.hz,np.tile(freq,len(blocks)))
    power = z[cols].to_numpy().reshape(16,len(freq),3)
    assert np.isfinite(power).all()
    if scenario=='reference':
        measured = power[:,:,0].copy()
    else:
        np.testing.assert_array_equal(power[:,:,0],measured)
    for cohort,ids in cohorts.items():
        for split in ['block','rpm']:
            for b in ids:
                tr = [i for i in ids if (i!=b if split=='block' else rpm[i]!=rpm[b])]
                fold = b if split=='block' else rpm[b]
                info = dict(scenario=scenario,cohort=cohort,split=split,fold=fold,
                            block=b,rpm=rpm[b])
                inputs = power[b-1]
                means = power[np.array(tr)-1].mean(axis=0)
                residual = inputs-means
                obs,ring,flat = residual.T
                original = {'structural':inputs[:,1],'flat':inputs[:,2],'empirical':means[:,0]}
                err = {}
                for model,path in original.items():
                    a = archive.loc[(scenario,cohort,split,b,model)]
                    assert int(a.fold)==fold and list(map(int,a.empirical_training_blocks.split()))==tr
                    err[model] = np.abs(inputs[:,0]-path).mean()
                    errors.append(abs(err[model]-a.mae_db))
                score = dict(structural=np.abs(obs-ring).mean(),flat=np.abs(obs-flat).mean(),
                             zero=np.abs(obs).mean())
                assert score['zero']==err['empirical']
                for j,model in enumerate(['structural','flat'],1):
                    delta = power[:,:,0]-power[:,:,j]
                    replay = np.abs(delta[b-1]-delta[np.array(tr)-1].mean(axis=0)).mean()
                    assert abs(replay-score[model])<1e-11
                row = dict(info,training_blocks=' '.join(map(str,tr)),bins=len(freq),
                           raw_structural_db=err['structural'],raw_flat_db=err['flat'],
                           **{k+'_db':v for k,v in score.items()})
                for control,candidate in pairs:
                    row[f'{control}_minus_{candidate}_db']=score[control]-score[candidate]
                row['beats_both']=score['structural']<min(score['flat'],score['zero'])
                results.append(row)
                if scenario=='reference':
                    differences.append(pd.DataFrame(dict(info,hz=freq,measured_delta_db=obs,
                                                 structural_delta_db=ring,flat_delta_db=flat)))
assert len(errors)==len(folds) and max(errors)<1e-11
a = pd.DataFrame(results)
d = pd.concat(differences,ignore_index=True)
assert len(d)==58*2001
base = a.query("scenario=='reference' and cohort=='core' and split=='block'")
assert [round(base[k].mean(),2) for k in ('raw_structural_db','raw_flat_db')]==[9.10,2.33]
print('Original MAE replay',len(errors),'comparisons, maximum absolute difference',max(errors))
print('Primary reference',base[['raw_structural_db','raw_flat_db']].mean())
def identifiers(index):
    return ' '.join(map(str,index))
sums, omissions = [], []
for key,g in a.groupby(['scenario','cohort','split'],sort=False):
    for control,candidate in pairs:
        info = dict(scenario=key[0],cohort=key[1],split=key[2],control=control,candidate=candidate)
        v = g.set_index('block')[f'{control}_minus_{candidate}_db']
        loo = pd.Series({b:v.drop(b).mean() for b in v.index})
        for b,change in loo.items():
            omissions.append(dict(info,omitted_block=b,gain_db=change))
        sums.append(dict(info,blocks=len(g),control_db=g[control+'_db'].mean(),
                         candidate_db=g[candidate+'_db'].mean(),gain_db=v.mean(),
                         wins=(v>0).sum(),losses=(v<0).sum(),ties=(v==0).sum(),
                         win_ids=identifiers(v.index[v>0]),loss_ids=identifiers(v.index[v<0]),
                         omit_min_db=loo.min(),omit_min_ids=identifiers(loo.index[loo==loo.min()]),
                         omit_max_db=loo.max(),omit_max_ids=identifiers(loo.index[loo==loo.max()])))
summary = pd.DataFrame(sums)
for f,t in [('spectral_differences',d),('h2_scores',a),('summary',summary),('omissions',pd.DataFrame(omissions))]:
    t.to_csv(D/(f+'.csv'),index=False,lineterminator='\n')
    print(f,t.shape)
print(summary.query("scenario=='reference'").to_string(index=False))
print(a.groupby(['scenario','cohort','split'],sort=False).agg(
      {'structural_db':'mean','flat_db':'mean','zero_db':'mean','beats_both':'sum'}).round(6).to_string())
