"""TASK-002 H3. Usage: python -B joint.py MANUSCRIPT_ROOT [FRESH_OUTPUT]."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

base = Path(sys.argv[1]) / 'evidence/runs/P2_bridge_20261213T005500Z'
out = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent
out.mkdir(parents=True, exist_ok=True)
def load(name):
    return pd.read_csv(base / (name+'.csv'), float_precision='round_trip')

obs = load('observed')
fits = load('fits')
held = load('held')
models = ['joint','progress','settings','mean']
metrics = ['mae','mse','mean_sq','centred_mse']
fold_key = ['scope','split','fold']
assert len(obs)==320 and obs.pass_key.is_unique
assert obs.pass_key.tolist()==[f'{b}-{p:02}' for b in range(1,17) for p in range(1,21)]
assert (obs.block == np.repeat(range(1,17),20)).all()
assert (obs.position == np.tile(range(1,21),16)).all()
assert obs.loc[obs.Ra.isna(),'pass_key'].tolist()==['1-01']
np.testing.assert_allclose(obs.V,np.log(np.linalg.norm(obs[['Xrms','Yrms','Zrms']],axis=1)),rtol=0,atol=1e-12)
obs = obs.dropna(subset=['Ra']).set_index('pass_key')
fits = fits[fits.selected].set_index(fold_key)
assert fits.index.is_unique and len(fits)==37 and (fits.betaV>=0).all()
assert fits.model.str.startswith('FE_').all() and not fits.model.str.contains('_3_').any()
held = held[held.model.isin(models)]
assert len(held)==(259+319)*2*4*2
assert not held.duplicated(['scope','split','model','outcome','id']).any()
assert np.isfinite(held[['predicted','observed']]).all().all()
rows = []
for scope,n in [('core',259),('all',319)]:
    o = obs if scope=='all' else obs[~obs.block.isin([7,8,9])]
    assert len(o)==n
    for split in ['block','rpm']:
        for outcome,scale,unit in [('Ra',1000.,'nm'),('V',1.,'ln_RMS')]:
            t = held[(held.scope==scope)&(held.split==split)&(held.outcome==outcome)]
            v = t.pivot(index='id',columns='model',values='predicted')
            assert set(v.index)==set(o.index) and v.notna().all().all()
            assert np.array_equal(t.fold,o.loc[t.id,split])
            np.testing.assert_allclose(t.observed,o.loc[t.id,outcome],rtol=0,atol=1e-12)
            for block,g in o.groupby('block'):
                f = int(g[split].iloc[0])
                assert g[split].nunique()==1
                fit = fits.loc[scope,split,f]
                assert len(g)==(19 if block==1 else 20)
                y = g[outcome].to_numpy()*scale
                hats = v.loc[g.index]*scale
                np.testing.assert_allclose(hats['mean'],fit['mean'+outcome]*scale,atol=1e-12,rtol=0)
                if fit['beta'+outcome]==0:
                    np.testing.assert_array_equal(hats.joint,hats['mean'])
                for model in models:
                    p = hats[model].to_numpy()
                    if model in ['mean','settings']:
                        assert np.ptp(p)<1e-11
                    e = y-p
                    # Subtract constants exactly for flat predictions before computing shape.
                    centered = (y-y.mean()) - (p-p.mean() if np.ptp(p)>0 else 0.)
                    mae,mse,bias,shape = abs(e).mean(),np.mean(e**2),e.mean()**2,np.mean(centered**2)
                    np.testing.assert_allclose([mse,shape],[bias+shape,np.var(e)],rtol=1e-12,atol=1e-12)
                    rows.append(dict(scope=scope,split=split,fold=f,block=block,
                        wheel_m_s=g.wheel.iloc[0],rpm=int(g.rpm.iloc[0]),depth_um=g.depth.iloc[0],
                        n=len(g),outcome=outcome,unit=unit,model=model,selected_case=fit.model,
                        betaRa=fit.betaRa,betaV=fit.betaV,zero_betaV=bool(fit.betaV==0),
                        observed_mean=y.mean(),predicted_mean=p.mean(),signed_error=e.mean(),
                        mae=mae,mse=mse,mean_sq=bias,centred_mse=shape))
c = pd.DataFrame(rows)
assert len(c)==464
for target,expected in [('Ra',[7.696,8.738]),('V',[.288,.366])]:
    z=c.query('scope=="core" and split=="block" and outcome==@target')
    np.testing.assert_array_equal(z.groupby('model').mae.mean().loc[['progress','joint']].round(3),expected)
c.to_csv(out/'joint_components.csv',index=False)

def ids(v):
    return ' '.join(map(str,v))
def contrasts(g,reference,metric):
    t = g.pivot(index='block',columns=['outcome','model'],values=metric)
    return t.xs(reference,axis=1,level=1)-t.xs('joint',axis=1,level=1)

wins,scores,strata = [],[],[]
for (scope,split),g in c.groupby(['scope','split'],sort=False):
    a = g.query('model=="joint" and outcome=="Ra"').set_index('block').sort_index()
    for ref in models[1:]:
        for metric in metrics:
            gain = contrasts(g,ref,metric)
            assert a.index.equals(gain.index)
            both = (gain>0).all(axis=1)
            for b,d in gain.iterrows():
                r = a.loc[b]
                wins.append(dict(scope=scope,split=split,reference=ref,metric=metric,block=b,
                    fold=r.fold,wheel_m_s=r.wheel_m_s,rpm=r.rpm,depth_um=r.depth_um,n=r.n,
                    zero_betaV=r.zero_betaV,gain_Ra=d.Ra,gain_V=d.V,both_win=bool(both[b])))
            for target in ['Ra','V']:
                v = g[g.outcome==target].pivot(index='block',columns='model',values=metric)
                d = gain[target]
                loo = pd.Series({b:d.drop(b).mean() for b in d.index})
                key = dict(scope=scope,split=split,reference=ref,metric=metric,outcome=target)
                scores.append(dict(**key,blocks=len(d),pairs=a.n.sum(),joint=v.joint.mean(),
                    control=v[ref].mean(),gain=d.mean(),wins=(d>0).sum(),ties=(d==0).sum(),
                    win_ids=ids(d[d>0].index),both_wins=both.sum(),both_ids=ids(both[both].index),
                    min_delete=loo.min(),min_omit_ids=ids(loo[loo==loo.min()].index),
                    max_delete=loo.max(),max_omit_ids=ids(loo[loo==loo.max()].index)))
                for zero,u in a.groupby('zero_betaV'):
                    ix = u.index
                    strata.append(dict(**key,zero_betaV=zero,folds=u.fold.nunique(),blocks=len(ix),
                        block_ids=ids(ix),joint=v.joint.loc[ix].mean(),control=v[ref].loc[ix].mean(),
                        gain=d.loc[ix].mean(),wins=(d.loc[ix]>0).sum(),both_wins=both.loc[ix].sum()))
s = pd.DataFrame(scores)
s.to_csv(out/'h3_scores.csv',index=False)
pd.DataFrame(wins).to_csv(out/'joint_wins.csv',index=False)
pd.DataFrame(strata).to_csv(out/'slope_strata.csv',index=False)
print(s.query("reference=='progress' or metric=='mae'").round(6).to_string(index=False))
