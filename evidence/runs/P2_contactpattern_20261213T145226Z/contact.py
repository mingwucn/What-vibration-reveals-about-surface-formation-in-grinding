"""TASK-004 D. Score saved trajectories only. python -B contact.py ROOT"""
from pathlib import Path
import sys, hashlib, json
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent
pins = json.loads((root/'research/handoffs/TASK_004_INPUTS.json').read_bytes())['jobs']['contact']
paths = {}
for path, pin in pins.items():
    data = (root/path).read_bytes()
    assert len(data)==pin['bytes'] and hashlib.sha256(data).hexdigest()==pin['sha256']
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==pin['blob']
    paths[Path(path).stem] = root/path

def read(name):
    return pd.read_csv(paths[name],float_precision='round_trip')

def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-9,equal_nan=False)

def save(rows,name):
    pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)

def centred(a):
    return np.zeros_like(a) if np.ptp(a)==0 else a-a.mean()

fold = ['scope','split','fold']
key = fold+['block','outcome','model']
obs = read('observed').set_index('pass_key')
assert obs.index.is_unique and list(obs[obs.Ra.isna()].index)==['1-01']
obs = obs.dropna(subset=['Ra'])
held = read('held')
models = ['joint','progress','settings','mean']
assert not held.model.str.startswith('FE_').any()
held = held[held.model.isin(models)].copy()
assert not held.duplicated(['scope','split','id','outcome','model']).any()
assert len(held)==(259+319)*16 and np.isfinite(held[['predicted','observed']]).all().all()
held['block'] = obs.loc[held.id,'block'].values
choices = read('choices').query("selection=='joint'").set_index(fold,verify_integrity=True)
fits = read('fits').query('selected').set_index(fold,verify_integrity=True)
loss = read('training_losses').query('selected').set_index(fold,verify_integrity=True)
assert len(fits)==len(choices)==len(loss)==37
ref = read('joint_components').set_index(key,verify_integrity=True)
assert len(ref)==464
rows,checks = [],[]
for idx,g in held.groupby(key):
    scope,split,f,b,o,m = idx
    z = obs[obs.block==b]
    assert scope=='all' or (scope=='core' and b not in (7,8,9))
    assert len(z)==(19 if b==1 else 20) and set(g.id)==set(z.index) and (z[split]==f).all()
    g = g.set_index('id').loc[z.index]
    check(g.observed,z[o])
    r = ref.loc[idx]
    t = fits.loc[idx[:3]]
    l = loss.loc[idx[:3]]
    c = choices.loc[idx[:3]]
    assert t.model==r.selected_case==l.model==c.modelRa==c.modelV
    check([t.betaRa,t.betaV,t.loss,t.loss],[r.betaRa,r.betaV,l.loss,c.loss])
    assert (t.betaRa==0)==l.zeroRa and (t.betaV==0)==l.zeroV
    scale = 1000 if o=='Ra' else 1
    y,p = g.observed.values*scale,g.predicted.values*scale
    x,h = centred(y),centred(p)
    a,d = np.sqrt(np.mean(x*x)),np.sqrt(np.mean(h*h))
    cosine = np.clip(np.mean(x*h)/(a*d),-1,1) if a*d else np.nan
    mag = (a-d)**2
    pat = 2*a*d*(1-cosine) if a*d else 0.
    err = y-p
    total = np.mean((x-h)**2)
    scores = dict(mae=np.mean(abs(err)),mse=np.mean(err**2),mean_sq=err.mean()**2,centred_mse=total)
    check(list(scores.values()),[r[k] for k in scores])
    check([mag+pat,total+err.mean()**2],[total,scores['mse']])
    zero = bool(l['zero'+o])
    if m in ('settings','mean') or (m=='joint' and zero):
        assert np.ptp(p)==0
    info = dict(zip(key,idx),unit=r.unit,n=len(z),rpm=r.rpm,selected_case=t.model,
                betaRa=t.betaRa,betaV=t.betaV,zeroRa=l.zeroRa,zeroV=l.zeroV,
                zero_beta=zero,exact_other=c.exact_other,other_pairs_1e10=c.other_pairs_1e10)
    rows.append(dict(info,**scores,observed_rms=a,predicted_rms=d,cosine=cosine,
                     constant_observed=a==0,constant_predicted=d==0,magnitude=mag,pattern=pat))
    checks.append(dict(info,rms_residual=total-mag-pat,archive_residual=total-r.centred_mse,
                       mse_residual=scores['mse']-scores['mean_sq']-total))
df=pd.DataFrame(rows)
assert len(df)==464
save(rows,'physical_trajectory_components')
save(checks,'identity_checks')
metrics = ['mae','mse','mean_sq','centred_mse','magnitude','pattern']
summary,contrasts,joint,strata=[],[],[],[]
old=read('h3_scores').set_index(['scope','split','reference','metric','outcome'])
for (s,k),g in df.groupby(['scope','split']):
    meta=dict(scope=s,split=k)
    for (o,m),v in g.groupby(['outcome','model']):
        assert v.n.sum()==(259 if s=='core' else 319)
        summary.append(dict(meta,outcome=o,model=m,unit=v.unit.iloc[0],blocks=len(v),pairs=v.n.sum(),
                            defined=v.cosine.count(),mean_cosine_defined=v.cosine.mean(),
                            **v[metrics+['observed_rms','predicted_rms']].mean().to_dict()))
    for refname in models[1:]:
        for metric in metrics:
            w=g.pivot(index='block',columns=['outcome','model'],values=metric)
            gains=w.xs(refname,axis=1,level=1)-w.xs('joint',axis=1,level=1)
            both=(gains>1e-9).all(axis=1)
            for block,row in gains.iterrows():
                r=g[(g.block==block)&(g.model=='joint')].iloc[0]
                joint.append(dict(meta,block=block,fold=r.fold,n=r.n,zeroRa=r.zeroRa,zeroV=r.zeroV,
                                  reference=refname,metric=metric,gain_Ra=row.Ra,gain_V=row.V,both_win=both[block]))
            for o in ['Ra','V']:
                if metric in metrics[:4]:
                    check(gains[o].mean(),old.loc[(s,k,refname,metric,o),'gain'])
                z=g[(g.outcome==o)&(g.model=='joint')].set_index('block')
                groups={'global':z.index}
                if refname=='progress':
                    groups.update(zero=z.index[z.zero_beta],nonzero=z.index[~z.zero_beta])
                for name,ids in groups.items():
                    info=dict(meta,reference=refname,candidate='joint',metric=metric,outcome=o,
                              unit=z.unit.iloc[0] if metric=='mae' else z.unit.iloc[0]+'^2',stratum=name)
                    for omit in [None,*ids]:
                        sel=ids[ids!=omit] if omit is not None else ids
                        v=gains.loc[sel,o]
                        results=dict(info,omitted=omit,blocks=len(sel),pairs=z.loc[sel,'n'].sum(),
                                     reference_mean=w.loc[sel,(o,refname)].mean(),joint_mean=w.loc[sel,(o,'joint')].mean(),
                                     gain=v.mean(),wins=(v>1e-9).sum(),losses=(v< -1e-9).sum(),ties=(abs(v)<=1e-9).sum(),
                                     both_wins=both.loc[sel].sum())
                        if name=='global': contrasts.append(results)
                        if refname=='progress' and omit is None:
                            strata.append(dict(results,block_ids=' '.join(map(str,sel)),
                                defined_joint=z.loc[sel,'cosine'].count(),defined_progress=g[(g.outcome==o)&(g.model=='progress')&g.block.isin(sel)].cosine.count()))
                        elif name!='global': contrasts.append(results)
a=pd.DataFrame(summary)
v=a.query("scope=='core' and split=='block'").set_index(['outcome','model'])
for o,expected,share in [('Ra',[7.696,8.738],76.1),('V',[.288,.366],98.4)]:
    u=v.loc[o]
    assert list(u.loc[['progress','joint'],'mae'].round(3))==expected
    delta=u.loc['joint',metrics]-u.loc['progress',metrics]
    assert round(100*delta.mean_sq/delta.mse,1)==share
save(summary,'physical_alignment')
save(strata,'calibration_strata')
save(contrasts,'physical_contrasts')
save(joint,'joint_outcomes')
print(a[a.model.isin(['progress','joint'])].to_string(index=False))
