"""TASK-002 H1. Use only archived predictions. Write beside this script in scratch."""
from pathlib import Path
from hashlib import sha256
import sys
import pandas as pd
import numpy as np

D=Path(__file__).resolve().parent
R=Path(sys.argv[1])/'evidence/runs'
def read(rel,digest):
    f=R/rel
    assert sha256(f.read_bytes()).hexdigest()==digest
    return pd.read_csv(f,float_precision='round_trip')

m=read('P2_pass5ml_20261213T081839Z/predictions.csv','e51baa03a218852eacfecffa50dd5f8d790bf2ca6db7a9034508effe4816e3f2')
s=read('P2_state_20261212T235052Z/state_oof.csv','e4192a9f5892159de0868301685dab88dc5e0b77571d95622b8cbd642a6dabe1')
seeds={'ridge':'fixed','forest':'ensemble','lightgbm':'42'}
hist=['turns','ring','heat','heat_load']
ml=[a+'_'+b for a in seeds for b in ('base','nested')]
m=m.loc[(m.clock=='earlyClock')&m.split.isin(['block','rpm'])&m.design.isin(['base','nested'])&(m.seed==m.learner.map(seeds))].copy()
m['method']=m.learner+'_'+m.design
s=s.loc[(s.duration==10)&s.model.isin(hist)&s.test.isin(['block','rpm'])].rename(columns={'test':'split','held':'fold','key':'pass_key','model':'method'})
s['scope']=s.scope.replace({'full':'all'})
keys=['scope','split','fold','block','pass_key']
for t in [m,s]:
    assert set(t.scope)=={'core','all'}
    assert np.array_equal(t.fold,t.fold.astype(int))
    t['fold']=t.fold.astype(int)
    assert not t.duplicated(keys+['method']).any()
    assert (t.loc[t.split=='block','block']==t.loc[t.split=='block','fold']).all()

def wide(t,col,methods):
    a=t.pivot(index=keys,columns='method',values=col)
    assert set(a.columns)==set(methods) and np.isfinite(a.values).all()
    return a[methods]
def observed(t,col,methods):
    a=wide(t,col,methods)
    assert a.nunique(axis=1).eq(1).all()
    return a.iloc[:,0]
a=wide(m,'predicted_nm',ml)
a['absolute']=observed(m,'measured_nm',ml)
b=1000*wide(s,'predicted',hist)
b['change']=1000*observed(s,'actual',hist)
assert a.index.equals(b.index)
u=a.join(b).reset_index()
u['position']=u.pass_key.str.split('-').str[-1].astype(int)
assert u.position.equals(m[m.method=='ridge_base'].set_index(keys).loc[a.index].position.reset_index(drop=True))
assert len(u)==870
u=u.sort_values(['scope','split','block','position'])
k=['scope','split','block','pass_key']
assert not u.duplicated(k).any()
for scope in ['core','all']:
    ids=set(range(1,17))-({7,8,9} if scope=='core' else set())
    for split in ['block','rpm']:
        q=u[(u.scope==scope)&(u.split==split)]
        assert set(q.block)==ids and q.pass_key.nunique()==len(ids)*15
        assert set(q.pass_key)=={f'{i}-{j:02}' for i in ids for j in range(6,21)}
        if split=='rpm':assert set(q.fold)=={20,40,60,80}
for col in ['absolute','change']:
    assert u.groupby('pass_key')[col].nunique().eq(1).all()
rpm=u[u.split=='rpm'].set_index('block').fold.to_dict()
assert (u[u.split=='rpm'].block.map(rpm)==u[u.split=='rpm'].fold).all()

def timing(name):
    if name in hist[2:]:return 'later_timestamps'
    if name in hist[:2]:return 'nominal_10s'
    if name=='zero':return 'zero_centred'
    return 'earlyClock'
trajectories=[]; blocks=[]; diagnostics=[]; absolute=[]
for (scope,split,block),g in u.groupby(['scope','split','block']):
    assert g.fold.nunique()==1 and len(g)==15
    meta=dict(scope=scope,split=split,fold=int(g.fold.iloc[0]),block=block,rpm=rpm[block])
    y=g.absolute.to_numpy()
    c=g.change.to_numpy()
    cy=y-y.mean()
    gap=np.ptp(y-c)
    assert gap<1e-8
    np.testing.assert_allclose(c-c.mean(),cy,atol=1e-8,rtol=0)
    diagnostics.append(dict(**meta,n=len(g),offset_nm=(y-c).mean(),offset_range_nm=gap))
    for method in ml+hist+['zero']:
        p=g[method].to_numpy() if method!='zero' else np.zeros(len(y))
        cp=p-p.mean()
        mse=np.mean((cy-cp)**2)
        assert np.isclose(mse,np.var(y-p),rtol=1e-11,atol=1e-8)
        row=dict(**meta,method=method,timing=timing(method))
        trajectories.append(pd.DataFrame(dict(**row,pass_key=g.pass_key,position=g.position,observed_centred_nm=cy,predicted_centred_nm=cp)))
        blocks.append(dict(**row,n=len(g),centred_mse_nm2=mse))
        if method in ml:
            err=y-p
            assert np.isclose(np.mean(err**2),mse+err.mean()**2,atol=1e-8,rtol=1e-11)
            absolute.append(dict(**row,n=len(g),mae_nm=np.mean(abs(err)),mse_nm2=np.mean(err**2),mean_error_nm=err.mean(),squared_mean_nm2=err.mean()**2,centred_mse_nm2=mse))

t=pd.DataFrame(blocks)
f=pd.DataFrame(absolute)
check=f.query("scope=='core' and split=='block'").groupby('method').mean(numeric_only=True)
assert round(check.mae_nm.ridge_base,3)==8.378 and round(check.mae_nm.ridge_nested,3)==6.359
assert round(check.centred_mse_nm2.lightgbm_base-check.centred_mse_nm2.lightgbm_nested,3)==2.962
print(check.to_string())
print('maximum offset range',max(d['offset_range_nm'] for d in diagnostics))
def ids_of(v):
    return ' '.join(map(str,v.index))
def contrast(scope,split,metric,ref,name,x,y):
    assert x.index.equals(y.index)
    gain=x-y
    omitted=(gain.sum()-gain)/(len(gain)-1)
    return dict(scope=scope,split=split,metric=metric,method=name,timing=timing(name),reference=ref,reference_timing=timing(ref),blocks=len(x),passes=15*len(x),value=y.mean(),reference_value=x.mean(),gain=gain.mean(),wins=int((gain>0).sum()),losses=int((gain<0).sum()),ties=int((gain==0).sum()),win_ids=ids_of(gain[gain>0]),loss_ids=ids_of(gain[gain<0]),min_delete=omitted.min(),min_omit_ids=ids_of(omitted[omitted==omitted.min()]),max_delete=omitted.max(),max_omit_ids=ids_of(omitted[omitted==omitted.max()]))
scores=[]; forecasts=[]
for (scope,split),g in t.groupby(['scope','split']):
    w=g.pivot(index='block',columns='method',values='centred_mse_nm2')
    assert w.notna().all().all()
    for name in ml+hist:
        refs=['zero']
        if name in ml:refs+=hist
        if name.endswith('_nested'):refs.append(name.replace('_nested','_base'))
        for ref in refs:scores.append(contrast(scope,split,'centred_mse_nm2',ref,name,w[ref],w[name]))
    for metric in ['mae_nm','mse_nm2','squared_mean_nm2','centred_mse_nm2']:
        z=f[(f.scope==scope)&(f.split==split)].pivot(index='block',columns='method',values=metric)
        for learner in seeds:
            ref=learner+'_base'; name=learner+'_nested'
            forecasts.append(contrast(scope,split,metric,ref,name,z[ref],z[name]))
print(t.pivot_table(index='method',columns=['scope','split'],values='centred_mse_nm2').round(5).to_string())
for file,frame in [('trajectories',pd.concat(trajectories)),('h1_scores',pd.DataFrame(scores)),('h1_blocks',t),('forecast_blocks',f),('forecast_scores',pd.DataFrame(forecasts)),('alignment',pd.DataFrame(diagnostics))]:
    print(file,frame.shape)
    frame.to_csv(D/(file+'.csv'),index=False)
