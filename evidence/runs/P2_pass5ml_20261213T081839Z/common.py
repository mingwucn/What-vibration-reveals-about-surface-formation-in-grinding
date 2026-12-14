from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(sys.argv[0]).resolve().parent
R=Path(sys.argv[1])/'evidence/runs'
P=R/'P2_mssp_20261213T010500Z'
x=pd.read_csv(R/'P2_bridge_20261213T005500Z/observed.csv')
c=pd.read_csv(R/'P2_history_20261212T233438Z/clock.csv')
assert x.pass_key.tolist()==[f'{b}-{p:02}' for b in range(1,17) for p in range(1,21)]
assert c.pass_key.is_unique and set(c.pass_key)==set(x.pass_key)
assert np.array_equal(c.set_index('pass_key').loc[x.pass_key].block_id,x.block)
assert np.array_equal(x.position,np.tile(np.arange(1,21),16)) and np.allclose(x.turns,x.position*x.rpm)
rank=c.groupby('block_id').global_rank.min().rank().astype(int).to_dict()
rpm=x.groupby('block').rpm.first().astype(int).to_dict()
def ids(scope):return sorted([i for i in rank if scope=='all' or i not in (7,8,9)],key=rank.get)
def fold(split,b):return dict(block=b,rpm=rpm[b],forward=rank[b])[split]
def metrics(e):
 a=e-e.mean()
 s=np.arange(-7,8)
 slope=(s@a)/(s@s)*s
 m=dict(mae_nm=abs(e).mean(),signed_nm=e.mean(),mse_nm2=e@e/15,mean_nm2=e.mean()**2,within_nm2=a@a/15,slope_nm2=slope@slope/15,remainder_nm2=np.mean((a-slope)**2))
 assert np.isclose(m['mean_nm2']+m['within_nm2'],m['mse_nm2'],rtol=1e-12)
 assert np.isclose(m['within_nm2'],m['slope_nm2']+m['remainder_nm2'],rtol=1e-12)
 return m
def summary(t,keys,models,extras=False):
 rows=[]
 for vals,g in t.groupby(keys):
  for name in models:
   for ctrl in (['base','stylus'] if name=='stylusPlus' else ['base']):
    a=g[g.design==ctrl].set_index('block').sort_index()
    b=g[g.design==name].set_index('block').sort_index()
    assert a.index.equals(b.index) and a.index.is_unique and len(a)>1
    for m in ['mae_nm','mse_nm2','mean_nm2','within_nm2','signed_nm']+(['slope_nm2','remainder_nm2'] if extras else []):
     d=a[m]-b[m];drop=(d.sum()-d)/(len(d)-1)
     rows.append(dict(zip(keys,vals),design=name,control=ctrl,metric=m,blocks=len(d),targets=15*len(d),reference=a[m].mean(),value=b[m].mean(),gain=d.mean(),positive=(d>0).sum(),negative=(d<0).sum(),ties=(d==0).sum(),worst_block=d.idxmin(),worst_gain=d.min(),max_error_block=b[m].idxmax(),min_delete=drop.min(),max_delete=drop.max(),positive_ids=' '.join(map(str,sorted(d[d>0].index,key=rank.get))),negative_ids=' '.join(map(str,sorted(d[d<0].index,key=rank.get)))))
 return pd.DataFrame(rows)
