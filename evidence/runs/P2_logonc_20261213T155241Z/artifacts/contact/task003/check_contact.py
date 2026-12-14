from pathlib import Path
import numpy as np,pandas as pd,sys,itertools
D=Path(__file__).parent
B=Path(sys.argv[1])/'evidence/runs/P2_bridge_20261213T005500Z'
def csv(n):return pd.read_csv(B/(n+'.csv'),float_precision='round_trip')
a=np.load(B/'operators.npz',allow_pickle=False)
names=[str(s) for s in a['case'] if s.startswith('FE_') and not s.startswith('FE_3_')]
assert len(names)==9
obs=csv('observed').set_index('pass_key').loc[a['ids']]
assert len(obs)==319 and obs.index.is_unique and '1-01' not in obs.index
fits=csv('fits');fits=fits[fits.model.isin(names)]
rows=[];loss=[]
for (scope,s,f),g in fits.groupby(['scope','split','fold']):
 u=(~obs.block.isin([7,8,9]) if scope=='core' else obs.block>0)
 tr=u&(obs[s]!=f)
 y=obs.loc[tr,['Ra','V']].values
 l=[]
 for name in names:
  r=g[g.model==name].iloc[0]
  x=a['X'][list(a['case']).index(name),tr,:]
  np.testing.assert_allclose(np.r_[x.mean(0),y.mean(0)],np.array([r.meanXRa,r.meanXV,r.meanRa,r.meanV]),rtol=0,atol=1e-9)
  delta=y-y.mean(0)
  v=np.abs(delta-(x-x.mean(0))*[r.betaRa,r.betaV]).sum(0)/np.abs(delta).sum(0)
  assert abs(v.mean()-r.loss)<1e-9
  l.append(v)
  loss.append([scope,s,f,name,*v])
 for method in ['joint','shared','independent']:
  scores={(n,m):l[i][0]+l[j][1] for i,n in enumerate(names) for j,m in enumerate(names) if method=='independent' or n==m or (method=='shared' and n.split('_')[1]==m.split('_')[1])}
  win=min(scores,key=scores.get)
  if method=='joint':assert win[0]==g[g.selected].model.item()
  for b in obs.loc[u&~tr,'block'].unique():rows.append([scope,s,f,b,method,*win])
d=pd.DataFrame(rows,columns='scope split fold block selection Ra V'.split())
pd.DataFrame(loss,columns='scope split fold model lossRa lossV'.split()).to_csv(D/'loss.csv',index=False)
e=csv('block_errors').pivot(index=['scope','split','fold','block','model'],columns='outcome',values='mae')
for n in ['mean','progress']:
 z=d[d.selection=='joint'].copy();z[['selection','Ra','V']]=n;d=pd.concat([d,z],ignore_index=True)
for target in ['Ra','V']:
 d[target+'_error']=[e.at[(r.scope,r.split,r.fold,r.block,getattr(r,target)),target]*(1000 if target=='Ra' else 1) for r in d.itertuples()]
d.to_csv(D/'contact.csv',index=False)
print(d.groupby(['scope','split','selection'])[['Ra_error','V_error']].mean())
