from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).parent
x=pd.read_csv(D/'real.csv');s=pd.read_csv(D/'sim.csv')
assert len(x)==160 and len(s)==240
keys=['rpm','share','mod','Q']
A=[f'a{i}{k}' for i in [0,1] for k in 'XYZ']
C=[f'c{i}{k}' for i in [0,1] for k in ['XY','XZ','YZ']]
F=A+C
b=x.groupby(['block_id','rpm'])[F].median().reset_index()
b.to_csv(D/'blocks.csv',index=False)
m=s.groupby(keys)[F].median()
m.to_csv(D/'scenarios.csv')
assert abs(m[A].mean(axis=1)-m.index.get_level_values('mod')).max()<.05
assert abs(m[C].mean(axis=1)-m.index.get_level_values('share')**2).max()<.05
delta=(s[s.seed<6].groupby(keys)[F].median()-s[s.seed>=6].groupby(keys)[F].median()).abs()
delta.to_csv(D/'replicate.csv');print('seed max',delta.max().max())
assert delta.max().max()<.06
rows=[];profiles=[]
for scope,u in [('core',b[~b.block_id.isin([7,9])]),('all',b)]:
 z=x[x.block_id.isin(u.block_id)]
 for i in [0,1]:
  for k in ['XY','XZ','YZ']:
   r=np.exp(1j*z[f'p{i}{k}']).mean()
   profiles.append([scope,i,k,abs(r),np.angle(r,deg=True),z[f'c{i}{k}'].median(),z[f'd{i}{k}'].median()])
 for split in ['rpm','block_id']:
  for k in u[split].unique():
   train=u[u[split]!=k];test=u[u[split]==k]
   pred={}
   for case,g in m.groupby(level=[1,2,3]):
    v=g.droplevel([1,2,3])
    pred[str(tuple(map(float,case)))]=v.loc[u.rpm].to_numpy()
   truth=u[F].to_numpy()
   mask=(u[split]==k).to_numpy()
   best=min(pred,key=lambda j:abs(pred[j][~mask]-truth[~mask]).mean())
   pred['selected']=pred[best];pred['mean']=np.tile(train[F].mean().values,(len(u),1))
   for name,y in pred.items():
    for idx in np.flatnonzero(mask):
     for j,col in enumerate(F):
      rows.append([scope,split,int(u.iloc[idx].block_id),name,best,col,truth[idx,j],y[idx,j],abs(y[idx,j]-truth[idx,j])])
p=pd.DataFrame(profiles,columns='scope band pair resultant phase_deg coh2048 coh4096'.split())
p.to_csv(D/'timing.csv',index=False);print(p.head(6).to_string(index=False))
o=pd.DataFrame(rows,columns='scope split block model selected feature measured prediction error'.split())
o.to_csv(D/'held.csv',index=False)
r=o.groupby(['scope','split','model']).error.mean().rename('mae')
r.to_csv(D/'scores.csv');print(r.loc['core'].unstack(0))
print(b.to_string(index=False))
