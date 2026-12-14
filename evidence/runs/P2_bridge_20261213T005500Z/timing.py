from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
D=Path(__file__).parent
read=lambda s:pd.read_csv(D/(s+'.csv'))
x=read('observed')
signals=['V','xy','zbal']
early=x[x.position<=5].groupby('block')[signals].mean()
a=early.loc[x.block].to_numpy()
v=x[signals].values
z=x[['wheel','rpm','depth','position','turns','elapsed']].values
obs=x.Ra.values
late=x.position.values>5
models=dict(progress=z,same=np.c_[z,v],early=np.c_[z,a],deviation=np.c_[z,v-a],both=np.c_[z,a,v-a],previous=np.c_[z,x.groupby('block')[signals].shift(1).values])
rows=[]
for scope,w in [('core',~x.block.isin([7,8,9]).values),('all',np.ones(len(x),bool))]:
 for split in ['block','rpm']:
  for k in x[split][w].unique():
   train=w&late&(x[split].values!=k);te=w&late&(x[split].values==k)
   for name,X in models.items():
    p=make_pipeline(StandardScaler(),Ridge(alpha=1,solver='svd')).fit(X[train],obs[train]).predict(X[te])
    for key,b,y,t in zip(x.pass_key[te],x.block[te],obs[te],p):rows.append([scope,split,k,b,key,name,y,t,abs(y-t)])
o=pd.DataFrame(rows,columns='scope split fold block id model Ra pred error'.split())
o.to_csv(D/'timing_held.csv',index=False)
b=o.groupby(['scope','split','block','model']).error.mean().unstack()
b.to_csv(D/'timing_errors.csv')
scores=b.groupby(level=[0,1]).mean()
scores.to_csv(D/'timing_scores.csv')
print(scores.to_string())
for k in ['early','same','both','deviation']:
 gain=b.progress-b[k]
 print(k,'min deletion',((gain.groupby(level=[0,1]).transform('sum')-gain)/(gain.groupby(level=[0,1]).transform('size')-1)).groupby(level=[0,1]).min().values)
u=x.dropna(subset=['Ra']).copy()
p=np.load(D/'operators.npz')
assert list(u.pass_key)==list(p['ids'])
u['measuredRa']=u.Ra
u['measuredV']=u.V
for k in ['FE_0_0_cut2','FE_1_0_cut2','FE_2_0_cut2','FE_2_200_all2','flat_0_0_cut2']:
 u[[k+'Ra',k+'V']]=p['X'][list(p['case']).index(k)]
cols=list(u.columns)[list(u.columns).index('measuredRa'):]
d=u[u.position>=16].groupby('block')[cols].mean()-u[u.position<=5].groupby('block')[cols].mean()
d.to_csv(D/'direction.csv')
t=d.drop([7,8,9])
print(pd.DataFrame({'median':t.median(),'negative':(t<0).sum()}))
