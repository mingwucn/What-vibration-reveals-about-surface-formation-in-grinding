from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
x=pd.read_csv(Path(sys.argv[1])/'observed.csv')
clock=pd.read_csv(Path(sys.argv[2])/'clock.csv').groupby('block_id').global_rank.min().rank()
q=pd.read_csv(D/'inner.csv')
b=pd.read_csv(D/'bands.csv')
z=x[['wheel','rpm','depth','position','turns','elapsed']].to_numpy()
extra=np.c_[x.block.map(clock),x.block.map(x[x.position==5].set_index('block').elapsed)/4]
bases={'time':z,'index':z[:,:-1],'allClock':np.c_[z,extra],'earlyClock':np.c_[z[:,:-1],extra]}
features={}
for (l,h),t in b.groupby(['low','high']):
 v=t.set_index('id').loc[x.pass_key,['X','Y','Z']].values
 logs=np.log(v)
 u=np.c_[np.log(np.linalg.norm(v,axis=1)),(logs[:,0]-logs[:,1])/np.sqrt(2),(2*logs[:,2]-logs[:,0]-logs[:,1])/np.sqrt(6)]
 features[f'{l}-{h}']=u.reshape(16,20,3)[:,:5].mean(axis=1).repeat(20,axis=0)
y=1000*x.Ra.values
for r in q.itertuples():
 groups={'rpm':x.rpm,'block':x.block-1,'forward':x.block.map(clock)}[r.split].values
 pool=(x.position.values>5)&(groups!=r.fold)
 if r.scope=='core':pool &= ~x.block.isin([7,8,9]).values
 if r.split=='forward':pool &= groups<r.fold
 X=np.c_[bases[r.clock],features[r.band]]
 errors=[]
 for k in np.unique(groups[pool]):
  train=pool&(groups!=k);test=pool&(groups==k)
  a=X[train];s=a.std(0);s[s==0]=1
  mat=(X-a.mean(0))/s
  target=y[train]
  beta=np.linalg.lstsq(np.vstack([mat[train],np.eye(X.shape[1])]),np.r_[target-target.mean(),np.zeros(X.shape[1])],rcond=None)[0]
  errors.extend(abs(y[test]-target.mean()-mat[test]@beta))
 assert abs(np.mean(errors)-r.inner_mae)<1e-7
print('inner validation scores reproduced',len(q))
t=pd.read_csv(D/'decomposition.csv').query("split=='block'").set_index('model')[['bias2','within','mae']]
d=t.loc['base']-t.loc['nested']
print('block share',d.bias2/(d.bias2+d.within),'MAE gain',d.mae/t.loc['base','mae'])
for s in ['forest','lowforest']:
 v=pd.read_csv(D/(s+'_held.csv'))
 np.testing.assert_allclose(v.ensemble,v[['s42','s43','s44']].mean(1))
 assert v.groupby(['split','model','block']).size().eq(15).all()
 print(s,'verified ensembles',len(v))
