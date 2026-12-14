from pathlib import Path
import numpy as np,pandas as pd,sys
from sklearn.ensemble import RandomForestRegressor
from multiprocessing import Pool
D=Path(__file__).parent
x=pd.read_csv(Path(sys.argv[1])/'observed.csv')
v=x[['V','xy','zbal']].values.reshape(16,20,3)
q=pd.read_csv(D/"bands.csv").query("low==1000 and high==3000").set_index("id").loc[x.pass_key,["X","Y","Z"]].values
l=np.log(q)
v=np.stack([np.log(np.linalg.norm(q,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)],axis=1).reshape(16,20,3)
a=v[:,:5].mean(axis=1).repeat(20,axis=0)
v=v.reshape(-1,3)
z=x[['wheel','rpm','depth','position','turns','elapsed']].values
features={'base':z,'k5':np.c_[z,a],'same':np.c_[z,v],'both':np.c_[z,a,v-a],'previous':np.c_[z,np.roll(v,1,axis=0)]}
Y=x.Ra.values*1000
ok=(x.position.values>5)&~x.block.isin([7,8,9]).values
def job(args):
 split,fold,name=args
 X=features[name]
 tr=ok&(x[split].values!=fold);te=ok&~tr
 assert not set(x.block[tr])&set(x.block[te])
 p=[RandomForestRegressor(n_estimators=128,min_samples_leaf=5,max_features=1.,random_state=seed,n_jobs=1).fit(X[tr],Y[tr]).predict(X[te]) for seed in range(42,45)]
 return pd.DataFrame(dict(split=split,fold=fold,model=name,block=x.block[te],id=x.pass_key[te],observed=Y[te],s42=p[0],s43=p[1],s44=p[2],ensemble=np.mean(p,axis=0)))
if __name__=='__main__':
 tasks=[(s,k,m) for s in ['block','rpm'] for k in x[s][ok].unique() for m in features]
 print('pilot',job(tasks[0]).shape)
 with Pool(4) as pool:o=pd.concat([job(tasks[0])]+pool.map(job,tasks[1:]))
 o.to_csv(D/'lowforest_held.csv',index=False)
 rows=[]
 for k,g in o.groupby(['split','model','block']):
  for m in ['s42','s43','s44','ensemble']:
   e=g.observed-g[m];rows.append([*k,m,e.abs().mean(),e.mean()**2,e.var(ddof=0)])
 r=pd.DataFrame(rows,columns='split model block seed mae bias2 within'.split())
 r.to_csv(D/'lowforest_errors.csv',index=False)
 s=r.groupby(['split','model','seed'])[['mae','bias2','within']].mean()
 s.to_csv(D/'lowforest_scores.csv');print(s.xs('ensemble',level='seed'))
