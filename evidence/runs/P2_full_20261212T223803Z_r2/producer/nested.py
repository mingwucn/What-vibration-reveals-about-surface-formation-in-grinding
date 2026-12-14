import sys,time,json,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from multiprocessing import Pool
D=Path(sys.argv[-2])
g=pd.read_csv(D/'cohort.csv').sort_values('pass_key').reset_index(drop=True)
s=['wheel','rpm','depth']
a=list(g.filter(regex='^ae_'))
v=list(g.filter(regex='^v[XYZ]'))
h=['speed','ratio','thickness']
features=dict(B1=s,D=s+a+v,H=s+a+v+h,noAE=s+v,noV=s+a,low=s+a+[k for k in v if int(k.split('_')[1])<10000])
B=g.block_id.values
Y=g.measured_ra_um.values
X={m:g[cols].values for m,cols in features.items()}
scopes={'full':list(range(1,17)),'omit789':[i for i in range(1,17) if i not in (7,8,9)]}
def fit(m,tr,l,seed,y):
 return RandomForestRegressor(n_estimators=100,min_samples_leaf=l,random_state=seed,n_jobs=1).fit(X[m][tr],y[tr])
def inner(task):
 scope,m,i,j,l=task
 tr=np.isin(B,scopes[scope])&(B!=i)&(B!=j)
 model=fit(m,tr,l,42,Y)
 return [(scope,m,k,q,l,abs(model.predict(X[m][B==q])-Y[B==q]).mean()) for k,q in [(i,j),(j,i)]]
def outer(task):
 scope,m,i,l,seed=task
 tr=np.isin(B,scopes[scope])&(B!=i)
 te=B==i
 model=fit(m,tr,l,seed,Y)
 x=X[m][te]
 pred=model.predict(x)
 o=g.loc[te,['pass_key','block_id','measured_ra_um']].copy()
 o['scope'],o['model'],o['seed'],o['leaf']=scope,m,seed,l
 o['prediction']=pred
 o['median']=np.median(Y[tr])
 o['outside']=(Y[te]<min(Y[tr]))|(Y[te]>max(Y[tr]))
 c=None
 if m in ('D','H'):
  contributions=np.zeros_like(x)
  base=0
  for tree in model.estimators_:
   t=tree.tree_
   val=t.value[:,0,0]
   base+=val[0]/100
   path=tree.decision_path(x)
   for r in range(len(x)):
    nodes=path.indices[path.indptr[r]:path.indptr[r+1]]
    np.add.at(contributions[r],t.feature[nodes[:-1]],np.diff(val[nodes])/100)
  assert np.max(abs(base+contributions.sum(1)-pred))<1e-10
  c=pd.DataFrame(contributions,columns=features[m])
  c['base']=base
  c['pass_key']=o.pass_key.values
  c['scope'],c['model'],c['seed']=scope,m,seed
 return o,c
if __name__=='__main__':
 if 'bench' in sys.argv:
  start=time.time()
  print(inner(('full','H',1,2,5)))
  print('seconds',time.time()-start)
  tr=B!=1
  y=Y.copy();y[~tr]+=100
  assert np.array_equal(fit('D',tr,5,42,y).predict(X['D'][~tr]),fit('D',tr,5,42,Y).predict(X['D'][~tr]))
  assert g.sample(frac=1,random_state=42).sort_values('pass_key').equals(g)
  assert np.isclose(np.mean([np.mean([1,1]),np.mean([3])]),2)
  outer(('full','D',1,5,42))
  sys.exit()
 splits={scope:{i:{'train':g.pass_key[np.isin(B,blocks)&(B!=i)].tolist(),'test':g.pass_key[B==i].tolist()} for i in blocks} for scope,blocks in scopes.items()}
 (D/'folds.json').write_text(json.dumps(dict(splits=splits,features=features,inner='exclude one additional train block, shared pair fit',ordered_hash=hashlib.sha256('|'.join(g.pass_key).encode()).hexdigest())))
 tasks=[(scope,m,i,j,l) for scope,blocks in scopes.items() for m in features for i,j in itertools.combinations(blocks,2) for l in [5,2]]
 print('inner fits',len(tasks))
 with Pool(16) as pool:
  result=[]
  for n,pair in enumerate(pool.imap(inner,tasks,chunksize=2)):
   result.extend(pair)
   if n%300==0:print(n)
  cv=pd.DataFrame(result,columns='scope model outer inner leaf mae'.split())
  cv.to_csv(D/'inner.csv',index=False)
  scores=cv.groupby(['scope','model','outer','leaf']).mae.mean().unstack()
  tasks=[(*key,5 if row[5]<=row[2] else 2,seed) for key,row in scores.iterrows() for seed in [42,43,44]]
  print('outer fits',len(tasks))
  o,c=zip(*pool.map(outer,tasks))
 pd.concat(o).to_csv(D/'predictions.csv',index=False)
 pd.concat(c).to_csv(D/'contributions.csv',index=False)
