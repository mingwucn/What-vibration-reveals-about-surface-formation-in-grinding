from common import *
from multiprocessing import Pool
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
import time
start=time.time()
q=pd.read_csv(P/'bands.csv')
assert len(q)==1920 and not q.duplicated(['id','low','high']).any()
assert (q[['X','Y','Z']]>0).all().all()
def arr(cols):return x[cols].values.reshape(16,20,-1)
Y=arr(['Ra'])[:,5:,0]*1000
assert np.isfinite(Y).all()
Z=arr(['wheel','rpm','depth','position','turns'])[:,5:]
def add(z,v):return np.concatenate((z,np.repeat(v[:,None,:],15,axis=1)),axis=-1)
bases={'earlyClock':add(Z,np.c_[list(map(rank.get,range(1,17))),arr(['elapsed'])[:,4,0]/4]),'index':Z}
prior=arr(['Ra'])[:,1:5].mean(axis=1)*1000
early={}
for (lo,hi),g in q.groupby(['low','high'],sort=True):
 assert set(g.id)==set(x.pass_key)
 a=g.set_index('id').loc[x.pass_key,['X','Y','Z']].values.reshape(16,20,3)[:,:5]
 l=np.log(a)
 early[f'{lo}-{hi}']=np.stack([np.log(np.linalg.norm(a,axis=2)),(l[:,:,0]-l[:,:,1])/np.sqrt(2),(2*l[:,:,2]-l[:,:,0]-l[:,:,1])/np.sqrt(6)],axis=2).mean(axis=1)
assert len(early)==6
def fit(z,tr,te):
 a=z[tr].reshape(-1,z.shape[-1]);m=a.mean(0);sd=a.std(0);sd[sd==0]=1
 a=(a-m)/sd;y=Y[tr].ravel()
 w=np.linalg.solve(a.T@a+np.eye(len(sd)),a.T@(y-y.mean()))/sd
 return (z[te]-m)@w+y.mean()
def label(ix):return ' '.join(map(str,ix+1))
def tasks():
 for scope in ['core','all']:
  ok=np.array(sorted(ids(scope)))-1
  for split in ['block','rpm','forward']:
   groups=np.array([fold(split,b) for b in range(1,17)])
   for f in np.unique(groups[ok]):
    tr=ok[groups[ok]<f] if split=='forward' else ok[groups[ok]!=f]
    if split=='forward' and len(tr)<6:continue
    te=ok[groups[ok]==f]
    assert not set(tr)&set(te)
    for clock,z in bases.items():
     losses={}
     for band,v in early.items():
      err=[]
      for j in np.unique(groups[tr]):
       t=tr[groups[tr]!=j];u=tr[groups[tr]==j]
       err.extend(abs(fit(add(z,v),t,u)-Y[u]).mean(1))
      losses[band]=np.mean(err)
     best=min(losses,key=losses.get)
     key=(scope,split,int(f),clock)
     for b,loss in losses.items():
      selection.append([*key,f-1 if split=='block' else f,label(tr),label(te),b,loss,best])
     for name,v in [('base',None),('low','1000-3000'),('high','5000-10000'),('nested',best),('stylus',None),('stylusPlus',best)]:
      a=z if v is None else add(z,early[v])
      if name.startswith('stylus'):a=add(a,prior)
      yield key,name,v or 'none',a,tr,te
def rows(job,learner,seed,p):
 key,name,band,z,tr,te=job
 return [[*key,int(i+1),f'{i+1}-{j:02}',j,learner,seed,name,band,y,h] for i,r in zip(te,p,strict=True) for j,(y,h) in enumerate(zip(Y[i],r,strict=True),6)]
def trees(job):
 key,name,band,z,tr,te=job
 a=z[tr].reshape(-1,z.shape[-1]);b=z[te].reshape(-1,z.shape[-1]);y=Y[tr].ravel()
 out=[];v=[]
 for seed in [42,43,44]:
  model=RandomForestRegressor(n_estimators=128,criterion='squared_error',bootstrap=True,max_features=1.,min_samples_leaf=5,random_state=seed,n_jobs=1)
  pred=model.fit(a,y).predict(b).reshape(-1,15);v.append(pred)
  out+=rows(job,'forest',str(seed),pred)
 out+=rows(job,'forest','ensemble',np.mean(v,axis=0))
 model=LGBMRegressor(objective='regression_l2',boosting_type='gbdt',n_estimators=100,learning_rate=.05,num_leaves=7,max_depth=3,min_child_samples=10,reg_lambda=1.,subsample=1.,colsample_bytree=1.,random_state=42,deterministic=True,force_col_wise=True,device_type='cpu',n_jobs=1,verbosity=-1)
 pred=model.fit(a,y).booster_.predict(b,num_threads=1).reshape(-1,15)
 return out+rows(job,'lightgbm','42',pred)
def check(name,a,b):
 diff=np.abs(np.asarray(a)-np.asarray(b))
 assert diff.max()<1e-6,(name,diff.max())
 checks.append([name,len(diff),diff.max(),'pass'])
if __name__=='__main__':
 selection=[];checks=[];jobs=list(tasks())
 key=['scope','split','fold','clock']
 cols=key+'block pass_key position learner seed design band_hz measured_nm predicted_nm'.split()
 pred=[r for job in jobs for r in rows(job,'ridge','fixed',fit(*job[3:]))]
 d=pd.DataFrame(pred,columns=cols)
 s=pd.DataFrame(selection,columns=key+'archive_fold training_blocks test_blocks band inner_mae chosen_hz'.split())
 s.to_csv(D/'selection.csv',index=False)
 def ref(name):return pd.read_csv(P/(name+'.csv')).query("clock in ['earlyClock','index']")
 j=ref('inner');j['archive_fold']=j.fold
 u=s.merge(j,on=['scope','split','clock','archive_fold','band'],validate='1:1')
 assert len(u)==len(j)==len(s)
 check('inner',u.inner_mae_x,u.inner_mae_y)
 j=ref('nested_held').rename(columns={'id':'pass_key','model':'design'})
 keys=['scope','split','clock','block','design']
 u=d.merge(j,on=keys+['pass_key'],validate='1:1')
 assert len(u)==len(d)==len(j)
 check('predicted',u.predicted_nm,u.predicted);check('measured',u.measured_nm,u.measured)
 j=ref('outer').rename(columns={'model':'design'})
 u=d.assign(err=abs(d.measured_nm-d.predicted_nm)).groupby(keys).err.mean().reset_index().merge(j,on=keys,validate='1:1')
 assert len(u)==len(j)
 check('outer MAE',u.err,u.mae)
 chosen=d[d.design=='nested'].drop_duplicates(keys).merge(j[j.design=='nested'],on=keys,validate='1:1')
 assert (chosen.band==chosen.band_hz).all()
 checks.append(['chosen bands',len(chosen),0,'pass'])
 j=ref('nested_scores')
 for row in j.itertuples():
  v=u[(u.scope==row.scope)&(u.clock==row.clock)&(u.split==row.split)].groupby('design').err.mean()
  check('/'.join([row.scope,row.split,row.clock]),v,[getattr(row,k) for k in v.index])
 print('ridge verified',len(d),len(jobs),checks[:4])
 pd.DataFrame(checks,columns=['test','rows','max_abs_difference','status']).to_csv(D/'checks.csv',index=False)
 with Pool(10) as pool:
  for i,r in enumerate(pool.imap(trees,jobs,chunksize=2)):
   pred.extend(r)
   if i%100==0:print(i,time.time()-start)
 d=pd.DataFrame(pred,columns=cols)
 assert np.isfinite(d.predicted_nm).all() and len(d)==6*len(ref('nested_held'))
 d.to_csv(D/'predictions.csv',index=False)
 keys=key+['block','learner','seed','design','band_hz']
 data=[]
 for k,g in d.groupby(keys):
  assert g.position.tolist()==list(range(6,21))
  data.append(dict(zip(keys,k),passes=15,rpm=rpm[k[4]],**metrics((g.measured_nm-g.predicted_nm).values)))
 t=pd.DataFrame(data);t.to_csv(D/'by_block.csv',index=False)
 a=summary(t,['scope','split','clock','learner','seed'],['low','high','nested','stylus','stylusPlus'])
 a.to_csv(D/'summary.csv',index=False)
 print('done',len(d),time.time()-start)
