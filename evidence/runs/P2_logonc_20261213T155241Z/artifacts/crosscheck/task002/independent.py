from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
R=Path(sys.argv[1])/'evidence/runs'
def load(g,k,**kw):return pd.read_csv(next(R.glob('P2_'+g+'_*/'+k+'.csv')),**kw)
X=load('bridge','observed').set_index('pass_key')
q=load('bridge','held').query("model in ['joint','settings','progress','mean']").copy()
q['b']=q.id.map(X.block)
assert (q.fold==np.where(q.split=='block',q.b,q.id.map(X.rpm))).all()
np.testing.assert_allclose(q.observed,np.where(q.outcome=='V',q.id.map(X.V),q.id.map(X.Ra)))
q['e']=(q.observed-q.predicted)*np.where(q.outcome=='Ra',1000,1)
a=q.groupby(['scope','split','b','model','outcome']).e
h3=a.agg(mae=lambda x:abs(x).mean(),mean2=lambda x:x.mean()**2,within=lambda x:x.var(ddof=0),mse=lambda x:x@x/len(x))
np.testing.assert_allclose(h3.mse,h3.mean2+h3.within)
h3.to_csv(D/'check3.csv')
print(h3.groupby(level=[0,1,3,4]).mean().loc['core'].round(6))
w=h3.mae.unstack(['model','outcome'])
for c in ['progress','settings','mean']:
 print(c,((w[c]-w.joint)>1e-10).all(axis=1).groupby(level=[0,1]).sum().to_list())
s=load('state','state_oof').query("duration==10 and model in ['turns','ring','heat','heat_load']").copy()
s['scope']=s.scope.replace({'full':'all'})
s=s.rename(columns=dict(held='fold',test='split',key='pass_key'))
s['err']=1000*(s.actual-s.predicted)
s['offset']=s.pass_key.map(X.Ra)-s.actual
assert s.groupby(['scope','split','block']).offset.std().max()<1e-10
p=load('pass5ml','predictions').query("clock=='earlyClock' and split!='forward' and design in ['base','nested'] and (learner!='forest' or seed=='ensemble')").copy()
p['model']=p.learner+'_'+p.design
p['err']=p.measured_nm-p.predicted_nm
np.testing.assert_allclose(p.measured_nm,p.pass_key.map(X.Ra)*1000)
p=p[p.design=='base'].drop_duplicates(['scope','split','pass_key']).assign(model='zero',err=lambda z:z.measured_nm)
j=load('pass5ml','predictions').query("clock=='earlyClock' and split!='forward' and design in ['base','nested'] and (learner!='forest' or seed=='ensemble')").copy()
j['model']=j.learner+'_'+j.design
j['err']=j.measured_nm-j.predicted_nm
u=pd.concat([p,s,j]).pivot(index=['scope','split','fold','block','pass_key'],columns='model',values='err')
assert u.shape==(870,11) and u.notna().all().all()
h1=u.groupby(level=[0,1,2,3]).var(ddof=0)
h1.to_csv(D/'check1.csv')
print(h1.groupby(level=[0,1]).mean().T.round(5))
a=load('lowfrf','spectra',usecols=['scenario','block','hz','measured_db','flat_db','structural_db'])
rows=[]
for sc,g in a.groupby('scenario'):
 mat=g.sort_values(['block','hz'])[['measured_db','flat_db','structural_db']].values.reshape(16,2001,3)
 for scope in ['core','all']:
  ids=np.array([i for i in range(1,17) if scope=='all' or i not in (7,8,9)])
  rpm=X.groupby('block').rpm.first().loc[ids].to_numpy()
  for split,k in [('block',ids),('rpm',rpm)]:
   for b,r in zip(ids,k):
    # Equivalent contrast of each model's signed residual against training residuals.
    v=mat[:,:,0,None]-np.stack((np.zeros((16,2001)),mat[:,:,1],mat[:,:,2]),axis=2)
    d=np.abs(v[b-1]-v[ids[k!=r]-1].mean(axis=0)).mean(axis=0)
    rows.append([sc,scope,split,b,*d])
t=pd.DataFrame(rows,columns='scenario scope split block zero flat structural'.split())
t.to_csv(D/'check2.csv',index=False)
print(t.groupby(['scope','split','scenario'])[['zero','flat','structural']].mean().round(6))
