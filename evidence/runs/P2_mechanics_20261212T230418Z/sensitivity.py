from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
d=pd.read_csv(D/'passes.csv')
y=np.load(D/'envelopes.npy')
B=np.array([[1,1,1],[1,-1,0],[-1,-1,2]])/np.sqrt([3,2,6])[:,None]
np.testing.assert_allclose(B@B.T,np.eye(3),atol=1e-14)
z=(y-y.mean(-1,keepdims=True))/y.std(-1,keepdims=True)
cov=z@z.transpose(0,2,1)/800
d['common_fraction']=(B[0]@cov@B[0])/3
d['xy_corr'],d['xz_corr'],d['yz_corr']=cov[:,0,1],cov[:,0,2],cov[:,1,2]
x=np.log(d[['Xrms','Yrms','Zrms']].values)
d[['common','xy','zbal']]=x@B.T
np.testing.assert_allclose(x@B.T@B,x)
d[['pass_key','block_id','common','xy','zbal','common_fraction','xy_corr','xz_corr','yz_corr']].to_csv(D/'directions.csv',index=False)
print('core median',d[~d.block_id.isin([7,8,9])].groupby('block_id').median(numeric_only=True)[['common_fraction','xy_corr','xz_corr','yz_corr','XY','XZ','YZ']].median())
r=[];o=[]
for scope,u in [('core',d[~d.block_id.isin([7,8,9])]),('full',d)]:
 g=u.dropna(subset=['measured_ra_um'])
 for b in sorted(g.block_id.unique()):
  tr=g.block_id!=b
  v=g.measured_ra_um.values
  for model,cols in [('common',['common']),('balance',['xy','zbal']),('both',['common','xy','zbal'])]:
   X=g[['rpm','wheel','depth']+cols].values
   X=(X-X[tr].mean(0))/X[tr].std(0)
   pred=v[tr].mean()+X[~tr]@np.linalg.solve(X[tr].T@X[tr]+np.eye(X.shape[1]),X[tr].T@(v[tr]-v[tr].mean()))
   for k,a,p in zip(g[~tr].pass_key,v[~tr],pred):r.append([scope,b,model,k,a,p,abs(p-a)])
 t=g.groupby('block_id').median(numeric_only=True)
 q=pd.read_csv(D/'surface_oof.csv')
 proxy=q[(q.scope==scope)&(q.seed==0)&(q.seconds==10)&(q.model=='fixed_pitch')].set_index('block').loc[t.index].proxy.values
 rpm=t.rpm.values
 v=t.measured_ra_um.values
 for test in ['block','speed']:
  for j,b in enumerate(t.index):
   tr=(t.index!=b) if test=='block' else (rpm!=rpm[j])
   for name,f in [('fixed_pitch',proxy),('rpm',rpm),('inverse',1/rpm),('inverse2',1/rpm**2),('mean',np.zeros(len(t))),('same_speed',rpm)]:
    if name=='same_speed':
     if test=='speed':continue
     p=v[tr&(rpm==rpm[j])].mean()
    else:
     a=f[tr]-f[tr].mean()
     m=a@v[tr]/(a@a) if a@a else 0
     if name!='rpm':m=max(0,m)
     p=v[tr].mean()+m*(f[j]-f[tr].mean())
    o.append([scope,test,b,name,v[j],p,abs(p-v[j])])
a=pd.DataFrame(r,columns='scope block model pass_key actual prediction error'.split())
a.to_csv(D/'direction_oof.csv',index=False)
print(a.groupby(['scope','block','model']).error.mean().groupby(level=[0,2]).mean())
a=pd.DataFrame(o,columns='scope test block model actual prediction error'.split())
a.to_csv(D/'speed_oof.csv',index=False)
print(a.groupby(['scope','test','model']).error.mean().unstack().to_string())
q=q[(q.scope=='core')&(q.seed==0)]
for sec,v in q.groupby('seconds'):
 p=v.pivot(index='block',columns='model',values='error')
 diff=p.sub(p.fixed_pitch,axis=0)
 print(sec,((diff.sum()-diff)/12).min().to_dict())
n=pd.read_csv(D/'null.csv')
for scope,w in n.groupby('scope'):
 e=pd.read_csv(D/'scores.csv')
 m=e[(e.scope==scope)&(e.model=='orders')].mae.item()
 print(scope,'scrambles beating nominal',sum(w.groupby('draw').mae.mean()<m))
