from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
E=Path(sys.argv[1])
x=pd.read_csv(E/'observed.csv').sort_values(['block','position'])
assert len(x)==320 and (x.groupby('block').size()==20).all()
def arr(cols):return x[cols].values.reshape(16,20,-1)
Y=arr(['Ra'])[:,5:,0]*1000
assert np.isfinite(Y).all()
rpm=arr(['rpm'])[:,0,0]
ids=arr(['pass_key'])[:,5:,0]
Z=arr(['wheel','rpm','depth','position','turns','elapsed'])[:,5:]
def project(T):
 a=np.concatenate([np.ones((16,15,1)),Z[:,:,[3,5]]],axis=2)
 return T-a@(np.linalg.pinv(a)@T)
R=project(Y[...,None])[...,0]
def fit(X,train,y=Y):
 d=X.shape[-1]
 a=X[train].reshape(-1,d)
 m=a.mean(0);sd=a.std(0);sd[sd==0]=1
 a=(a-m)/sd
 v=y[train].ravel()
 w=np.linalg.solve(a.T@a+np.eye(d),a.T@(v-v.mean()))/sd
 return lambda t:(t-m)@w+v.mean()
def add(a,v):return np.concatenate([a,np.broadcast_to(v,(*a.shape[:2],v.shape[-1]))],axis=2)
from scipy.ndimage import median_filter
from itertools import combinations
from sklearn.linear_model import Ridge
a=np.load(D/'power.npz')
q=a['power']; f=a['hz']
assert np.array_equal(a['id'],x.pass_key) and q.shape==(320,3,2001) and q.min()>0
blocks=np.setdiff1d(np.arange(16),[6,7,8])
def early(v):return v.reshape(16,20,*v.shape[1:])[:,:5].mean(1)
s=early(q)
rows=[]
for kind,y in [('shape',np.log(s)),('detail',np.log(s)-median_filter(np.log(s),size=(1,1,51)))]:
 for var,speed in [('wheel',arr(['wheel'])[:,0,0]),('rpm',rpm)]:
  for i,j in combinations(blocks,2):
   if speed[i]==speed[j]:continue
   if speed[i]>speed[j]:i,j=j,i
   ratio=speed[j]/speed[i]
   if 3000/ratio-1000<500:continue
   g=np.geomspace(1000,3000/ratio,1500)
   for axis,u,v in zip('XYZ',y[i],y[j]):
    def corr(h,k):return np.corrcoef(np.interp(h,f,u),np.interp(k,f,v))[0,1]
    fixed=(corr(g,g)+corr(g*ratio,g*ratio))/2
    rows.append([kind,var,i+1,j+1,ratio,axis,fixed,corr(g,g*ratio)])
b=pd.DataFrame(rows,columns='kind speed slow fast ratio axis fixed scaled'.split())
b.to_csv(D/'pairs.csv',index=False)
c=b.groupby(['kind','speed','slow','fast'])[['fixed','scaled']].mean()
print(c.groupby(level=[0,1]).mean(),(c.fixed>c.scaled).groupby(level=[0,1]).agg(['sum','size']))
out=[]
for k in (0,11,51,101):
 power=q if not k else np.minimum(q,median_filter(q,size=(1,1,k)))
 v=np.sqrt(power.sum(2));l=np.log(v)
 S=early(np.stack([np.log(np.linalg.norm(v,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)],axis=1))
 X=add(Z,S[:,None,:])
 for i in blocks:
  tr=blocks[blocks!=i]
  for name,z in [('base',Z),('xyz',X)]:
   pred=fit(z,tr)(z[i])
   m=z[tr].reshape(-1,z.shape[-1]);sd=m.std(0)
   check=Ridge(1,solver='svd').fit(m/sd,Y[tr].ravel()).predict(z[i]/sd)
   np.testing.assert_allclose(pred,check,atol=1e-8)
   for key,t,h in zip(ids[i],Y[i],pred):out.append([k,i+1,name,key,t,h,abs(t-h),1-power[i*20:i*20+5].sum()/q[i*20:i*20+5].sum()])
d=pd.DataFrame(out,columns='width block model id observed predicted error removed'.split())
d.to_csv(D/'errors.csv',index=False)
print(d.groupby(['width','model'])[['error','removed']].mean())
for axis,w in zip('XYZ',s[blocks].mean(0)):print(axis,f[w.argmax()])
c.reset_index().to_csv(D/'plot_pairs.csv',index=False)
d.groupby(['width','model']).error.mean().reset_index().to_csv(D/'plot_mae.csv',index=False)
