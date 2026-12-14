from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
E=Path(sys.argv[1])
x=pd.read_csv(E/'observed.csv').sort_values(['block','position'])
b=pd.read_csv(D/'bands.csv')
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
def stat(y,p):
 e=y-p
 return [np.mean(abs(e)),np.mean(e**2),np.mean(e)**2,np.var(e)]
rows=[];held=[];swaps=[];lag=[];signals=[]
for (lo,hi),bb in b.groupby(['low','high']):
 band=f'{lo}-{hi}'
 q=bb.set_index('id').loc[x.pass_key,['X','Y','Z']].values
 l=np.log(q)
 S=np.stack([np.log(np.linalg.norm(q,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)],axis=1).reshape(16,20,3)
 if band=='5000-10000':np.testing.assert_allclose(S,arr(['V','xy','zbal']),atol=1e-10)
 U=project(S[:,5:]);signals.append(U)
 A=S[:,:5].mean(1,keepdims=True)
 for scope,eligible in [('core',~np.isin(np.arange(16),[6,7,8])),('all',np.ones(16,bool))]:
  for split,k in [('block',np.arange(16)),('rpm',rpm)]:
   for fold in np.unique(k[eligible]):
    tr=eligible&(k!=fold);te=eligible&(k==fold)
    for clock,X in [('time',Z),('index',Z[:,:,:-1])]:
     early=add(X,A)
     models={'base':X,'level':add(X,A[:,:,:1]),'balance':add(X,A[:,:,1:]),'same':add(X,S[:,5:]),'both':add(early,S[:,5:]-A)}
     for n in range(1,6):models[f'k{n}']=add(X,S[:,:n].mean(1,keepdims=True))
     for name,v in models.items():
      pred=fit(v,tr)
      for j in np.flatnonzero(te):
       p=pred(v[j])
       rows.append([band,scope,split,clock,j+1,name,*stat(Y[j],p)])
       if clock=='time':
        held.extend([band,scope,split,j+1,name,i,y,h] for i,y,h in zip(ids[j],Y[j],p))
       if name=='k5' and clock=='time':
        for d in np.flatnonzero(eligible&(rpm==rpm[j])&(np.arange(16)!=j)):
         fake=v[j].copy();fake[:,-3:]=A[d]
         for ctl,fn in [('original',pred),('pair',fit(v,tr&(np.arange(16)!=d)))]:
          swaps.append([band,scope,split,j+1,d+1,ctl,stat(Y[j],fn(v[j]))[0],stat(Y[j],fn(fake))[0]])
    for offset in range(15):
     F=np.roll(U,offset,axis=1)
     pred=fit(F,tr,R)
     for j in np.flatnonzero(te):
      y=R[j];p=pred(F[j])
      lag.append([band,scope,split,j+1,offset,np.mean(y*y),np.mean((y-p)**2),np.mean(abs(y)),np.mean(abs(y-p))])
def save(rows,cols,name):
 t=pd.DataFrame(rows,columns=cols.split())
 t.to_csv(D/(name+'.csv'),index=False)
 return t
o=save(rows,'band scope split clock block model mae mse bias2 within','errors')
np.testing.assert_allclose(o.mse,o.bias2+o.within)
h=save(held,'band scope split block model id measured predicted','held')
sw=save(swaps,'band scope split block donor training correct swapped','swaps')
l=save(lag,'band scope split block offset null mse mae_null mae','alignment')
np.savez_compressed(D/'residuals.npz',y=R,x=signals,ids=ids.astype('U8'),bands=np.array([f'{l}-{h}' for l,h in sorted(b.groupby(['low','high']).groups)]))
ref=pd.read_csv(E/'timing_held.csv')
for old,new in [('progress','base'),('early','k5'),('both','both'),('same','same')]:
 z=h[(h.band=='5000-10000')&(h.model==new)].merge(ref[ref.model==old],on=['scope','split','block','id'],validate='1:1')
 assert len(z)==870
 np.testing.assert_allclose(z.predicted,z.pred*1000,atol=1e-7)
print('EVD-012 replay passed')
