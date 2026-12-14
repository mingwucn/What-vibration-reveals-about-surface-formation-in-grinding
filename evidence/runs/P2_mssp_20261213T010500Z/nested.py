from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
E,H=map(Path,sys.argv[1:])
x=pd.read_csv(E/'observed.csv').sort_values(['block','position'])
b=pd.read_csv(D/'bands.csv')
c=pd.read_csv(H/'clock.csv').groupby('block_id').global_rank.min().rank().to_numpy()
def arr(cols):return x[cols].values.reshape(16,20,-1)
Y=arr(['Ra'])[:,5:,0]*1000
rpm=arr(['rpm'])[:,0,0]
ids=arr(['pass_key'])[:,5:,0]
Z=arr(['wheel','rpm','depth','position','turns','elapsed'])[:,5:]
def add(a,v):return np.concatenate([a,np.broadcast_to(v[:,None,:],(16,15,v.shape[-1]))],axis=2)
def fit(X,tr,te):
 d=X.shape[-1];a=X[tr].reshape(-1,d)
 m=a.mean(0);sd=a.std(0);sd[sd==0]=1
 a=(a-m)/sd
 v=Y[tr].ravel()
 w=np.linalg.solve(a.T@a+np.eye(d),a.T@(v-v.mean()))/sd
 return (X[te]-m)@w+v.mean()
early={}
for (lo,hi),bb in b.groupby(['low','high']):
 q=bb.set_index('id').loc[x.pass_key,['X','Y','Z']].values;l=np.log(q)
 a=np.stack([np.log(np.linalg.norm(q,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)],axis=1).reshape(16,20,3)
 early[f'{lo}-{hi}']=a[:,:5].mean(axis=1)
rank=np.c_[c,arr(['elapsed'])[:,4,0]/4]
prior=arr(['Ra'])[:,1:5].mean(axis=1)*1000
bases={'time':Z,'index':Z[:,:,:5],'earlyClock':add(Z[:,:,:5],rank),'allClock':add(Z,rank)}
rows=[];details=[];inner=[]
for scope,ok in [('core',~np.isin(np.arange(16),[6,7,8])),('all',np.ones(16,bool))]:
 for split,k in [('block',np.arange(16)),('rpm',rpm),('forward',c)]:
  for fold in sorted(set(k[ok])):
   tr=ok&(k!=fold) if split!='forward' else ok&(k<fold)
   if split=='forward' and tr.sum()<6:continue
   te=ok&(k==fold)
   for clock,X in bases.items():
    bandX={name:add(X,f) for name,f in early.items()}
    select={}
    for name,F in bandX.items():
     losses=[]
     for j in np.unique(k[tr]):
      # Inner block holdout within past data for forward deployment.
      train=tr&(k!=j);test=tr&(k==j)
      assert not (te&(test|train)).any()
      losses.extend(abs(fit(F,train,test)-Y[test]).mean(1))
     select[name]=np.mean(losses)
     inner.append([scope,split,fold,clock,name,select[name]])
    best=min(select,key=select.get)
    for name,F in [('base',X),('nested',bandX[best]),('low',bandX['1000-3000']),('high',bandX['5000-10000']),('stylus',add(X,prior)),('stylusPlus',add(bandX[best],prior))]:
     P=fit(F,tr,te)
     for i,h in zip(np.flatnonzero(te),P):
      e=Y[i]-h
      rows.append([scope,split,clock,i+1,name,best,abs(e).mean(),e.mean()**2,e.var()])
      details.extend([scope,split,clock,i+1,name,uid,y,p] for uid,y,p in zip(ids[i],Y[i],h))
pd.DataFrame(inner,columns='scope split fold clock band inner_mae'.split()).to_csv(D/'inner.csv',index=False)
pd.DataFrame(details,columns='scope split clock block model id measured predicted'.split()).to_csv(D/'nested_held.csv',index=False)
t=pd.DataFrame(rows,columns='scope split clock block model band mae bias2 within'.split())
t.to_csv(D/'outer.csv',index=False)
r=[]
for k,g in t.groupby(['scope','split','clock']):
 v=g.pivot(index='block',columns='model',values='mae')
 d=v.base-v.nested
 r.append([*k,len(d),*v[['base','nested','low','high','stylus','stylusPlus']].mean(),(d>0).sum(),((d.sum()-d)/(len(d)-1)).min()])
s=pd.DataFrame(r,columns='scope split clock n base nested low high stylus stylusPlus wins min_del'.split());s.to_csv(D/'nested_scores.csv',index=False)
print(s[s.scope=='core'].round(3).to_string(index=False))
print(t.query('scope=="core" and model=="nested" and clock=="time"').groupby(['split','band']).size())
