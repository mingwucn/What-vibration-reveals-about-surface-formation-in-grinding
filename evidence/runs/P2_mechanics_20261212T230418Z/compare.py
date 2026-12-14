from pathlib import Path
import numpy as np,pandas as pd,itertools
D=Path(__file__).parent
b=pd.read_csv(D/'block_medians.csv').set_index('block_id')
s=pd.read_csv(D/'surface.csv').query('n==512')
c=pd.read_csv(D/'response.csv')
assert c.converged.all()
axes='XYZ'
rows=[];contact=[]
def track(n,q):
 return np.interp(n,np.arange(1,17),q)
def regress(x,y,i,constrained):
 mask=np.arange(len(y))!=i
 A=np.column_stack([np.ones(len(y)),x])
 beta=np.linalg.lstsq(A[mask],y[mask],rcond=None)[0]
 if constrained and beta[1]<0:beta=np.array([y[mask].mean(),0.])
 return A[i]@beta,beta
for scope,g in [('core',b.drop([7,8,9])),('full',b)]:
 y=g.measured_ra_um.values
 for seed,duration in itertools.product([0,42,43,44],[8,10,12]):
  sample=s if not seed else s[s.seed==seed]
  q=sample.groupby('turn').mean_ra.mean().values
  pitch=g.rpm.values/60*30/g.wheel.values
  repeated=track(g.rpm.values*duration/60,q)
  for model,x in [('mean',np.empty((len(g),0))),('rpm',g.rpm.values),('settings',g[['wheel','rpm','depth']].values),('repeat',repeated*pitch**2),('fixed_pitch',repeated),('retrace',q[0]*pitch**2)]:
   for i,block in enumerate(g.index):
    pred,beta=regress(x,y,i,model in ['repeat','fixed_pitch','retrace'])
    rows.append([scope,seed,duration,model,block,y[i],pred,pred-y[i],abs(pred-y[i]),x[i] if x.ndim==1 else np.nan,*list(beta)+[np.nan]*(4-len(beta))])
 for order in [0,1,2]:
  # Candidate output array dimensions: e, tau, block
  grid=c[(c.order==order)&(c.scale==1)&(c.phase==0)]
  values=grid.pivot(index=['e','tau'],columns='rpm',values='cv')
  M=values.loc[:,g.rpm.tolist()].values.reshape(3,3,len(g))
  obs=g[['Xcv','Ycv','Zcv']].values
  for i,block in enumerate(g.index):
   tr=np.arange(len(g))!=i
   loss=abs(M[:,:,tr,None]-obs[tr]).mean(2)
   for kind in ['shared','separate']:
    if kind=='shared':
     j,k=np.unravel_index(loss.mean(-1).argmin(),(3,3))
     taus=[k]*3
    else:
     j=loss.min(1).mean(1).argmin()
     taus=loss[j].argmin(0)
    for h,axis in enumerate(axes):
     k=taus[h]
     e,tau=values.index[j*3+k]
     contact.append([scope,block,axis,order,kind,e,tau,obs[i,h],M[j,k,i],M[j,k,i]-obs[i,h],abs(M[j,k,i]-obs[i,h])])
r=pd.DataFrame(rows,columns='scope seed seconds model block observed prediction delta error proxy intercept b1 b2 b3'.split())
r.to_csv(D/'surface_oof.csv',index=False)
print(r.query('seed==0').groupby(['scope','seconds','model']).error.mean().unstack().to_string())
a=pd.DataFrame(contact,columns='scope block axis order transfer e tau observed predicted delta error'.split())
a.to_csv(D/'transmission.csv',index=False)
print(a.groupby(['scope','order','transfer']).error.mean())
d=pd.read_csv(D/'passes.csv')
rng=np.random.default_rng(42)
out=[]
for i,t in d.groupby('block_id'):
 for axis in axes:
  x=t[axis+'peak'].values
  v=np.median(x)
  lo,hi=np.percentile(np.median(rng.choice(x,(2000,len(x))),axis=1),[2.5,97.5])
  for order in [0,1,2]:
   p=c[(c.rpm==t.rpm.iloc[0])&(c.order==order)]
   low,high=p.peak.min(),p.peak.max()
   status='inside' if lo>=high-.125 and hi<=low+.125 else 'outside' if hi<low-.125 or lo>high+.125 else 'ambiguous'
   mid=p[p.scale==1].peak.median()
   out.append([i,axis,t.rpm.iloc[0],order,v,lo,hi,mid,low,high,v-mid,lo-high,hi-low,status])
p=pd.DataFrame(out,columns='block axis rpm order median lo hi nominal minimum maximum delta lower upper status'.split())
p.to_csv(D/'frequency.csv',index=False)
print(p[~p.block.isin([7,8,9])].groupby(['axis','order','status']).size())
