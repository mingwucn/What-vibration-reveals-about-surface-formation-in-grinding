from pathlib import Path
import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
D=Path(__file__).parent
g=pd.read_csv(D/'inputs.csv')
assert g.shape[0]==320 and g.pass_key.is_unique
def heat(dt,tau,q,d):
 x=0;z=[]
 for step in dt:
  if np.isfinite(step):x*=np.exp(-(step-d)/tau)
  x=q+(x-q)*np.exp(-d/tau)
  z.append(x)
 return np.array(z)
def benchmark():
 assert np.allclose(heat([np.nan,1e6],60,1,10),1-np.exp(-10/60))
 assert np.allclose(heat([np.nan,10],60,1,10)[1],1-np.exp(-20/60))
 assert np.allclose(heat([np.nan,10],60,0,10),0)
 rows=[]
 for t in (60,600,5400):
  for dt in (10,200,1280):
   exact=np.exp(-dt/t)
   ref=solve_ivp(lambda _,x:-x/t,[0,dt],[1.],rtol=1e-11,atol=1e-13)
   assert abs(ref.y[0,-1]-exact)<1e-9
   for h in (4,2,1):
    N=int(np.ceil(dt/h));z=-dt/(N*t)
    approx=(1+z+z**2/2+z**3/6+z**4/24)**N
    rows.append([t,dt,h,exact,approx,abs(approx-exact)])
    if h==1:assert abs(approx-exact)<1e-5
 pd.DataFrame(rows,columns='tau duration step exact rk4 error'.split()).to_csv(D/'heat_checks.csv',index=False)
benchmark()
grid={'zero':[0],'pass':[1],'turns':[1],'ring':[20,50,100,200,500],'wheel':[600,1500,3000,6000,15000],'heat':[60,180,600,1800,5400],'heat_load':[60,180,600,1800,5400]}
rows=[]
for d in [8,10,12]:
 for i,t in g.groupby('block_id'):
  n=t['index'].values;r=t.rpm.iloc[0];w=t.wheel.iloc[0]
  early=(n<=5)&t.measured_ra_um.notna().values
  y=t.measured_ra_um.values
  for m,pars in grid.items():
   for p in pars:
    if m=='zero':x=n*0.
    if m=='pass':x=-n
    if m=='turns':x=-n*d*r/60
    if m=='ring':
     x=np.exp(-n*d*r/(60*p))
     for f in [.25,.5,1,2,4]:np.testing.assert_allclose(x,np.exp(-n*d*r*f/(60*p*f)))
     np.testing.assert_allclose(x,np.cumprod(np.full(len(n),np.exp(-d*r/(60*p)))))
    if m=='wheel':x=np.exp(-n*d*w/p)
    if m.startswith('heat'):x=heat(t.step.values,p,1 if m=='heat' else t.depth.iloc[0]*r/1750,d)
    for k,j,obs,a in zip(t.pass_key,n,y,x):
     rows.append([i,r,k,j,d,m,p,a,a-x[early].mean(),obs-y[early].mean()])
u=pd.DataFrame(rows,columns='block rpm key index duration model parameter state delta actual'.split())
u.to_csv(D/'states.csv',index=False)
u=u[u['index']>5]
out=[];tuning=[]
for (d,m),v in u.groupby(['duration','model']):
 for scope,blocks in [('core',[i for i in range(1,17) if i not in (7,8,9)]),('full',list(range(1,17)))]:
  a=v[v.block.isin(blocks)]
  z=a[a.parameter==grid[m][0]]
  y=z.actual.values
  X=np.stack([a[a.parameter==p].delta.values for p in grid[m]])
  def fit(mask):
   b=X[:,mask]@y[mask]/np.maximum((X[:,mask]**2).sum(1),1e-18)
   return b if m.startswith('heat') else np.maximum(b,0)
  for test in ['block','rpm']:
   ids=z[test].values
   for k in sorted(set(ids)):
    tr=ids!=k
    loss=[]
    for j in blocks:
     va=(z.block.values==j)&tr
     if not va.any():continue
     b=fit(tr&~va)
     loss.append(np.abs(X[:,va]*b[:,None]-y[va]).mean(1))
    mean=np.mean(loss,0);best=int(np.argmin(mean))
    for p,l in zip(grid[m],mean):tuning.append([scope,test,k,d,m,p,l])
    b=fit(tr)[best]
    for key,i,obs,pred in zip(z.key[~tr],z.block[~tr],y[~tr],X[best,~tr]*b):
     out.append([scope,test,k,i,key,d,m,grid[m][best],b,obs,pred,pred-obs,abs(pred-obs)])
o=pd.DataFrame(out,columns='scope test held block key duration model parameter gain actual predicted residual error'.split())
o.to_csv(D/'state_oof.csv',index=False)
pd.DataFrame(tuning,columns='scope test held duration model parameter mae'.split()).to_csv(D/'tuning.csv',index=False)
e=o.groupby(['scope','test','duration','block','model']).error.mean().unstack()
e.to_csv(D/'state_errors.csv')
print(e.groupby(level=[0,1,2]).mean().to_string())
