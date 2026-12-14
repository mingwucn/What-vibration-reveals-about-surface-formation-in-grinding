from forward import solve
from observe import peak
import numpy as np,pandas as pd,sys,itertools
from pathlib import Path
D=Path(sys.argv[1])
rows=[]
for f,fn,z,p,r in itertools.product([2/3,4/3,2,8/3],[2,5],[.1,.5],[0,np.pi/2],[.95,1,1.05]):
 for level in [1,2,4]:
  q,err=solve(f*r,fn,z,p,level)
  rows.append([f,fn,z,p,r,level,err,peak(1+.1*q,5)])
s=pd.DataFrame(rows,columns='drive fn damping phase factor refinement error peak'.split())
print(s.groupby('refinement').error.max())
assert s.groupby(['drive','fn','damping','phase','factor']).peak.nunique().max()==1
assert s[s.refinement==4].error.max()<1e-4
s.to_csv(D/'harmonic.csv',index=False)
s=s[s.refinement==4]
d=pd.read_csv(D/'cohort.csv')
rng=np.random.default_rng(42)
def corr(x,y):
 return pd.Series(x).corr(pd.Series(y),method='spearman')
rows=[]
for name in ['envelopes','band']:
 env=np.load(D/(name+'.npy'))
 d[name]=peak(env,5)
 p=abs(np.fft.rfft((env-env.mean(1,keepdims=True))*np.hanning(800)))**2
 freq=np.arange(2,41)/8
 mask=abs(freq[None,:]-d.rpm.values[:,None]/30)<=.125
 d[name+'_power']=(p[:,2:41]*mask).sum(1)/p[:,2:41].sum(1)
 for b,t in d.groupby('block_id'):
  x=t[name].values
  med=np.median(x)
  lo,hi=np.percentile(np.median(rng.choice(x,(2000,len(t))),axis=1),[2.5,97.5])
  y=t.measured_ra_um
  r=t[['vZ_5000','measured_ra_um']].rank().values
  u=np.column_stack([np.ones(len(t)),np.arange(len(t))])
  res=r-u@np.linalg.lstsq(u,r,rcond=None)[0]
  for model,f in [('twice',t.rpm.iloc[0]/30),('fixed',2)]:
   z=s[np.isclose(s.drive,f)]
   a,k=z.peak.min(),z.peak.max()
   status='inside' if lo>=k-.125 and hi<=a+.125 else 'outside' if hi<a-.125 or lo>k+.125 else 'ambiguous'
   rows.append([name,b,t.rpm.iloc[0],model,med,lo,hi,a,k,med-z[z.factor==1].peak.median(),status,corr(t[name+'_power'],y),np.corrcoef(res.T)[0,1],t[name+'_power'].median()])
q=pd.DataFrame(rows,columns='source block rpm model observed low high sim_low sim_high delta status power_rho adjusted_rho median_power'.split())
q.to_csv(D/'harmonic_check.csv',index=False)
d[['pass_key','envelopes','band','envelopes_power','band_power']].to_csv(D/'harmonic_inputs.csv',index=False)
z=q[~q.block.isin([7,8,9])]
print(z.groupby(['source','rpm','model','status']).size())
print(z.groupby('source')[['power_rho','adjusted_rho']].median())
