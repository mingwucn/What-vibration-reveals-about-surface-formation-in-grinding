from physics import transfer,observe,cut
import itertools,time,resource
import numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).parent
start=time.time()
assert observe(transfer(1,0,.02,0,400))[1]<1e-10
for f in [1,2]:
 assert observe(transfer(f,.5,0,0,400))[0]==f
t,ra,profile=next(cut(42,512))
assert abs(ra.mean()-1/(9*np.sqrt(3)))<1e-5
print('fixture s, peak KiB',time.time()-start,resource.getrusage(0).ru_maxrss)
contact=[];surface=[];tracks=[]
for rpm,order,e,tau,phase,scale in itertools.product([20,40,60,80],[0,1,2],[.1,.5,1.2],[0,.02,.1],[0,np.pi/2],[.95,1,1.05]):
 f=scale*(order*rpm/60 if order else 2)
 values=[observe(transfer(f,e,tau,phase,res)) for res in [100,200,400]]
 contact.append([rpm,order,e,tau,phase,scale,f,*np.ravel(values),values[1][0]==values[2][0] and abs(values[1][1]-values[2][1])<=.002])
c=pd.DataFrame(contact,columns='rpm order e tau phase scale hz peak100 cv100 peak200 cv200 peak cv converged'.split())
c.to_csv(D/'response.csv',index=False)
print('contact failures',len(c)-c.converged.sum(),'max CV change',abs(c.cv200-c.cv).max())
for seed,n in itertools.product([42,43,44],[128,256,512]):
 for turn,ra,x in cut(seed,n):
  surface.append([seed,n,turn,ra.mean(),ra.std(),*np.percentile(ra,[5,95])])
  if n==512 and seed==42:tracks.append(x)
np.save(D/'tracks.npy',tracks)
s=pd.DataFrame(surface,columns='seed n turn mean_ra sd p05 p95'.split())
s.to_csv(D/'surface.csv',index=False)
t=s.pivot(index=['seed','turn'],columns='n',values='mean_ra')
print('surface max relative difference',abs(t[256]/t[512]-1).max())
assert abs(t[256]/t[512]-1).max()<.01
