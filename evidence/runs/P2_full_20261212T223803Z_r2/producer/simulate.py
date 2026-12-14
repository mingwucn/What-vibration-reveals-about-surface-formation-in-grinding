from forward import solve
from observe import peak
import numpy as np,pandas as pd,sys,itertools,time,resource
from pathlib import Path
D=Path(sys.argv[1])
t=time.monotonic()
assert not solve(1,2,.1,0,1,0)[0].any()
assert peak(solve(1,2,.1,0,1)[0])==1 and peak(solve(80/60,2,.1,0,1)[0])==1.375
print('fixture seconds and peak KiB',time.monotonic()-t,resource.getrusage(0).ru_maxrss)
rows=[]
for f,fn,z,p,r in itertools.product([1/3,2/3,1,4/3],[2,5],[.1,.5],[0,np.pi/2],[.95,1,1.05]):
 for level in [1,2,4]:
  q,err=solve(f*r,fn,z,p,level)
  y=1+.1*q
  assert min(y)>0
  rows.append([f,fn,z,p,r,level,err,peak(y),peak(y,5)])
df=pd.DataFrame(rows,columns='drive fn damping phase factor refinement error peak wide'.split())
print(df.groupby('refinement').error.max())
assert df.groupby(['drive','fn','damping','phase','factor'])[['peak','wide']].nunique().max().max()==1
assert df[df.refinement==4].error.max()<1e-4
df.to_csv(D/'simulation.csv',index=False)
