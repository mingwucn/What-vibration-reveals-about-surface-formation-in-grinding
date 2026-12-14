from pathlib import Path
import pandas as pd,numpy as np,sys
D=Path(__file__).parent
exec((D/'interface.py').read_text().split('\nrows=[]')[0])
r=pd.read_csv(D/'fixture.csv').query("h==2 and spacing==25")
out=[]
for eta in [.01,.02,.04]:
 files=[np.load(D/f'frf2_{eta}_200{suffix}.npz') for suffix in ['','_12.5']]
 H=np.stack([f['H'] for f in files],axis=1).reshape(-1,9,9)
 hz=np.stack([f['hz'] for f in files],axis=1).ravel()
 assert np.all(np.diff(hz)==12.5)
 for mass,idx in product([.1,.5],[0,16]):
  B=reaction(H,hz,mass,idx)
  for p in [0,.01,.1,1]:
   Z=observe(B,p)
   for band,i,j in [('lo',0,200),('hi',200,400),('five',0,80),('six',80,160)]:
    v=r[(r.eta==eta)&(r.mass==mass)&(r['index']==idx)&(r.ratio==p)&(r.band==band)].iloc[0,-3:].to_numpy(dtype=float)
    np.testing.assert_allclose(np.median(Z[i:j:2],axis=0),v,atol=1e-8)
    a=np.median(Z[i:j],axis=0)
    out.append([eta,mass,idx,p,band,*a,abs(a-v).max()])
q=pd.DataFrame(out,columns='eta mass index ratio band cos_sin cos_sum sin_sum max_error'.split())
q.to_csv(D/'refined.csv',index=False)
print(q.groupby('eta').max_error.max())
print(q.nlargest(3,'max_error'))
