from pathlib import Path
import numpy as np,pandas as pd,sys,subprocess,io
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).parent
R=Path(sys.argv[1])
p=pd.read_csv(R/'inputs.csv').groupby('block_id').first()
F=pd.read_csv(R/'forces.csv').query("mesh=='w6h1' and stiffness==10000 and shape=='mixed' and n==64 and preload==1")
z=np.load(R/'loads.npz')
def job(args):
 b,s,n,d=args;t=p.loc[b]
 f=z[F[F.depth==t.depth].key.iloc[0]][:,0]
 cap=(np.interp(.1+np.arange(5)/5,np.arange(64)/64,f,period=1)/1e5)**(2/3)
 inp=' '.join(map(str,[b,s,n,d,t.wheel,t.rpm,t.depth,*cap]))+'\n'
 return subprocess.check_output([D/'grit'],input=inp,text=True)
pilot=sys.argv[2]=='pilot'
tasks=[(3,42,n,2) for n in (1000,2000,4000)] if pilot else [(b,s,4000,d) for b in p.index for s,d in [(42,2),(43,2),(44,2),(42,1),(42,4)]]
with ThreadPoolExecutor(1 if pilot else 6) as pool:
 g=pd.concat([pd.read_csv(io.StringIO(x)) for x in pool.map(job,tasks)])
assert len(g)==len(tasks)*160
print(g.shape,'max balance',g.balance.max())
g.to_csv(D/('bench.csv' if pilot else 'grain.csv'),index=False)
if pilot:
 for name in ['ra','cut2','all2']:
  a=g.assign(y=g[name] if name=='ra' else np.sqrt(g[name])).groupby(['mode','h0','n']).y.mean().unstack()
  print(name,(a[2000]/a[4000]-1).abs().max())
