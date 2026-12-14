from pathlib import Path
import pandas as pd,numpy as np,sys,io,subprocess
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).parent
exec((D/'run.py').read_text().split('def job(')[0])
def job(args):
 b,s,advance=args;t=p.loc[b]
 f=z[F[F.depth==t.depth].key.iloc[0]][:,0]
 cap=(np.interp(.1+np.arange(5)/5,np.arange(64)/64,f,period=1)/1e5)**(2/3)
 inp=' '.join(map(str,[b,s,4000,2,t.wheel,t.rpm,t.depth,*cap]))+'\n'
 data=subprocess.check_output([D/'grit',str(advance)],input=inp,text=True)
 return pd.read_csv(io.StringIO(data)).assign(advance=advance)
with ThreadPoolExecutor(6) as pool:
 g=pd.concat(pool.map(job,[(b,s,f) for b in p.index for s in [42,43,44] for f in [.005,.01,.04]]))
assert len(g)==2880 and g.balance.max()<1e-9
g.to_csv(D/'extra.csv',index=False)
