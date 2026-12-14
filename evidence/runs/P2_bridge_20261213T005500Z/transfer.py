from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
R,L=map(Path,sys.argv[1:])
g=pd.read_csv(R/'inputs.csv').groupby('block_id').first()
F=pd.read_csv(R/'forces.csv').query("mesh=='w6h1' and stiffness==10000 and shape=='mixed' and n==64 and preload==1")
z=np.load(R/'loads.npz')
def support(H,hz,load):
 k=1.5e5*(load/1e5)**(1/3)
 roller=1e4*(1+.03j)-(2*np.pi*hz)**2*.1/1000
 v=np.tile(k.astype(complex),(len(hz),1))
 v[:,1:]=1/(1/v[:,1:]+1/roller[:,None])
 A=v[:,:,None]*H
 I=np.eye(9);T=np.linalg.solve(I+A,A)
 assert abs(T-A@(I-T)).max()<1e-8
 return np.mean(abs(T[:,1:,0])**2,axis=1)
rows=[]
for mesh,eta in [(2,.02),(3,.02),(4,.02),(2,.01),(2,.04)]:
 files=[np.load(L/f'frf{mesh}_{eta}_200{suffix}.npz') for suffix in (['','_12.5'] if mesh==2 else [''])]
 H=np.stack([a['H'] for a in files],axis=1).reshape(-1,9,9)
 hz=np.stack([a['hz'] for a in files],axis=1).ravel()
 for dep in [20,30,40,50]:
  force=z[F[F.depth==dep].key.iloc[0]]
  gain=np.mean([support(H,hz,load) for load in force],axis=0)
  for b,t in g[g.depth==dep].iterrows():
   tau=np.sqrt(400*214/614*dep*.001)/(t.wheel*1000)
   pulse=np.sinc(hz*tau)**4
   for spacing in ([12.5,25,50] if mesh==2 else [25]):
    sl=slice(None,None,int(spacing/(hz[1]-hz[0])))
    rows.append([b,mesh,eta,spacing,tau,np.mean((gain*pulse)[sl]),np.mean(pulse[sl])])
q=pd.DataFrame(rows,columns='block mesh loss spacing tau fe flat'.split())
q.to_csv(D/'gains.csv',index=False)
u=q.query('loss==.02').pivot(index='block',columns=['mesh','spacing'],values='fe')
for k in [(2,50),(2,12.5),(3,25),(4,25)]:
 print(k,'fractional RMS change',abs(np.sqrt(u[k]/u[2,25])-1).max())
assert (q.fe>0).all() and abs(np.sqrt(u[3,25]/u[2,25])-1).max()<.02
assert abs(np.sqrt(u[2,12.5]/u[2,25])-1).max()<.02
