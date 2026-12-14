from pathlib import Path
import numpy as np,pandas as pd,itertools,time
from numba import njit
from multiprocessing import Pool
D=Path(__file__).parent
inp=pd.read_csv(D/'inputs.csv').groupby('block_id').first()
F=pd.read_csv(D/'forces.csv')
q=F[(F.mesh=='w6h1')&(F.stiffness==10000)&(F.preload==1)&(F.n==64)&(F['shape']=='mixed')]
with np.load(D/'loads.npz') as z:loads={int(r.depth):z[r.key][:,0] for r in q.itertuples()}
@njit(cache=False)
def sweep(pos,y,gap,phase,ratio,overlap,x):
 # mm throughout, transverse periodic track. gap is radial shortfall.
 length=np.pi*400
 deq=400*214/(400+214)
 span=np.sqrt(deq*overlap)/ratio
 for lap in [-1,0,1]:
  center=phase+lap*length
  lo=np.searchsorted(pos,center-span)
  hi=np.searchsorted(pos,center+span)
  for j in range(lo,hi):
   h=((pos[j]-center)*ratio)**2/deq+gap[j]
   if h>=overlap:continue
   reach=np.sqrt(.1*(overlap-h))
   low=int(np.floor((y[j]-reach)*len(x)/4))
   high=int(np.ceil((y[j]+reach)*len(x)/4))
   for k in range(low,high):
    v=h+((k+.5)*4/len(x)-y[j])**2/.1
    if v<overlap:x[k%len(x)]=min(x[k%len(x)],v)
def simulate(task):
 i,seed,n,duration,density,forcing,fraction=task
 t=inp.loc[i];f=t.rpm/60;speed=t.wheel*1000
 v=np.pi*214*f
 ratio=v/(speed+v)
 L=np.pi*400
 rng=np.random.default_rng(seed)
 starts=rng.uniform(0,L,20)
 origin=rng.random()
 size=rng.poisson(L*4*density)
 pos=np.sort(rng.uniform(0,L,size))
 y=rng.uniform(0,4,size);gap=rng.uniform(0,.01,size)
 force=loads[int(t.depth)]
 if forcing=='uniform':force=np.full(64,force.mean())
 sites=(origin+np.arange(5)/5)%1
 ind=(np.interp(sites,np.arange(64)/64,force,period=1)/1e5)**(2/3)
 ind*=fraction
 history=np.full((3,5,n),.003)
 rows=[];snap=[]
 for j,start in enumerate(starts):
  track=np.full((5,n),np.inf)
  for k,site in enumerate(sites):
   for rot in np.arange(site,duration*f,1):
    phase=(start+rot/f*speed)%L
    sweep(pos,y,gap,phase,ratio,ind[k],track[k])
  track+=np.maximum(0,.003-ind[:,None])
  history[1]=.003
  if j:history[2]+=t.depth*.001
  history=np.minimum(history,track)
  for m,name in enumerate(['retain','reset']):
   z=history[m].reshape(5,5,-1)
   ra=np.mean(abs(z-z.mean(axis=-1,keepdims=True)))*1000
   rows.append([fraction,i,j+1,seed,n,duration,density,forcing,name,ra,np.mean(~np.isfinite(track)),np.mean(history[m]>.01)])
 return rows
if __name__=='__main__':
 tasks=[(i,seed,2000,10,2,force,fraction) for i in inp.index for seed in [42,43,44] for force in ['mixed','uniform'] for fraction in [.25,.5]]
 head=simulate(tasks[0])
 with Pool(6) as pool:results=[head]+pool.map(simulate,tasks[1:])
 g=pd.DataFrame([r for part in results for r in part],columns='fraction block position seed n seconds density forcing boundary ra_um untouched high_stock'.split())
 g.to_csv(D/'partial.csv',index=False)
 print(g.groupby(['fraction','forcing','boundary'])[['ra_um','untouched']].mean())
