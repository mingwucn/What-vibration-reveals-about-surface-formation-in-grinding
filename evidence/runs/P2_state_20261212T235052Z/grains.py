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
 i,seed,n,duration,density,forcing=task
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
 assert np.all(ind>.003)
 history=np.full((3,5,n),.003)
 rows=[];snap=[]
 for j,start in enumerate(starts):
  track=np.full((5,n),np.inf)
  for k,site in enumerate(sites):
   for rot in np.arange(site,duration*f,1):
    phase=(start+rot/f*speed)%L
    sweep(pos,y,gap,phase,ratio,ind[k],track[k])
  history[1]=.003
  if j:history[2]+=t.depth*.001
  history=np.minimum(history,track)
  if i==3 and seed==42 and n==2000 and density==2 and duration==10 and forcing=='mixed' and j in [0,4,19]:snap.append(history[:,0].copy())
  for m,name in enumerate(['retain','reset','infeed']):
   z=history[m].reshape(5,5,-1)
   ra=np.mean(abs(z-z.mean(axis=-1,keepdims=True)))*1000
   rows.append([i,j+1,seed,n,duration,density,forcing,name,ra,np.mean(~np.isfinite(track)),np.mean(history[m]>.01)])
 if snap:np.save(D/'sections.npy',np.array(snap))
 return rows
if __name__=='__main__':
 t=time.time()
 bench=[simulate((3,42,n,10,2,'mixed')) for n in [1000,2000,4000]]
 print('benchmark seconds',time.time()-t)
 tasks=[(i,seed,2000,10,2,force) for i in inp.index for seed in [42,43,44] for force in ['mixed','uniform'] if not (i==3 and seed==42 and force=='mixed')]
 tasks.extend((i,42,2000,duration,density,'mixed') for i in inp.index for duration,density in [(8,2),(12,2),(10,1),(10,4)])
 with Pool(6) as pool:results=pool.map(simulate,tasks)
 g=pd.DataFrame([r for part in bench+results for r in part],columns='block position seed n seconds density forcing boundary ra_um untouched high_stock'.split())
 g.to_csv(D/'micro.csv',index=False)
 ref=g[(g.block==3)&(g.seed==42)&(g.density==2)&(g.seconds==10)&(g.forcing=='mixed')].groupby(['n','boundary']).ra_um.mean().unstack()
 print(ref,'max relative',abs(ref.loc[2000]/ref.loc[4000]-1).max())
 assert abs(ref.loc[2000]/ref.loc[4000]-1).max()<.02
 q=g[(g.n==2000)&(g.density==2)&(g.seconds==10)]
 print(q.groupby(['forcing','boundary'])[['ra_um','untouched','high_stock']].mean())
 print(q.groupby(['forcing','boundary','position']).ra_um.mean().unstack().iloc[:,[0,4,19]])
 assert np.allclose(q[q.position==1].groupby(['block','seed','forcing']).ra_um.std(),0)
