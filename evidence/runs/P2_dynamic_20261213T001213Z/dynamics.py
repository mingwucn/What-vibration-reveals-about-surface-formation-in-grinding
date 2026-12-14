import numpy as np,pandas as pd,sys
from scipy.linalg import eigh
from pathlib import Path
D=Path(__file__).parent
R=Path(sys.argv[1])
a=np.deg2rad([0,103,118,144,160,-103,-118,-144,-160])
def solve(K,g):
 # Newton on compatible indentation d=g-C F(d) with line search
 def force(d):return 1e5*np.maximum(d,0)**1.5
 def res(d):return d+force(d)@K.T-g
 d=g.copy()
 for it in range(100):
  r=res(d)
  if abs(r).max()<1e-12:break
  J=np.eye(9)+K[None,:,:]*(1.5e5*np.sqrt(np.maximum(d,0)))[:,None,:]
  step=np.linalg.solve(J,r[...,None])[...,0]
  new=d-step
  for _ in range(30):
   bad=np.linalg.norm(res(new),axis=1)>np.linalg.norm(r,axis=1)
   if not bad.any():break
   new[bad]=(d[bad]+new[bad])/2
  d=new
 f=force(d)
 err=abs(f-force(g-f@K.T)).max()
 assert err<1e-6 and np.isfinite(f).all(),err
 return f,err
static=pd.read_csv(R/'forces.csv')
loads=np.load(R/'loads.npz')
rows=[];waves={}
def amp(f):return 2*abs(np.fft.rfft(f,axis=0)[2])/f.sum(0)
def run(h,n,rpm,kg=.1,z=.03,roundcase=False):
 b=np.load(D/f'basis{h}.npz');C=b['C']
 lam,V=eigh(C,b['M'])
 w=np.sqrt(np.r_[lam,[1000/b['m']]*2,[1e7/kg]*8])
 B=np.column_stack([C@V,np.cos(a)/np.sqrt(b['m']),np.sin(a)/np.sqrt(b['m']),np.eye(9)[:,1:]*np.sqrt(1000/kg)])
 K=(B/w**2)@B.T
 np.testing.assert_allclose(K,C+np.cos(a[:,None]-a[None,:])/1000+np.diag([0]+[.0001]*8),atol=1e-10)
 depth=[20,30,40,50]
 def gap(i):
  u=a-i*2*np.pi/n
  return (np.array([[v]+[1]*8 for v in depth])+(0 if roundcase else np.cos(u)+2*np.cos(2*u)))/1000
 f0=solve(K,gap(0))[0]
 ref=static[(static.mesh==f'w6h{h}')&(static.n==64)&(static.stiffness==10000)&(static.preload==1)&(static['shape']==('round' if roundcase else 'mixed'))].sort_values('depth')
 np.testing.assert_allclose(f0,np.stack([loads[k][0] for k in ref.key]),atol=1e-7)
 q=f0@B/w**2;v=q*0
 gamma=1-1/np.sqrt(2);dt=60/rpm/n;d=dt*gamma
 den=1+2*d*z*w+(d*w)**2
 T=(B*(d*d/den))@B.T
 def stage(q,v,i):
  free=(v-d*w*w*q)/den
  F,err=solve(T,gap(i)-(q+d*free)@B.T)
  vv=free+d*(F@B)/den
  return q+d*vv,vv,F,err
 hist=[];res=0
 for i in range(3*n):
  p,u,_,e=stage(q,v,i+gamma)
  r=(1-gamma)/gamma
  q,v,f,e2=stage(q+r*(p-q),v+r*(u-v),i+1)
  hist.append(f);res=max(res,e,e2)
 hist=np.array(hist)
 if roundcase:assert abs(hist-f0).max()<1e-7
 f=hist[:,:,0];A=amp(f[-n:]);drift=abs(A-amp(f[-2*n:-n]))
 assert drift.max()<1e-4
 key='r'+str(len(waves));waves[key]=hist
 for j,dep in enumerate(depth):
  rows.append([key,h,n,rpm,kg,z,roundcase,dep,w.min()/2/np.pi,A[j],ref.a2.iloc[j],drift[j],res,np.mean(hist[-n:,j,1:]<=1e-9)])
 print(key,h,n,rpm,kg,z,A,flush=True)
run(1,128,80,roundcase=True)
for rpm in [60,80]:
 for n in [128,256,512]:run(1,n,rpm)
 run(2,512,rpm)
 run(1,512,rpm,.5)
 run(1,512,rpm,.1,.01)
g=pd.DataFrame(rows,columns='key h n rpm kg damping roundcase depth min_free_hz dynamic static drift residual open_fraction'.split())
g.to_csv(D/'response.csv',index=False)
np.savez_compressed(D/'transients.npz',**waves)
t=g[(~g.roundcase)&(g.kg==.1)&(g.damping==.03)].pivot(index=['rpm','depth'],columns=['h','n'],values='dynamic')
for k in [(1,256),(2,512)]:
 diff=abs(t[1,512]-t[k]).max()
 print('change',k,diff);assert diff<1e-4
