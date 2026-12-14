from pathlib import Path
import numpy as np,pandas as pd,itertools
D=Path(__file__).parent
C=np.load(D/'ports.npz')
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
def run(mesh,ks,depth,kind,n,pre=1):
 t=np.arange(n)*2*np.pi/n
 K=C[mesh]+np.cos(a[:,None]-a[None,:])/1000+np.diag([0]+[1/ks]*8)
 u=a[None,:]-t[:,None]
 g=np.tile([depth]+[pre]*8,(n,1)).astype(float)
 if kind in ['one','mixed']:g+=np.cos(u)
 if kind in ['two','mixed']:g+=2*np.cos(2*u)
 return solve(K,g/1000)
assert not solve(C['w6h1'],-np.ones((2,9))*.001)[0].any()
rows=[];cases={}
for mesh,k,depth,kind,pre in itertools.product(C.files,[1000,10000,100000],[20,30,40,50],['round','one','two','mixed'],[.5,1,2]):
 if (mesh!='w6h1' and (pre!=1 or k!=10000)) or (pre!=1 and k!=10000):continue
 for n in ([64,128,256] if mesh=='w6h1' and k==10000 and pre==1 else [64]):
  F,err=run(mesh,k,depth,kind,n,pre)
  f=F[:,0]
  if kind=='round':assert np.ptp(f)<1e-8
  if kind=='two':np.testing.assert_allclose(f[:n//2],f[n//2:],atol=1e-8)
  m=f.mean()
  assert m>0
  key=f'c{len(rows)}'
  cases[key]=F
  rows.append([key,mesh,k,depth,kind,pre,n,m,f.min(),f.max(),f.std()/m,*list(2*abs(np.fft.rfft(f))[1:5]/n/m),np.mean((F[:,1:]>1e-9).sum(1)),err])
q=pd.DataFrame(rows,columns='key mesh stiffness depth shape preload n mean minimum maximum cv a1 a2 a3 a4 supports residual'.split())
q.to_csv(D/'forces.csv',index=False)
np.savez_compressed(D/'loads.npz',**cases)
u=q[(q.stiffness==10000)&(q.preload==1)]
for what,col in [('mesh','mesh'),('angle','n')]:
 z=u[u.n==64] if what=='mesh' else u[u.mesh=='w6h1']
 for v in ['mean','a2']:
  p=z.pivot(index=['depth','shape'],columns=col,values=v)
  x,y=('w6h2','w6h1') if what=='mesh' else (128,256)
  print(what,v,'max change',abs(p[x]-p[y]).max(),'max mean relative' if v=='mean' else '',abs(p[x]/p[y]-1).max() if v=='mean' else '')
  if v=='mean':assert abs(p[x]/p[y]-1).max()<.01
print(q[(q.mesh=='w6h1')&(q.preload==1)&(q.depth==30)&(q.n==64)].round(5).to_string(index=False))
