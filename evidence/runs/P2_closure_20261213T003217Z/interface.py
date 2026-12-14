import numpy as np,pandas as pd,sys
from pathlib import Path
from itertools import product
D=Path(__file__).parent
R=Path(sys.argv[1])
loads=np.load(R/'loads.npz')
table=pd.read_csv(R/'forces.csv')
q=table.query("mesh=='w6h1' and stiffness==10000 and depth==30 and shape=='mixed' and preload==1 and n==64")
assert len(q)==1
angles=np.deg2rad([103,118,144,160,-103,-118,-144,-160])
P=np.stack([np.cos(angles),np.sin(angles),np.ones(8)])
def reaction(H,hz,mass,index):
 f=loads[q.key.iloc[0]][index]
 k=1.5e5*(f/1e5)**(1/3)
 roller=1e4*(1+.03j)-(2*np.pi*hz)**2*mass/1000
 z=np.tile(k.astype(complex),(len(hz),1))
 z[:,1:]=1/(1/z[:,1:]+1/roller[:,None])
 A=z[:,:,None]*H
 T=np.linalg.solve(np.eye(9)+A,A)
 assert np.max(abs(T-A@(np.eye(9)-T)))<1e-8
 return P@T[:,1:,:]
def observe(B,p):
 S=(B*np.r_[1,[p]*8])@B.conj().transpose(0,2,1)
 d=np.sqrt(S.diagonal(axis1=1,axis2=2).real)
 J=S/d[:,:,None]/d[:,None,:]
 Z=np.stack([abs(J[:,j,k])**2 for j,k in [(0,1),(0,2),(1,2)]],1)
 if p==0:np.testing.assert_allclose(Z,1,atol=1e-8)
 return Z
rows=[]
for h,eta in [(4,.02),(3,.02),(2,.02),(2,.01),(2,.04)]:
 f=np.load(D/f'frf{h}_{eta}_200.npz')
 H=f['H'];hz=f['hz']
 for mass,idx in product([.1,.5],[0,16]):
  B=reaction(H,hz,mass,idx)
  for p in [0,.01,.1,1]:
   Z=observe(B,p)
   for step in [1,2]:
    for band,i,j in [('lo',0,100),('hi',100,200),('five',0,40),('six',40,80)]:
     rows.append([h,eta,mass,idx,p,step*25,band,*np.median(Z[i:j:step],axis=0)])
r=pd.DataFrame(rows,columns='h eta mass index ratio spacing band cos_sin cos_sum sin_sum'.split())
r.to_csv(D/'fixture.csv',index=False)
v=r.query('eta==.02').set_index(['mass','index','ratio','band','h','spacing'])
a=v.xs((2,25),level=['h','spacing'])
for k in [(4,25),(3,25),(2,50)]:
 print(k,'max difference',abs(a-v.xs(k,level=['h','spacing'])).max().max())
w=r.query('h==2 and spacing==25 and ratio>0').copy()
w['average']=w.iloc[:,-3:].mean(axis=1)
d=w.pivot(index=['eta','mass','index','ratio'],columns='band',values='average')
print('sensitivity', (d.hi-d.lo).describe())
b=pd.read_csv(D/'band_blocks.csv').query("window2=='center'")
print('maximum observed per pair',b.groupby('band')[['XY','XZ','YZ']].max())
