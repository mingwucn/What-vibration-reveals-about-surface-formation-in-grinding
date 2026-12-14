import ngsolve as ng
from netgen.geom2d import SplineGeometry
from scipy.sparse import coo_matrix,bmat,csc_matrix
from scipy.sparse.linalg import splu
from pathlib import Path
import numpy as np,time,resource
D=Path(__file__).parent
ng.SetNumThreads(1)
angles=np.deg2rad([0,103,118,144,160,-103,-118,-144,-160])
def ring(h,wall,snapshot=False):
 R=107.;a=R-wall;E=201000.;nu=.27;w=15.
 geo=SplineGeometry()
 geo.AddCircle((0,0),R,bc='out',leftdomain=1,rightdomain=0)
 geo.AddCircle((0,0),a,bc='in',leftdomain=0,rightdomain=1)
 mesh=ng.Mesh(geo.GenerateMesh(maxh=h));mesh.Curve(3)
 V=ng.VectorH1(mesh,order=3)
 u,v=V.TnT()
 strain=lambda z:ng.Sym(ng.Grad(z))
 lam=E*nu/(1-nu**2);mu=E/(2*(1+nu))
 K=ng.BilinearForm(V)
 K+=w*(2*mu*ng.InnerProduct(strain(u),strain(v))+lam*ng.div(u)*ng.div(v))*ng.dx
 K.Assemble()
 i,j,x=K.mat.COO()
 A=coo_matrix((x,(i,j)),shape=(V.ndof,V.ndof)).tocsc()
 def load(expr):
  L=ng.LinearForm(V);L+=expr;L.Assemble()
  return L.vec.FV().NumPy().copy()
 X,Y=ng.x,ng.y
 Q=np.column_stack([load(q*ng.dx) for q in [v[0],v[1],(X*v[1]-Y*v[0])/R]])
 Q=csc_matrix(Q/np.linalg.norm(Q,axis=0)*E)
 ds=ng.ds('out',bonus_intorder=8)
 radial=-(X*v[0]+Y*v[1])/R
 F=[]
 for th in angles:
  p=ng.exp(-((X-R*np.cos(th))**2+(Y-R*np.sin(th))**2)/8)
  norm=ng.Integrate(p*ds,mesh)
  F.append(load(p*radial*ds)/norm)
 B=np.stack(F+[load(w*radial*ds)],axis=1)
 # Remove three rigid modes analytically before sparse factorization.
 from scipy.linalg import qr
 rigid=[]
 for field in [(1,0),(0,1),(-Y/R,X/R)]:
  z=ng.GridFunction(V);z.Set(ng.CoefficientFunction(field))
  rigid.append(z.vec.FV().NumPy().copy())
 Z=np.column_stack(rigid)
 assert np.linalg.norm(A@Z)/np.linalg.norm(A.data)<1e-10
 rhs=B-Q@np.linalg.solve(Z.T@Q.toarray(),Z.T@B)
 free=np.ones(V.ndof,bool)
 free[qr(Z.T,mode='economic',pivoting=True)[2][:3]]=False
 sol=np.zeros_like(B)
 print('assembled',V.ndof,A.nnz,flush=True)
 sol[free]=splu(A[free][:,free].tocsc(),permc_spec='COLAMD',diag_pivot_thresh=0.0,options={'SymmetricMode':True}).solve(rhs[free])
 sol-=Z@np.linalg.solve(Q.T@Z,Q.T@sol)
 assert np.linalg.norm(A@sol-rhs)/np.linalg.norm(rhs)<1e-6
 C=B[:,:9].T@sol[:,:9]
 exact=R/E*((R**2+a**2)/(R**2-a**2)-nu)
 pressure=B[:,-1]@sol[:,-1]/(2*np.pi*R*w)
 if snapshot:
  import csv
  with (D/'forces.csv').open() as stream:
   case=next(z for z in csv.DictReader(stream) if z['mesh']=='w6h1' and z['shape']=='mixed' and float(z['preload'])==1 and float(z['depth'])==30 and int(z['n'])==64 and int(z['stiffness'])==10000)
  N=np.load(D/'loads.npz')[case['key']][0]
  np.testing.assert_allclose(C,np.load(D/'ports.npz')['w6h1'],atol=1e-10)
  field=ng.GridFunction(V)
  field.vec.FV().NumPy()[:]=sol[:,:9]@N
  phi=np.linspace(0,2*np.pi,721);rad=np.linspace(a+.02,R-.02,13)
  xx=rad[:,None]*np.cos(phi);yy=rad[:,None]*np.sin(phi)
  disp=np.array([field(mesh(float(i),float(j))) for i,j in zip(xx.flat,yy.flat)]).reshape(*xx.shape,2)
  assert np.isfinite(disp).all()
  np.savez(D/'field.npz',x=xx,y=yy,ux=disp[:,:,0],uy=disp[:,:,1],angle=angles,load=N)
 print(h,wall,V.ndof,'pressure',pressure,exact,'recip',abs(C-C.T).max(),'eig',np.linalg.eigvalsh(C)[0])
 assert abs(pressure/exact-1)<.001 and abs(C-C.T).max()<1e-7 and np.linalg.eigvalsh(C)[0]>0
 return C,V.ndof,pressure,exact
if __name__=='__main__':
 import sys
 if "--field" in sys.argv:
  ring(1,6,True);sys.exit()
 import csv
 with (D/'mesh_verified.csv').open('w') as f:
  writer=csv.writer(f);writer.writerow(['h','wall','dofs','pressure','exact','seconds','peak_kib'])
  cases={}
  for wall,h in [(6,4),(6,2),(6,1),(4,2),(8,2)]:
   t=time.time();C,n,x,a=ring(h,wall)
   cases[f'w{wall}h{h}']=C
   writer.writerow([h,wall,n,x,a,time.time()-t,resource.getrusage(0).ru_maxrss]);f.flush()
   print('elapsed',time.time()-t,'rss',resource.getrusage(0).ru_maxrss)
  np.savez(D/'ports.npz',**cases)
