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
 H=ng.BilinearForm(V)
 H+=7.85e-9*w*ng.InnerProduct(u,v)*ng.dx
 H.Assemble()
 i,j,x=H.mat.COO()
 mass=coo_matrix((x,(i,j)),shape=A.shape).tocsc()
 P=sol[:,:9]
 np.testing.assert_allclose(C,np.load(Path(sys.argv[1])/'ports.npz')[f'w6h{h}'],atol=1e-10)
 np.testing.assert_allclose(P.T@(A@P),C,atol=1e-9)
 m=np.pi*(R**2-a**2)*w*7.85e-9
 np.testing.assert_allclose(Z[:,:2].T@(mass@Z[:,:2]),np.eye(2)*m,atol=1e-10)
 np.savez(D/f'basis{h}.npz',C=(C+C.T)/2,M=P.T@(mass@P),m=m)
import sys
for h in [2,1]:ring(h,6)
