import ngsolve as ng
from netgen.geom2d import SplineGeometry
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
 V=ng.VectorH1(mesh,order=3,complex=True)
 u,v=V.TnT()
 strain=lambda z:ng.Sym(ng.Grad(z))
 lam=E*nu/(1-nu**2);mu=E/(2*(1+nu))
 def load(expr):
  L=ng.LinearForm(V);L+=expr;L.Assemble()
  return L.vec.FV().NumPy().copy()
 X,Y=ng.x,ng.y
 ds=ng.ds('out',bonus_intorder=8)
 radial=-(X*v[0]+Y*v[1])/R
 F=[]
 for th in angles:
  p=ng.exp(-((X-R*np.cos(th))**2+(Y-R*np.sin(th))**2)/8)
  norm=ng.Integrate(p*ds,mesh)
  F.append(load(p*radial*ds)/norm)
 B=np.stack(F,axis=1)
 f=ng.Parameter(5000)
 T=ng.BilinearForm(V,symmetric=True)
 T+=w*((1+1j*eta)*(2*mu*ng.InnerProduct(strain(u),strain(v))+lam*ng.div(u)*ng.div(v))-(2*np.pi*f)**2*7.85e-9*ng.InnerProduct(u,v))*ng.dx
 vec=ng.GridFunction(V).vec.CreateVector()
 out=vec.CreateVector()
 responses=[];errors=[]
 for hz in grid:
  f.Set(float(hz));T.Assemble()
  inv=T.mat.Inverse(V.FreeDofs(),inverse='sparsecholesky')
  vals=[];res=[]
  for b in F:
   vec.FV().NumPy()[:]=b
   out.data=inv*vec
   vals.append(B.T@out.FV().NumPy())
   res.append(ng.Norm(T.mat*out-vec)/ng.Norm(vec))
  mat=np.stack(vals,axis=1)
  err=max(res);sym=np.linalg.norm(mat-mat.T)/np.linalg.norm(mat)
  assert err<1e-5 and sym<1e-6,(err,sym)
  assert np.linalg.eigvalsh(-mat.imag).min()>-1e-10
  responses.append(mat);errors.append([err,sym])
  if len(responses)%25==0:print(h,hz,len(responses),time.time()-start)
 print('DOFs',V.ndof,'max errors',np.max(errors,axis=0))
 np.savez(D/f'frf{h}_{eta}_{len(grid)}{suffix}.npz',H=responses,hz=grid,errors=errors,dofs=V.ndof)
import sys
start=time.time()
eta=float(sys.argv[2]);suffix='' if len(sys.argv)==4 else '_'+sys.argv[4]
start_hz=5000+(float(sys.argv[4]) if suffix else 0)
grid=np.arange(start_hz,10000,25)[:int(sys.argv[3])]
ring(int(sys.argv[1]),6)
