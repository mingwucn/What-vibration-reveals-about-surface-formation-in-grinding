import numpy as np
def solve(f,fn,z,phase,level,amp=1):
 w=2*np.pi*f
 n=2*np.pi*fn
 H=amp*n*n*np.exp(1j*phase)/(n*n-w*w+2j*z*n*w)
 x=H.real
 v=-w*H.imag
 def rhs(t,x,v):
  return v,n*n*(amp*np.cos(w*t+phase)-x)-2*z*n*v
 dt=.01/level
 out=[]
 for j in range(800*level):
  t=j*dt
  if j%level==0:out.append(x)
  a,b=rhs(t,x,v)
  c,d=rhs(t+dt/2,x+a*dt/2,v+b*dt/2)
  e,g=rhs(t+dt/2,x+c*dt/2,v+d*dt/2)
  h,k=rhs(t+dt,x+e*dt,v+g*dt)
  x+=dt*(a+2*c+2*e+h)/6
  v+=dt*(b+2*d+2*g+k)/6
 y=np.asarray(out)
 ref=(H*np.exp(1j*w*np.arange(800)/100)).real
 return y,np.max(abs(y-ref))
