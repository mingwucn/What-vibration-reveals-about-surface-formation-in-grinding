import numpy as np
def transfer(f,e,tau,phase,res):
 n=int(np.ceil(res/f))
 t=np.arange(n)/n
 q=np.maximum(1+e*np.cos(2*np.pi*t+phase),0)**1.5
 coeff=np.fft.rfft(q)/(1+2j*np.pi*f*tau*np.arange(n//2+1))
 u=np.fft.irfft(coeff,n=n)
 return np.interp(np.arange(800)*f/100%1,t,u,period=1)
def observe(y):
 p=abs(np.fft.rfft((y-y.mean())*np.hanning(800)))[2:41]**2
 return (p.argmax()+2)/8,y.std()/y.mean()
def cut(seed,n):
 rng=np.random.default_rng(seed)
 x=(np.arange(n)+.5)/n
 stock=np.ones((256,n))
 for turn in range(1,17):
  distance=((x-rng.uniform(size=(256,1))+.5)%1)-.5
  stock=np.minimum(stock,distance**2)
  yield turn,np.abs(stock-stock.mean(axis=1,keepdims=True)).mean(axis=1),stock[0].copy()
