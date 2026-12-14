import numpy as np
def peak(y,upper=2):
 p=abs(np.fft.rfft((y-y.mean(axis=-1,keepdims=True))*np.hanning(800),axis=-1))**2
 return (2+np.argmax(p[...,2:int(upper*8)+1],axis=-1))/8
