from pathlib import Path
import numpy as np,pandas as pd,sys,io,hashlib
from nptdms import TdmsFile
from multiprocessing import Pool
D=Path(__file__).parent
M=Path(sys.argv[1])
p=pd.read_csv(M/'passes.csv')
env=np.load(M/'envelopes.npy')
rpm=np.arange(20,81,20);wheel=np.arange(25,41,5)
def task(i):
 r=p.iloc[i]
 raw=Path('data/Vibration',r.pass_key,'Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 t=TdmsFile.read(io.BytesIO(raw))
 name=t.properties.get('name','')
 g=t.groups()[0]
 x=[]
 for k in 'XYZ':
  c=g[k+'轴振动'];offset=(len(c)-409600)//2
  x.append(c[offset:offset+409600])
 v=np.stack(x);v-=v.mean(1,keepdims=True)
 power=abs(np.fft.rfft(v*np.hanning(v.shape[1])))[:,:1500]**2
 return power,name
if __name__=='__main__':
 with Pool(4) as pool:
  q=[]
  for i,t in enumerate(pool.imap(task,range(320))):
   q.append(t)
   if i%80==79:print(i+1)
 print('root names',pd.Series([n for _,n in q]).value_counts().head())
 power=np.stack([x for x,_ in q])
 y=env-env.mean(-1,keepdims=True)
 e=abs(np.fft.rfft(y*np.hanning(800)))**2
 e/=e[:,:,2:41].sum(2,keepdims=True)
 np.savez_compressed(D/'power.npz',id=p.pass_key.to_numpy(dtype='U8'),xyz=power.astype('float32'),env=e[:,:,:41].astype('float32'))
