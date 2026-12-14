from pathlib import Path
import numpy as np,pandas as pd,sys,io,hashlib,time,resource
from nptdms import TdmsFile
from scipy.signal import butter,sosfiltfilt
from multiprocessing import Pool
D=Path(__file__).parent
M=Path(sys.argv[1])
p=pd.read_csv(M/'passes.csv')
bands=[(5000,10000),(100,1000),(1000,3000),(3000,5000),(5000,7000),(7000,10000)]
filters=[butter(6,b,fs=51200,btype='bandpass',output='sos') for b in bands]
def task(i):
 r=p.iloc[i]
 raw=Path('data/Vibration',r.pass_key,'Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 g=TdmsFile.read(io.BytesIO(raw)).groups()[0]
 ch=[g[k+'轴振动'] for k in 'XYZ']
 assert len({(len(c),c.properties['wf_start_time'],c.properties['wf_increment'],c.properties['wf_start_offset']) for c in ch})==1
 a=(len(ch[0])-409600)//2
 assert a>=0 and np.isclose(ch[0].properties['wf_increment'],1/51200)
 x=np.stack([c[a:a+409600] for c in ch])
 out=[]
 for (l,h),s in zip(bands,filters):
  v=np.sqrt((sosfiltfilt(s,x)**2).mean(1))
  if l==5000 and h==10000:np.testing.assert_allclose(v,[r.Xrms,r.Yrms,r.Zrms],atol=1e-10,rtol=1e-9)
  out.append([r.pass_key,l,h,*v])
 return out
if __name__=='__main__':
 t=time.time();one=task(0);print('pilot',time.time()-t,resource.getrusage(0).ru_maxrss)
 with Pool(4) as pool:
  for i,q in enumerate(pool.imap(task,range(1,len(p))),2):
   one.extend(q)
   if i%80==0:print(i)
 b=pd.DataFrame(one,columns='id low high X Y Z'.split())
 assert len(b)==1920 and (b[['X','Y','Z']]>0).all().all()
 b.to_csv(D/'bands.csv',index=False)
