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
 from scipy.signal import welch
 f,s=welch(x,fs=51200,nperseg=51200,noverlap=25600)
 return s[:,1000:3001]
if __name__=='__main__':
 assert len(p)==320
 with Pool(4) as pool:a=np.stack(pool.map(task,range(320)))
 np.savez_compressed(D/'power.npz',id=p.pass_key.to_numpy(str),hz=np.arange(1000,3001),power=a)
 print(a.shape)
