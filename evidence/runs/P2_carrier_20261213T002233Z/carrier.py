import numpy as np,pandas as pd,sys,io,hashlib
from pathlib import Path
from scipy.signal import butter,sosfiltfilt,iirpeak,lfilter
from multiprocessing import Pool
D=Path(__file__).parent
fs=51200;N=fs*8
bands=[(5000,7500),(7500,10000),(5000,10000)]
filters=[butter(6,b,fs=fs,btype='bandpass',output='sos') for b in bands]
def metrics(x,rpm):
 f=rpm/60
 edges=np.ceil(np.arange(int(8*f)*32+1)*1600/f).astype(int)
 out={}
 for i,s in enumerate(filters):
  y=sosfiltfilt(s,x)
  c=np.column_stack([np.zeros(3),np.cumsum(y*y,axis=1)])
  m=np.sqrt(np.diff(c[:,edges])/np.diff(edges)).reshape(3,-1,32).mean(1)
  z=2*np.fft.rfft(m)[:,2]/m.sum(1)
  for k,v in zip('XYZ',z):out[f'a{i}{k}']=abs(v)
  for j,k in [(0,1),(0,2),(1,2)]:
   out[f'p{i}{"XYZ"[j]}{"XYZ"[k]}']=np.angle(z[j]*z[k].conjugate())
 for n in [2048,4096]:
  t=np.fft.rfft(x.reshape(3,-1,n)*np.hanning(n))
  P=np.sum(abs(t)**2,axis=1)
  for j,k in [(0,1),(0,2),(1,2)]:
   coh=abs(np.sum(t[j]*t[k].conj(),axis=0))**2/(P[j]*P[k])
   for i,(l,h) in enumerate(bands[:2]):
    out[f'{"c" if n==2048 else "d"}{i}{"XYZ"[j]}{"XYZ"[k]}']=np.median(coh[l*n//fs:h*n//fs])
 return out
def actual(row):
 from nptdms import TdmsFile
 raw=Path('data/Vibration',row['pass_key'],'Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==row['sha256']
 g=TdmsFile.read(io.BytesIO(raw)).groups()[0]
 x=[]
 for k in 'XYZ':
  c=g[k+'轴振动'];p=(len(c)-N)//2
  assert p>=0 and np.isclose(c.properties['wf_increment'],1/fs)
  x.append(c[p:p+N])
 out=metrics(np.stack(x),row['rpm'])
 for k in 'XYZ':np.testing.assert_allclose(out['a2'+k],row[k+'second'],atol=1e-10)
 return {k:row[k] for k in ['block_id','pass_key','rpm','sha256']}|out
def sim(job):
 rpm,seed,share,mod,Q=job
 rng=np.random.default_rng(133700+seed)
 n=N+fs//2
 spikes=rng.poisson(.08,(4,n))-.08
 x=np.sqrt(share)*spikes[0]+np.sqrt(1-share)*spikes[1:]
 x*=1+mod*np.cos(4*np.pi*rpm/60*np.arange(n)/fs+rng.uniform(0,2*np.pi))
 y=np.stack([lfilter(*iirpeak(hz,Q,fs=fs),v)[-N:] for hz,v in zip([6100,7200,8900],x)])
 return dict(rpm=rpm,seed=seed,share=share,mod=mod,Q=Q)|metrics(y,rpm)
if __name__=='__main__':
 if sys.argv[1]=='real':
  jobs=pd.read_csv(Path(sys.argv[2])/'passes.csv').dropna(subset=['Xsecond']).to_dict('records')
  assert len(jobs)==160
  fun=actual
 else:
  jobs=[(r,s,a,m,q) for r in [60,80] for s in range(12) for a,m in [(0,0),(1,0),(0,.6),(.5,.6),(1,.6)] for q in [8,40]]
  fun=sim
 with Pool(4) as pool:
  rows=list(pool.imap(fun,jobs))
 g=pd.DataFrame(rows);assert not g.isna().any().any()
 g.to_csv(D/(sys.argv[1]+'.csv'),index=False);print(g.shape)
