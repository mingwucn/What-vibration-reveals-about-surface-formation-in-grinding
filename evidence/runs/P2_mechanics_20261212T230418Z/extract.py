from pathlib import Path
import numpy as np,pandas as pd,sys,io,hashlib,time,resource
from nptdms import TdmsFile
from scipy.signal import butter,sosfiltfilt
from multiprocessing import Pool
D=Path(__file__).parent
E=Path(sys.argv[1])/'evidence/runs'
R=E/'P2_20261212T222439Z-68e1a25'
F=E/'P2_full_20261212T223803Z_r2'
g=pd.read_csv(R/'coverage.csv')[['pass_key','block_id','wheel','rpm','depth']].merge(pd.read_csv(R/'signals.csv')[['pass_key','sha256']],validate='1:1')
g=g.merge(pd.read_csv(F/'cohort.csv')[['pass_key','measured_ra_um']],how='left',validate='1:1')
assert len(g)==320 and list(g[g.measured_ra_um.isna()].pass_key)==['1-01']
assert g.pass_key.tolist()[1:]==pd.read_csv(F/'cohort.csv').pass_key.tolist()
sos=butter(6,[5000,10000],fs=51200,btype='bandpass',output='sos')
def corr(a):
 x=a[...,:a.shape[-2]//2,:].mean(-2)
 y=a[...,a.shape[-2]//2:,:].mean(-2)
 x=x-x.mean(-1,keepdims=True);y=y-y.mean(-1,keepdims=True)
 return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
def task(i):
 r=g.iloc[i]
 raw=Path('data/Vibration',r.pass_key,'Test_Data.tdms').read_bytes()
 assert hashlib.sha256(raw).hexdigest()==r.sha256
 t=TdmsFile.read(io.BytesIO(raw)).groups()[0]
 cs=[t[k+'轴振动'] for k in 'XYZ']
 assert len({(len(c),c.properties['wf_start_time'],c.properties['wf_start_offset'],c.properties['wf_increment']) for c in cs})==1
 assert np.isclose(cs[0].properties['wf_increment'],1/51200)
 p=(len(cs[0])-409600)//2
 assert p>=0
 x=sosfiltfilt(sos,np.stack([c[p:p+409600] for c in cs]))
 assert np.isfinite(x).all()
 env=np.sqrt((x.reshape(3,800,512)**2).mean(-1))
 csum=np.column_stack([np.zeros(3),np.cumsum(x*x,axis=1)])
 f=r.rpm/60
 n=int(8*f)
 def fold(h):
  edges=np.ceil(np.arange(n*32+1)*1600/h).astype(int)
  return np.sqrt(np.diff(csum[:,edges])/np.diff(edges)).reshape(3,n,32)
 a=fold(f)
 rng=np.random.default_rng(20261213+i)
 shifts=rng.integers(32,size=(99,1,n,1))
 null=np.take_along_axis(a[None],(np.arange(32)-shifts)%32,axis=-1)
 def orders(b):
  m=b.mean(-2)
  return (2*abs(np.fft.rfft(m))/m.sum(-1,keepdims=True))[...,1:3]
 amp=orders(a);scr=orders(null)
 spec=abs(np.fft.rfft((env-env.mean(1,keepdims=True))*np.hanning(800)))[:,2:41]**2
 result={}
 for k,b in [('rms',np.sqrt((x*x).mean(1))),('cv',env.std(1)/env.mean(1)),('peak',(2+spec.argmax(1))/8),('first',amp[:,0]),('second',amp[:,1]),('scr1',scr[0,:,0]),('scr2',scr[0,:,1]),('corr',corr(a)),('shift',np.median(corr(null),axis=0)),('detune',corr(fold(f*1.05)))]:
  for axis,v in zip('XYZ',b):result[axis+k]=v if n>=6 or k in ['rms','cv','peak'] else np.nan
 for j,k in [(0,1),(0,2),(1,2)]:
  result['XYZ'[j]+'XYZ'[k]]=np.corrcoef(a[j].mean(0),a[k].mean(0))[0,1]
 return a,env,dict(result,turns=n),scr
if __name__=='__main__':
 start=time.time()
 one=task(0)
 print('first seconds and KiB',time.time()-start,resource.getrusage(0).ru_maxrss)
 with Pool(6) as pool:
  rows=[one]
  for i,r in enumerate(pool.imap(task,range(1,320)),2):
   rows.append(r)
   if i%40==0:print(i)
 a,y,b,s=zip(*rows)
 np.testing.assert_allclose(a[40],np.load(E/'P2_axes_20261212T225832Z/xyz.npy'))
 np.testing.assert_allclose(np.array(y)[1:,2],np.load(F/'band.npy'))
 np.savez_compressed(D/'turns.npz',**dict(zip(g.pass_key,a)))
 np.save(D/'envelopes.npy',y)
 np.save(D/'scrambled.npy',s)
 pd.concat([g,pd.DataFrame(b)],axis=1).to_csv(D/'passes.csv',index=False)
 print('pilot and 319 Z traces matched')
