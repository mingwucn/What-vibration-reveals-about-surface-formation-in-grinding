import numpy as np,pandas as pd,sys,hashlib,io
from pathlib import Path
from multiprocessing import Pool
from nptdms import TdmsFile
fs=51200
N=8*fs
def fold(z,f,rng):
 n=int(len(z)*f/fs)
 if n<1 or not np.isfinite(z).all():return None,np.nan,np.nan
 edges=np.ceil(np.arange(n*32+1)*fs/(32*f)).astype(int)
 a=np.sqrt(np.diff(np.r_[0,np.cumsum(z*z)][edges])/np.diff(edges)).reshape(n,32)
 if n<6:return a,np.nan,np.nan
 def score(b):
  x,y=b[:n//2].mean(0),b[n//2:].mean(0)
  return np.corrcoef(x,y)[0,1]
 s=score(a)
 null=[score(a[np.arange(n)[:,None],(np.arange(32)+rng.integers(32,size=(n,1)))%32]) for _ in range(99)]
 return a,s,np.median(null)
def process(row):
 i,key,w,r=row
 path=Path('data/Vibration')/key/'Test_Data.tdms'
 raw=path.read_bytes()
 t=TdmsFile.read(io.BytesIO(raw))
 out=dict(pass_key=key,sha256=hashlib.sha256(raw).hexdigest())
 win=np.hanning(N)
 for c in t.groups()[0].channels():
  start=(len(c)-N)//2
  x=c[start:start+N]
  assert start>=0 and np.isfinite(x).all() and len(x)==N and np.isclose(c.properties['wf_increment'],1/fs)
  p=c.name
  out[p+'_extrema']=int((x==x.max()).sum()+(x==x.min()).sum())
  power=abs(np.fft.rfft((x-x.mean())*win))**2
  out[p+'_peakHz']=(1+power[1:].argmax())/8
  if '振动' in p:
   out[p+'_rms']=np.sqrt(np.mean(x*x))
   for lo,hi in [(0,8000),(8000,16000),(16000,24000),(24000,25600)]:
    out[p+'_'+str(lo)]=power[max(1,8*lo):8*hi].sum()/power[1:].sum()
  if p.startswith('Z'):z=x
 rng=np.random.default_rng(i)
 maps={}
 for shaft,f in [('wheel',w/(.4*np.pi)),('ring',r/60)]:
  for suffix,k in [('',1),('_detuned',1.05)]:
   a,s,m=fold(z,f*k,rng)
   name=shaft+suffix
   maps[name]=a
   out.update({name+'_n':len(a),name+'_corr':s,name+'_null':m})
 np.savez(A/(key+'.npz'),**maps)
 return out
if __name__=='__main__':
 R,A=map(Path,sys.argv[1:])
 u=np.arange(N)/fs
 for name,z in [('locked',2+np.cos(40*np.pi*u)),('drift',2+np.cos(40*np.pi*u+.1*u*u)),('missing',u*np.nan),('other',2+np.cos(41.46*np.pi*u))]:
  a,s,m=fold(z,20,np.random.default_rng(42))
  print(name,s,m)
  if name=='locked':assert s>.99 and m<.5
  elif name=='missing':assert a is None
  else:assert s<.95
 d=pd.read_csv(R/'coverage.csv')
 with Pool(6) as pool:
  rows=[]
  for x in pool.imap(process,d[['pass_key','wheel','rpm']].itertuples(name=None)):
   rows.append(x)
   if len(rows)%20==0:print(len(rows))
 pd.DataFrame(rows).to_csv(A/'signals.csv',index=False)
