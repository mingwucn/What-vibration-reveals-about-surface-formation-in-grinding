import numpy as np,pandas as pd,sys,hashlib,io,json
from pathlib import Path
from nptdms import TdmsFile
from scipy.signal import butter,sosfiltfilt
from multiprocessing import Pool
D,A=map(Path,sys.argv[1:])
def sha(b):return hashlib.sha256(b).hexdigest()
for line in (A/('P2_'+A.name)/'SHA256SUMS').read_text().splitlines():
 h,f=line.split()
 if f in ['inputs.csv','signals.csv','sources.csv','receipt.json','folds.py']:
  assert sha((A/('P2_'+A.name)/f).read_bytes())==h
  if f in ('inputs.csv','signals.csv'):assert sha((A/f).read_bytes())==h
for r in pd.read_csv(A/('P2_'+A.name)/'sources.csv').itertuples():
 assert sha((Path('Manuscript_P1')/r.path).read_bytes())==r.observed_sha256
d=pd.read_csv(A/'inputs.csv').iloc[:,:6]
d=d.merge(pd.read_csv(A/'signals.csv')[['pass_key','sha256']],validate='1:1')
assert len(d)==319 and d.sha256.is_unique and d.block_id.nunique()==16
fs=51200
sos=butter(8,9500,fs=fs,output='sos')
def bands(x):
 p=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x))))**2
 return np.sqrt(np.add.reduceat(p,np.array([0,2000,5000,10000,16000,24000])*8)/(len(x)**2*.1875))
u=np.arange(fs*8)/fs
assert bands(np.sin(2*np.pi*3100*u)).argmax()==1 and not bands(0*u).any()
def one(key):
 row=d[d.pass_key==key].iloc[0].to_dict()
 b=Path(f'data/intermediate/{key}-0_features.npz').read_bytes()
 row['cache']=sha(b)
 with np.load(io.BytesIO(b)) as z:
  for k in z.files:
   if k.startswith('ae_'):row[k]=float(z[k].item())
 raw=Path(f'data/Vibration/{key}/Test_Data.tdms').read_bytes()
 assert sha(raw)==row['sha256']
 t=TdmsFile.read(io.BytesIO(raw))
 for c in t.groups()[0].channels():
  if '振动' not in c.name:continue
  start=(len(c)-len(u))//2
  x=c[start:start+len(u)]
  assert np.isclose(c.properties['wf_increment'],1/fs) and start>=0
  for lo,val in zip([0,2000,5000,10000,16000,24000],bands(x)):
   row['v'+c.name[0]+'_'+str(lo)]=val
  if c.name.startswith('Z'):
   env=np.sqrt((sosfiltfilt(sos,x)**2).reshape(800,512).mean(1))
 return row,env
with Pool(6) as pool:
 rows,env=zip(*pool.map(one,d.pass_key))
g=pd.DataFrame(rows)
assert g.cache.is_unique and g.shape==(319,34) and np.isfinite(g.select_dtypes('number')).all().all()
g['confidence']=np.where(g.block_id.isin([7,8,9]),'disputed','nominal')
g['speed']=np.pi*.214*g.rpm/60
g['ratio']=g.speed/g.wheel
g['thickness']=g.ratio*g.depth
assert np.isclose(np.pi*.214*60/60,.6723008279)
g.to_csv(D/'cohort.csv',index=False)
np.save(D/'envelopes.npy',env)
print(g.shape,g.confidence.value_counts(),g.columns)
