import numpy as np,pandas as pd,io,sys,json,hashlib
from pathlib import Path
from nptdms import TdmsFile
from scipy.signal import butter,sosfiltfilt
D=Path(__file__).parent
F=Path(sys.argv[1])
lock=json.loads((F.parents[1]/'runs.lock.json').read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(F/'manifest.json')==lock['runs'][F.name]
for k in ['cohort.csv','candidates.csv','band.npy']:
 assert sha(F/k)==json.loads((F/'manifest.json').read_text())['files'][k]
g=pd.read_csv(F/'cohort.csv')
r=g[g.pass_key=='3-01'].iloc[0]
assert r.rpm==60
raw=Path('data/Vibration/3-01/Test_Data.tdms')
assert sha(raw)==r.sha256
t=TdmsFile.read(raw).groups()[0]
sos=butter(6,[5000,10000],fs=51200,btype='bandpass',output='sos')
maps=[];controls=[]
rng=np.random.default_rng(42)
for axis in 'XYZ':
 c=t[axis+'轴振动']
 assert np.isclose(c.properties['wf_increment'],1/51200)
 p=(len(c)-409600)//2
 x=sosfiltfilt(sos,c[p:p+409600])
 if axis=='Z':np.testing.assert_allclose(np.sqrt((x.reshape(800,512)**2).mean(1)),np.load(F/'band.npy')[r.name])
 def fold(f):
  edges=np.ceil(np.arange(257)*1600/f).astype(int)
  return np.sqrt(np.diff(np.r_[0,np.cumsum(x*x)][edges])/np.diff(edges)).reshape(8,32)
 def score(a):return np.corrcoef(a[:4].mean(0),a[4:].mean(0))[0,1]
 a=fold(1)
 null=[score(np.stack([np.roll(row,rng.integers(32)) for row in a])) for _ in range(99)]
 maps.append(a)
 controls.append([axis,score(a),np.median(null),score(fold(1.05))])
 print(axis,controls[-1])
np.save(D/'xyz.npy',maps)
pd.DataFrame(controls,columns=['axis','nominal','shift_median','detuned']).to_csv(D/'controls.csv',index=False)
b=g.groupby('block_id')[['wheel','rpm','depth','measured_ra_um']].median()
b.to_csv(D/'blocks.csv')
print(b)
for scope,u in [('full',b),('omit789',b.drop([7,8,9]))]:
 print(scope,u.groupby('rpm').measured_ra_um.median())
 for k in ['wheel','rpm','depth']:
  rho=lambda a:a[k].corr(a.measured_ra_um,method='spearman')
  q=[rho(u.drop(i)) for i in u.index]
  print(k,rho(u),min(q),max(q))
