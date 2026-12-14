from pathlib import Path
import numpy as np,pandas as pd,pymupdf
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
D=Path(__file__).parent
read=lambda k:pd.read_csv(D/(k+'.csv'))
d=read('passes')
assert len(d)==320 and d.sha256.nunique()==320 and d.pass_key.is_unique
assert (d.turns>=6).sum()==160 and d.measured_ra_um.count()==319
with np.load(D/'turns.npz') as z:
 for k,r in d.iterrows():
  a=z[r.pass_key]
  assert a.shape==(3,r.turns,32) and np.isfinite(a).all() and (a>0).all()
  if r.turns>=6:
   for j,axis in enumerate('XYZ'):
    u,v=np.split(a[j],2)
    assert np.isclose(np.corrcoef(u.mean(0),v.mean(0))[0,1],r[axis+'corr'])
g=d.merge(read('directions'),on=['pass_key','block_id']).dropna(subset=['measured_ra_um'])
q=read('challenge').query("model=='balance' and alpha==1")
for (scope,test,i),t in q.groupby(['scope','test','held']):
 h=g if scope=='full' else g[~g.block_id.isin([7,8,9])]
 te=h[test]==i
 assert h.pass_key[te].tolist()==t.pass_key.tolist()
 x=h[['wheel','rpm','depth','xy','zbal']]
 model=make_pipeline(StandardScaler(),Ridge(alpha=1))
 p=model.fit(x[~te],h.measured_ra_um[~te]).predict(x[te])
 np.testing.assert_allclose(p,t.prediction,rtol=0,atol=1e-12)
print('320 arrays, all split correlations and independent ridge replay passed')
for k,n in [('atlas',16),('mechanics',2)]:
 with pymupdf.open(D/(k+'.pdf')) as f:
  assert len(f)==n
  for i,page in enumerate(f):
   if k=='atlas':
    assert all(f'{i+1}-{j:02}' in page.get_text() for j in range(1,21))
   if k!='atlas' or i==2:page.get_pixmap(matrix=pymupdf.Matrix(.86,.86)).save(D/f'{k}{i}.png')
 print(k,n)
