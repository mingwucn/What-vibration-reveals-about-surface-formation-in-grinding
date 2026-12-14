from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
a=pd.read_csv(D/'spectra.csv')
s=pd.read_csv(D/'scores.csv')
assert len(a)==7*16*2001 and len(s)==7*29*2*3
for key,g in a.groupby(['scenario','block']):
 assert np.array_equal(g.hz,np.arange(1000,3001))
 for name in ['measured','structural','flat']:
  np.testing.assert_allclose(g[name].mean(),1,atol=1e-9)
  np.testing.assert_allclose(10*np.log10(g[name]),g[name+'_db'],atol=1e-8)
x=a.set_index(['scenario','block','hz']).sort_index()
emp=np.load(D/'empirical_db.npz')
y=np.load(D/'measured.npz')['axis_power'].sum(axis=1)
y=10*np.log10(y/y.mean(axis=1)[:,None])
for r in s.itertuples():
 g=x.loc[r.scenario,r.block]
 np.testing.assert_allclose(y[r.block-1],g.measured_db,atol=1e-8)
 if r.model=='empirical':
  ids=np.array(list(map(int,r.empirical_training_blocks.split())))
  assert r.block not in ids
  if r.split=='rpm':assert not set(s.loc[s.rpm==r.rpm,'block'])&set(ids)
  v=y[ids-1].mean(axis=0)
  np.testing.assert_allclose(v,emp[f'{r.cohort}_{r.split}_{r.fold}'],atol=1e-8)
 else:v=g[r.model+'_db']
 assert abs(abs(v-g.measured_db).mean()-r.mae_db)<1e-9
print('All 1218 held comparisons, empirical exclusions and 224112 spectral rows verified')
