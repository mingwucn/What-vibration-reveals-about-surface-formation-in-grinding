from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib
R,A=map(Path,sys.argv[1:])
for x in pd.read_csv(R/'sources.csv').itertuples():
 assert hashlib.sha256((Path('Manuscript_P1')/x.path).read_bytes()).hexdigest()==x.observed_sha256
b=pd.read_csv(A/'blocks.csv',index_col=0)
for g in [b,b.drop([7,8,9])]:
 print(g.filter(regex='delta|^(wheel|ring)_corr').median())
d=pd.read_csv(A/'inputs.csv').set_index('pass_key')
s=pd.read_csv(A/'signals.csv')
assert s.sha256.nunique()==320
for row in s.itertuples():
 with np.load(A/(row.pass_key+'.npz')) as z:
  for k,a in z.items():
   assert a.shape==(getattr(row,k+'_n'),32) and np.isfinite(a).all()
out=[]
for scope,o in pd.read_csv(A/'predictions.csv').groupby('scope'):
 g=d if scope=='full' else d[~d.block_id.isin([7,8,9])]
 o=o.set_index('pass_key').sort_index()
 assert o.index.is_unique and o.index.equals(g.sort_index().index)
 assert np.allclose(o.measured_ra_um,g.loc[o.index].measured_ra_um)
 assert o.block_id.equals(g.loc[o.index].block_id)
 e=pd.read_csv(A/'mae.csv',index_col=[0,1]).loc[scope]
 for i,t in o.groupby('block_id'):
  tr=g[g.block_id!=i]
  y=t.measured_ra_um
  assert np.allclose(t['median'],tr.measured_ra_um.median())
  for m in ['median','settings','signals','both','augmented']:
   r=t[m]-y
   assert np.isclose(r.abs().mean(),e.loc[i,m])
   out.append([scope,i,m,r.mean(),((y<tr.measured_ra_um.min())|(y>tr.measured_ra_um.max())).sum(),t[m].corr(y) if t[m].std()>1e-12 else np.nan,*[(e[m]-e[k]).drop(i).mean() for k in ['median','settings','both']]])
 print(scope,e.max(),e.idxmax())
q=pd.DataFrame(out,columns='scope block model bias outside_train within_r omit_minus_median omit_minus_settings omit_minus_both'.split())
print(q.groupby(['scope','model']).agg({'omit_minus_median':['min','max'],'within_r':'median'}))
q.to_csv(A/'checks.csv',index=False)
