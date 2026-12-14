from pathlib import Path
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D=Path(__file__).parent
x=pd.read_csv(D/'joined.csv')
o=pd.read_csv(D/'oof.csv')
k=['scope','sample','split','fold','model']
assert len(x)==319 and x.pass_key.is_unique
assert not o.duplicated(['scope','sample','split','model','pass_key']).any()
for (scope,sample,split,fold,model),g in o.groupby(k):
 w=x if scope=='all' else x[~x.block.isin([7,8,9])]
 if sample=='matched':w=w.dropna(subset=['edge0'])
 tr=w[w[split]!=fold];te=w[w[split]==fold]
 assert list(te.pass_key)==list(g.pass_key)
 cols=['wheel','rpm','depth','index','turns']
 if model.startswith('drop'):
  cols.remove(model[5:])
  if model=='drop_rpm':cols.remove('turns')
 elif model!='base':
  cols+=['xy','zbal','elapsed']
  if model!='reference':cols+=[model+'0',model+'1']
 v=make_pipeline(StandardScaler(),Ridge(alpha=1,solver='svd')).fit(tr[cols],tr.measured_ra_um).predict(te[cols])
 np.testing.assert_allclose(v,g.pred,atol=1e-10)
print('Independent SVD ridge held predictions passed',len(o))
f=pd.read_csv(D/'refined.csv')
assert f.max_error.max()<.01
assert pd.read_csv(D/'band_blocks.csv').query("window2=='center'")[['XY','XZ','YZ']].max().max()<.95
print('Grid refinement and single-source gate passed')
