from pathlib import Path
import numpy as np,pandas as pd,sys
from sklearn.ensemble import RandomForestRegressor
from multiprocessing import Pool
R,A=map(Path,sys.argv[1:])
d=pd.read_csv(R/'coverage.csv').merge(pd.read_csv(A/'signals.csv'),validate='1:1',on='pass_key')
assert len(d)==320
for shaft in ['wheel','ring']:
 d[shaft+'_shift_delta']=d[shaft+'_corr']-d[shaft+'_null']
 d[shaft+'_speed_delta']=d[shaft+'_corr']-d[shaft+'_detuned_corr']
b=d.groupby('block_id').median(numeric_only=True)
b.to_csv(A/'blocks.csv')
print(b.filter(regex='(_n|_corr|delta)$').round(3).to_string())
print(b.filter(regex='peakHz').median())
s=['wheel','rpm','depth']
v=[c for c in d if '振动_' in c and c.split('_')[1] not in ('extrema','peakHz')]
assert len(v)==15
d['ratio']=np.pi*.214*d.rpm/60/d.wheel
d['product']=d.depth*d.ratio
d=d.merge(pd.read_csv('Manuscript_P1/evidence/source/final_evaluation_targets.csv'),on='source_index',validate='1:1')
assert len(d)==319 and d.block_id.equals(d.condition_id)
d[['pass_key','block_id','measured_ra_um']+s+v+['ratio','product']].to_csv(A/'inputs.csv',index=False)
def fit(pair):
 scope,i=pair
 g=d if scope=='full' else d[~d.block_id.isin([7,8,9])]
 tr=g[g.block_id!=i];te=g[g.block_id==i]
 y=tr.measured_ra_um
 out=te[['pass_key','block_id','measured_ra_um']].copy()
 out['scope']=scope
 out['median']=y.median()
 for name,x in [('settings',s),('signals',v),('both',s+v),('augmented',s+v+['ratio','product'])]:
  out[name]=RandomForestRegressor(n_estimators=200,min_samples_leaf=5,random_state=42).fit(tr[x],y).predict(te[x])
 return out
if __name__=='__main__':
 with Pool(5) as pool:
  o=pd.concat(pool.map(fit,[(scope,i) for scope in ['full','omit789'] for i in b.index if scope=='full' or i not in (7,8,9)]))
 o.to_csv(A/'predictions.csv',index=False)
 err=o.iloc[:,4:].sub(o.measured_ra_um,axis=0).abs().groupby([o.scope,o.block_id]).mean()
 err['gain']=err.settings-err.both
 err.to_csv(A/'mae.csv')
 print(err.to_string(),err.groupby(level=0).mean().to_string())
 for scope,q in err.groupby(level=0):
  a=(q.gain.sum()-q.gain)/(len(q)-1)
  print(scope,(q.gain>0).sum(),a.min(),a.max())
