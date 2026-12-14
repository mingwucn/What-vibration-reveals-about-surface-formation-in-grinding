from observe import peak
import numpy as np,pandas as pd,sys,json
from pathlib import Path
D=Path(sys.argv[1])
meta=json.loads((D/'mechanism_spec.json').read_text())
d=pd.read_csv(D/'cohort.csv')[['pass_key','block_id','rpm']]
env=np.load(D/'envelopes.npy')
assert env.shape==(319,800) and np.isfinite(env).all()
s=pd.read_csv(D/'simulation.csv').query('refinement==4')
rng=np.random.default_rng(42)
rows=[]
for col,upper in [('peak',2),('wide',5)]:
 d[col]=peak(env,upper)
 for b,t in d.groupby('block_id'):
  if b in meta['excluded']:continue
  kind='primary' if b in meta['primary_comparison_blocks'] else 'reference' if b in meta['reference_blocks'] else 'secondary'
  med=t[col].median()
  lo,hi=np.percentile(np.median(rng.choice(t[col],(2000,len(t))),axis=1),[2.5,97.5])
  for model,f in [('ring',t.rpm.iloc[0]/60),('fixed',1)]:
   p=s[np.isclose(s.drive,f)]
   assert len(p)==24
   a,z=p[col].min(),p[col].max()
   status='inside' if lo>=z-.125 and hi<=a+.125 else 'outside' if hi<a-.125 or lo>z+.125 else 'ambiguous'
   rows.append([b,kind,col,model,len(t),med,lo,hi,a,z,med-p.loc[p.factor==1,col].median(),lo-z,hi-a,status])
d.to_csv(D/'measured.csv',index=False)
q=pd.DataFrame(rows,columns='block role search rival n observed low high sim_low sim_high delta lower upper status'.split())
q.to_csv(D/'validation.csv',index=False)
print(q[q.role!='secondary'].to_string(index=False))
