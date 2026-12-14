from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
q=pd.read_csv(D/'challenge.csv')
rng=np.random.default_rng(42)
rows=[]
for keys,g in q[(q.model=='balance')&(q.alpha==1)].groupby(['scope','test','block']):
 p=g.prediction.values;y=g.observed.values
 null=np.mean(abs(np.array([rng.permutation(p) for _ in range(999)])-y),axis=1)
 x=np.column_stack([np.ones(len(g)),np.arange(len(g))])
 z=g[['prediction','observed']].rank().values
 r=z-x@np.linalg.lstsq(x,z,rcond=None)[0]
 rows.append([*keys,g.error.mean(),null.mean(),np.quantile(null,.025),np.quantile(null,.975),abs(y-p.mean()).mean(),np.corrcoef(z.T)[0,1],np.corrcoef(r.T)[0,1]])
t=pd.DataFrame(rows,columns='scope test block actual shuffled p025 p975 constant rho adjusted'.split())
t.to_csv(D/'pairing.csv',index=False)
print(t.groupby(['scope','test'])[['actual','shuffled','constant']].mean())
print(t.groupby(['scope','test'])[['rho','adjusted']].median())
d=pd.read_csv(D/'challenge_blocks.csv')
for k,g in d[d.alpha==1].groupby(['scope','test']):
 v=g.settings-g.balance
 print(k,'min deletion gain',((v.sum()-v)/(len(g)-1)).min())
