from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
H,M=map(Path,sys.argv[1:])
g=pd.read_csv(H/'sequence.csv').merge(pd.read_csv(M/'passes.csv')[['pass_key','block_id','wheel','rpm','depth']],on=['pass_key','block_id'],validate='1:1').merge(pd.read_csv(D/'features.csv'),on='pass_key',validate='1:1')
assert len(g)==320 and (g.block_id==g.block).all()
g=g.dropna(subset=['measured_ra_um']).copy()
g['turns']=g['index']*g.rpm
g.to_csv(D/'joined.csv',index=False)
base=['wheel','rpm','depth','index','turns']
ref=base+['xy','zbal','elapsed']
models={'base':base,'reference':ref}
for v in ['center','edge','short']:
 models[v]=ref+[v+'0',v+'1']
for v in ['wheel','rpm','depth']:
 models['drop_'+v]=[c for c in base if c!=v and not (v=='rpm' and c=='turns')]
rows=[]
for scope,w in [('core',g[~g.block.isin([7,8,9])]),('all',g)]:
 for sample,u in [('matched',w.dropna(subset=['edge0'])),('full',w)]:
  for split in ['block','rpm']:
   for fold in u[split].unique():
    tr=u[u[split]!=fold];te=u[u[split]==fold]
    assert set(tr.block).isdisjoint(te.block)
    for name,cols in models.items():
     if sample=='full' and name=='edge':continue
     x=tr[cols];y=tr.measured_ra_um.to_numpy()
     sd=x.std(ddof=0).replace(0,1)
     a=((x-x.mean())/sd).values
     b=((te[cols]-x.mean())/sd).values
     pred=y.mean()+b@np.linalg.solve(a.T@a+np.eye(len(cols)),a.T@(y-y.mean()))
     for k,j,t,v in zip(te.pass_key,te.block,te.measured_ra_um,pred):
      rows.append([scope,sample,split,fold,name,k,j,t,v,abs(v-t)])
o=pd.DataFrame(rows,columns='scope sample split fold model pass_key block truth pred error'.split())
assert np.isfinite(o.pred).all()
o.to_csv(D/'oof.csv',index=False)
k=['scope','sample','split']
b=o.groupby(k+['block','model']).error.mean().unstack()
b.to_csv(D/'errors.csv')
s=b.groupby(level=k).mean()
s.to_csv(D/'scores.csv')
d=(b.groupby(level=k).transform('sum')-b).div(b.groupby(level=k).transform('size')-1,axis=0)
d.to_csv(D/'deletions.csv')
print(s.round(6).to_string())
print((d.center-d.reference).groupby(level=k).agg(['min','max']))
