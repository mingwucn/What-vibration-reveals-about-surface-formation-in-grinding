from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
M=Path(sys.argv[1])/'evidence/runs/P2_mechanics_20261212T230418Z'
g=pd.read_csv(D/'sequence.csv').merge(pd.read_csv(M/'passes.csv')[['pass_key','rpm','wheel','depth']],validate='1:1').dropna(subset=['measured_ra_um'])
g['sqrt_turn']=np.sqrt(g.turns10)
g['logpass']=np.log(g['index'])
g['wheel_pass']=g.wheel*g['index']
g['depth_pass']=g.depth*g['index']
g['rpm_minutes']=g.rpm*g.elapsed
axes=['index','elapsed','turns10','wheel_pass','depth_pass','sqrt_turn','logpass','rpm_minutes']
delta=axes+['measured_ra_um']
t=g[g['index']>5].copy()
t[delta]=t[delta]-g[g['index']<=5].groupby('block_id')[delta].mean().loc[t.block_id].values
t['position']=g.loc[t.index,'index']
out=[]
for scope,u in [('core',t[~t.block_id.isin([7,8,9])]),('full',t)]:
 for test in ['block_id','rpm']:
  y=u.measured_ra_um.values
  for k in u[test].unique():
   tr=(u[test]!=k).values
   for a in axes+['interaction','zero']:
    x=u[['index','turns10'] if a=='interaction' else [a if a!='zero' else 'index']].values
    beta=np.linalg.lstsq(x[tr],y[tr],rcond=None)[0] if a!='zero' else np.zeros(1)
    pred=x[~tr]@beta
    for i,key,z,p in zip(u.block_id[~tr],u.pass_key[~tr],y[~tr],pred):
     out.append([scope,test,i,key,a,z,p,abs(p-z),beta[0],beta[-1] if a=='interaction' else np.nan])
o=pd.DataFrame(out,columns='scope test block key model actual prediction error slope interaction'.split())
o.to_csv(D/'dose_oof.csv',index=False)
e=o.groupby(['scope','test','block','model']).error.mean().unstack()
e.to_csv(D/'dose_blocks.csv')
print(e.groupby(level=[0,1]).mean().T.round(6).to_string())
for k,v in e.groupby(level=[0,1]):
 a=v['index']-v.turns10
 print(k,'count minus turns',a.mean(),(a>0).sum(),((a.sum()-a)/(len(a)-1)).min())
r=pd.read_csv(D/'trends.csv').merge(g[['block_id','rpm']].drop_duplicates(),left_on='block',right_on='block_id')
r=r[~r.block.isin([7,8,9])]
print(r.groupby('rpm').change.agg(['mean','median','min','max']))
print('rho',r.rpm.corr(r.change,method='spearman'))
