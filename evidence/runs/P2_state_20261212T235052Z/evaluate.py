from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
W=Path(sys.argv[1])
M=W/'evidence/runs/P2_mechanics_20261212T230418Z'
H=W/'evidence/runs/P2_history_20261212T233438Z'
read=lambda k:pd.read_csv(D/(k+'.csv'))
q=read('inputs').rename(columns={'block_id':'block','index':'position'})
e=read('state_errors')
prev=pd.read_csv(H/'dose_blocks.csv').rename(columns={'turns10':'previous_turns'})
prev["test"]=prev.test.replace({"block_id":"block"})
t=e.merge(prev[['scope','test','block','previous_turns']],validate='m:1')
assert len(t)==len(e)
np.testing.assert_allclose(t.turns,t.previous_turns,atol=1e-12,rtol=0)
print('previous linear turns baseline reproduced')
print(e.groupby(['scope','test','duration']).mean().drop(columns='block').to_string())
rows=[]
for keys,v in e.groupby(['scope','test','duration']):
 for m in ['ring','wheel','heat','heat_load','pass']:
  z=v.turns-v[m];cut=(z.sum()-z)/(len(z)-1)
  rows.append([*keys,m,z.mean(),cut.min(),cut.max(),(z>0).sum()])
pd.DataFrame(rows,columns='scope test duration model gain min_deleted max_deleted wins'.split()).to_csv(D/'deletions.csv',index=False)
a=read('micro').query('n==2000').copy()
a['fraction']=1.
a=pd.concat([a,read('partial')],ignore_index=True)
keys=['fraction','seconds','density','forcing','boundary']
g=a.groupby(keys+['block','position']).ra_um.mean().reset_index().merge(q,on=['block','position'],validate='m:1')
out=[]
for ids,t in g.groupby(keys):
 early=t[(t.position<=5)&t.measured_ra_um.notna()].groupby('block')[['ra_um','measured_ra_um']].mean()
 v=t[t.position>5].copy()
 for k in ['ra_um','measured_ra_um']:v[k]-=v.block.map(early[k])
 for scope,u in [('core',v[~v.block.isin([7,8,9])]),('full',v)]:
  for test in ['block','rpm']:
   for j in u[test].unique():
    tr=u[u[test]!=j];te=u[u[test]==j]
    b=max(0,(tr.ra_um@tr.measured_ra_um)/max(tr.ra_um@tr.ra_um,1e-18))
    for r in te.itertuples():out.append([*ids,scope,test,r.block,r.pass_key,r.measured_ra_um,r.ra_um,b,r.ra_um*b,abs(r.ra_um*b-r.measured_ra_um)])
o=pd.DataFrame(out,columns=keys+'scope test block key observed simulated gain prediction error'.split())
o.to_csv(D/'micro_oof.csv',index=False)
m=o.groupby(keys+['scope','test','block']).error.mean().groupby(level=list(range(7))).mean().rename('mae').reset_index()
m.to_csv(D/'micro_scores.csv',index=False)
print(m.query("seconds==10 and density==2 and scope=='core'").pivot(index=['fraction','forcing','boundary'],columns='test',values='mae'))
p=read('forces')
assert p.residual.max()<1e-6
print('max residual',p.residual.max())
print('mixed a2',p.query("shape=='mixed' and n==64").a2.describe())
v=pd.read_csv(M/'block_medians.csv')
w=v[(v.turns>=6)&~v.block_id.isin([7,8,9])].copy()
p=p.query("mesh=='w6h1' and n==64 and stiffness==10000 and preload==1 and shape=='mixed'")
w=w.merge(p[['depth','a1','a2','mean']],on='depth')
w[['block_id','depth','rpm','mean','a1','a2','Xsecond','Ysecond','Zsecond']].to_csv(D/'orders.csv',index=False)
print(w[['a1','a2','Xsecond','Ysecond','Zsecond']].median())
print('untouched max',a.groupby(['fraction','density']).untouched.mean())
