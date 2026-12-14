from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
read=lambda s:pd.read_csv(D/(s+'.csv'))
q=read('state_errors')
s=q.groupby(['scope','test','duration']).mean().drop(columns='block').reset_index()
s.to_csv(D/'state_summary.csv',index=False)
p=read('micro')
p=p[(p.n==2000)&(p.seconds==10)&(p.density==2)&(p.forcing=='mixed')&~p.block.isin([7,8,9])]
p.groupby(['position','boundary']).ra_um.mean().unstack().to_csv(D/'profile_summary.csv')
r=read('state_oof')
assert not r.duplicated(['scope','test','duration','model','key']).any()
for (scope,test,d,m,held),t in r.groupby(['scope','test','duration','model','held']):
 assert np.isfinite(t.predicted).all()
 assert t.gain.nunique()==1
 if test=='block':assert (t.block==held).all()
a=read('inputs')
for scope in ['core','full']:
 b=a if scope=='full' else a[~a.block_id.isin([7,8,9])]
 for test in ['block','rpm']:
  u=r[(r.scope==scope)&(r.test==test)&(r.duration==10)&(r.model=='ring')]
  assert sorted(u.key)==sorted(b[b['index']>5].pass_key)
  vals=b.merge(u[['key','predicted','held','parameter']],left_on='pass_key',right_on='key')
  for held,t in vals.groupby('held'):
   assert (t['block_id' if test=='block' else 'rpm']==held).all()
   x=b.copy()
   x['amplitude']=np.exp(-x['index']*x.rpm/(6*t.parameter.iloc[0]))
   cols=['amplitude','measured_ra_um']
   base=x[(x['index']<=5)&x.measured_ra_um.notna()].groupby('block_id')[cols].mean()
   x=x[x['index']>5].copy()
   x[cols]-=base.loc[x.block_id].values
   tr=x['block_id' if test=='block' else 'rpm']!=held
   beta=max(0,np.linalg.lstsq(x.loc[tr,['amplitude']],x.measured_ra_um[tr],rcond=None)[0][0])
   np.testing.assert_allclose(x.amplitude[~tr].values*beta,t.predicted,rtol=0,atol=1e-12)
print('Independent replay passed for selected ring relaxation on both cohorts and splits')
