from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
g=pd.read_csv(D/'passes.csv').merge(pd.read_csv(D/'directions.csv'),on=['pass_key','block_id'],validate='1:1').dropna(subset=['measured_ra_um'])
out=[]
for scope,u in [('core',g[~g.block_id.isin([7,8,9])]),('full',g)]:
 y=u.measured_ra_um.values
 for test in ['block_id','rpm']:
  for k in sorted(u[test].unique()):
   tr=(u[test]!=k).values
   for name,c in [('settings',[]),('common',['common']),('xy',['xy']),('zbal',['zbal']),('balance',['xy','zbal']),('all',['xy','zbal','common'])]:
    X=u[['wheel','rpm','depth']+c].values
    X=(X-X[tr].mean(0))/X[tr].std(0)
    for alpha in [.1,1,10]:
     pred=y[tr].mean()+X[~tr]@np.linalg.solve(X[tr].T@X[tr]+alpha*np.eye(X.shape[1]),X[tr].T@(y[tr]-y[tr].mean()))
     for b,key,v,p in zip(u.block_id[~tr],u.pass_key[~tr],y[~tr],pred):
      out.append([scope,test,k,name,alpha,b,key,v,p,abs(p-v)])
r=pd.DataFrame(out,columns='scope test held model alpha block pass_key observed prediction error'.split())
r.to_csv(D/'challenge.csv',index=False)
e=r.groupby(['scope','test','alpha','block','model']).error.mean().unstack()
e.to_csv(D/'challenge_blocks.csv')
m=e.groupby(level=[0,1,2]).mean()
m.to_csv(D/'challenge_summary.csv')
print(m.to_string())
print('wins', (e.balance<e.settings).groupby(level=[0,1,2]).sum())
s=pd.read_csv(D/'direction_oof.csv')
np.testing.assert_allclose(s[s.model=='balance'].sort_values(['scope','pass_key']).prediction,r[(r.model=='balance')&(r.test=='block_id')&(r.alpha==1)].sort_values(['scope','pass_key']).prediction)
