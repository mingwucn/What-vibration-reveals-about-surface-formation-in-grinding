from pathlib import Path
import pandas as pd,numpy as np
D=Path(__file__).parent
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
def compare(l,r):
 l=l.sort_index();r=r.sort_index()
 assert l.index.equals(r.index)
 np.testing.assert_allclose(l,r,rtol=1e-10,atol=1e-9)
 print(len(l),'rows verified. max absolute difference',np.abs(l.values-r.values).max())
def stats(g,r,k):
 v=g.to_numpy()
 loo=(np.ones((len(v),len(v)))-np.eye(len(v)))@v/(len(v)-1)
 suffix=['gain','min_delete','max_delete'] if k!=2 else ['gain_db','omit_min_db','omit_max_db']
 np.testing.assert_allclose([r[x] for x in suffix],[v.mean(),loo.min(),loo.max()],rtol=1e-10,atol=1e-9)
 assert r.wins==(v>0).sum()
 for col,ext in zip(['min_omit_ids','max_omit_ids'] if k!=2 else ['omit_min_ids','omit_max_ids'],[loo.min(),loo.max()]):
  for i in str(r[col]).split():assert abs(loo[list(g.index).index(int(i))]-ext)<1e-8
i=['scope','split','block','model','outcome']
t=read('h3/joint_components').set_index(i)
b=read('check3').rename(columns={'b':'block','mean2':'mean_sq','within':'centred_mse'}).set_index(i)
compare(t[b.columns],b)
w=read('h3/joint_wins')
for _,r in read('h3/h3_scores').iterrows():
 v=t.loc[(r.scope,r.split)].reset_index().pivot(index='block',columns=['model','outcome'],values=r.metric)
 gain=v[r.reference]-v.joint
 stats(gain[r.outcome],r,3)
 z=w[(w.scope==r.scope)&(w.split==r.split)&(w.metric==r.metric)&(w.reference==r.reference)].set_index('block')
 assert r.both_wins==(gain>0).all(axis=1).sum() and (z.both_win.sort_index()==(gain>0).all(axis=1)).all()
i=['scope','split','fold','block']
t=read('h1/h1_blocks').pivot(index=i,columns='method',values='centred_mse_nm2')
b=read('check1').set_index(i)
compare(t[b.columns],b)
for _,r in read('h1/h1_scores').iterrows():
 v=t.loc[(r.scope,r.split)].reset_index().set_index('block')
 stats(v[r.reference]-v[r.method],r,1)
i=['scenario','scope','split','block']
t=read('h2/h2_scores').rename(columns={'cohort':'scope','zero_db':'zero','flat_db':'flat','structural_db':'structural'}).set_index(i)
b=read('check2').set_index(i)
compare(t[b.columns],b)
for _,r in read('h2/summary').iterrows():
 v=t.sort_index().loc[(r.scenario,r.cohort,r.split)]
 stats(v[r.control]-v[r.candidate],r,2)
print('Independent blockwise checks, paired gains, wins, omission endpoints and IDs passed')
