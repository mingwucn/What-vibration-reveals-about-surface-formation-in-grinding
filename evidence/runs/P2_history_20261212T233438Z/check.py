from pathlib import Path
import numpy as np,pandas as pd,sys
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
D=Path(__file__).parent
M=Path(sys.argv[1])/'evidence/runs/P2_mechanics_20261212T230418Z'
def read(k):return pd.read_csv(D/(k+'.csv'))
def core(t):return t[~t.block.isin([7,8,9])]
p=read('partial').query("scope=='core' and test=='block_id'")
g=read('sequence').merge(pd.read_csv(M/'passes.csv')[['pass_key','rpm','wheel','depth']],validate='1:1')
t=core(read('trends')).merge(g.groupby('block_id').rpm.first(),left_on='block',right_index=True).merge(p,on='block')
t.to_csv(D/'plot_blocks.csv',index=False)
print('early and late rpm correlations',t.rpm.corr(t.early,method='spearman'),t.rpm.corr(t.late,method='spearman'))
q=read('dose_blocks').query("scope=='core'")
labels={'index':'Pass','elapsed':'Minutes','wheel_pass':'Pass × wheel','depth_pass':'Pass × depth','rpm_minutes':'Minutes × rpm','turns10':'Pass × rpm'}
rows=[]
for test,y in q.groupby('test'):
 for k,label in labels.items():rows.append([test,label,y[k].mean()])
pd.DataFrame(rows,columns=['test','label','mae']).to_csv(D/'plot_errors.csv',index=False)
a=core(read('opposition')).groupby('block')[['even','full']].mean()
b=core(read('rivals')).query('resolution != 32').groupby(['block','model']).error.mean().unstack()
a.join(b).to_csv(D/'shape_scores.csv')
print('mean shape scores',a.mean())
out=[]
with np.load(M/'turns.npz') as z:
 for k in [3,10]:
  u,v=np.split(z[f'{k}-01'][1],2)
  x=u.mean(0)/u.mean()
  out.extend(zip([k]*32,(np.arange(32)+.5)*360/32,x,v.mean(0)/u.mean(),(x+np.roll(x,16))/2))
pd.DataFrame(out,columns='block angle first last even'.split()).to_csv(D/'profiles.csv',index=False)
o=read('oof')
for (scope,test,i),q in o.query("model=='time_balance'").groupby(['scope','test','block']):
 y=g.dropna(subset=['measured_ra_um'])
 if scope=='core':y=y[~y.block_id.isin([7,8,9])]
 te=y.block_id==i
 tr=~te if test=='block_id' else y.rpm!=y[te].rpm.iloc[0]
 X=y[['wheel','rpm','depth','elapsed','xy','zbal']]
 pred=make_pipeline(StandardScaler(),Ridge(alpha=1)).fit(X[tr],y.measured_ra_um[tr]).predict(X[te])
 assert list(q.key)==list(y.pass_key[te])
 np.testing.assert_allclose(q.prediction,pred,atol=1e-12,rtol=0)
for (scope,test),q in read('dose_oof').query("model=='turns10'").groupby(['scope','test']):
 q=q.merge(g[['pass_key','rpm','index']],left_on='key',right_on='pass_key')
 x=q.rpm*(q['index']-np.where(q.block==1,3.5,3))/6
 for _,ix in q.groupby('block' if test=='block_id' else 'rpm').groups.items():
  train=~q.index.isin(ix)
  pred=x.loc[ix]*np.linalg.lstsq(x[train].values[:,None],q.actual[train],rcond=None)[0][0]
  np.testing.assert_allclose(pred,q.prediction.loc[ix],rtol=0,atol=1e-12)
assert len(read('opposition'))==480 and len(read('clock'))==320
assert (read('clock')['rank']==read('clock')['index']).all()
print('independent history and change replay passed')
