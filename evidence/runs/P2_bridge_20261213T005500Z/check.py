from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
D=Path(__file__).parent
read=lambda s:pd.read_csv(D/(s+'.csv'))
q=read('grain').query("mode==2 and density==2 and h0>0").assign(advance=.02)
g=pd.concat([q,read('extra')])
t=g.groupby(['block','position','advance'])[['ra','all2']].mean().reset_index()
x=read('observed').dropna(subset=['Ra'])
t=t.merge(x[['block','position','rpm','Ra','V']],on=['block','position'],validate='m:1')
t['log']=.5*np.log(t.all2)
rows=[]
for first in [1,2]:
 for adv,z in t.groupby('advance'):
  w=z.groupby('block').rpm.first()
  for scope,idx in [('core',w.drop([7,8,9]).index),('all',w.index)]:
   cols=['Ra','V','ra','log']
   d=z[z.position>=16].groupby('block')[cols].mean()-z[z.position.between(first,5)].groupby('block')[cols].mean()
   for outcome,model in [('Ra','ra'),('V','log')]:
    a=d.loc[idx,outcome];b=d.loc[idx,model]
    for k in idx:
     y=a.drop(k);fit=LinearRegression().fit(w.loc[y.index].values[:,None],y)
     rows.append([first,adv,scope,outcome,k,a[k],b[k],y.mean(),fit.predict([[w[k]]])[0]])
o=pd.DataFrame(rows,columns='first advance scope outcome block measured simulated mean speed'.split())
o.to_csv(D/'change_blocks.csv',index=False)
out=[]
for k,v in o.groupby(['first','advance','scope','outcome']):
 out.append([*k,v.measured.median(),v.simulated.median(),v.measured.corr(v.simulated,method='spearman'),*[abs(v[j]-v.measured).mean() for j in ['simulated','mean','speed']]])
s=pd.DataFrame(out,columns='first advance scope outcome observed predicted rho mae mean_mae speed_mae'.split())
s.to_csv(D/'changes.csv',index=False);print(s[s.scope=='core'].round(6).to_string(index=False))
p=np.load(D/'operators.npz');x=x.reset_index(drop=True)
assert list(p['ids'])==list(x.pass_key)
held=read('held')
coef=read('fits').query('selected==True')
for r in coef.itertuples():
 keep=~x.block.isin([7,8,9]) if r.scope=='core' else x.block>0
 train=keep&(x[r.split]!=r.fold);test=keep&~train
 h=held[(held.scope==r.scope)&(held.split==r.split)&(held.fold==r.fold)]
 assert not set(x.block[train])&set(x.block[test])
 for j,tgt in enumerate(['Ra','V']):
  v=p['X'][list(p['case']).index(r.model),:,j:j+1]
  m=LinearRegression(positive=True).fit(v[train],x[tgt][train])
  z=h[(h.model=='joint')&(h.outcome==tgt)]
  assert list(z.id)==list(x.pass_key[test])
  np.testing.assert_allclose(z.predicted,m.predict(v[test]),atol=1e-8)
  for model in (['progress','same','average'] if j==0 else ['progress']):
   a=x[['wheel','rpm','depth','position','turns','elapsed']].values
   if model!='progress':
    sig=x[['V','xy','zbal']]
    a=np.column_stack([a,sig if model=='same' else sig.groupby(x.block).transform('mean')])
   pred=make_pipeline(StandardScaler(),Ridge(alpha=1,solver='svd')).fit(a[train],x[tgt][train]).predict(a[test])
   np.testing.assert_allclose(h[(h.model==model)&(h.outcome==tgt)].predicted,pred,atol=1e-8)
print('Independent constrained regression and SVD checks passed',len(coef),'folds')
