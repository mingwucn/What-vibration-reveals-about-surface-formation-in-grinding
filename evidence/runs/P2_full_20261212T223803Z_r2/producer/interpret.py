import pandas as pd,numpy as np,sys,json
from pathlib import Path
D=Path(sys.argv[1])
g=pd.read_csv(D/'cohort.csv').set_index('pass_key')
o=pd.read_csv(D/'predictions.csv')
cv=pd.read_csv(D/'inner.csv')
f=json.loads((D/'folds.json').read_text())
assert len(cv)==4752 and len(o)==(319+259)*18
for scope,folds in f['splits'].items():
 for i,fold in folds.items():
  train=g.loc[fold['train']]
  test=g.loc[fold['test']]
  assert set(test.block_id)=={int(i)} and int(i) not in set(train.block_id)
  rows=o[(o.scope==scope)&(o.block_id==int(i))]
  assert np.allclose(rows['median'],train.measured_ra_um.median())
  for m,t in rows.groupby('model'):
   q=cv[(cv.scope==scope)&(cv.outer==int(i))&(cv.model==m)]
   assert set(q.inner)==set(train.block_id)
   assert t.leaf.eq(q.groupby('leaf').mae.mean().sort_index(ascending=False).idxmin()).all()
   for _,r in t.groupby('seed'):
    assert sorted(test.index)==sorted(r.pass_key) and np.allclose(g.loc[r.pass_key].measured_ra_um,r.measured_ra_um)
o['residual']=o.prediction-o.measured_ra_um
o['error']=o.residual.abs()
o['control']=(o['median']-o.measured_ra_um).abs()
keys=['scope','seed','block_id']
e=o.groupby(keys+['model']).error.mean().unstack()
e['B0']=o.groupby(keys).control.mean()
e.to_csv(D/'mae.csv')
o.groupby(keys+['model']).agg(bias=('residual','mean'),outside=('outside','sum')).to_csv(D/'bias.csv')
summary=[]
for (scope,seed),q in e.groupby(level=[0,1]):
 for m in e.columns:
  row=[scope,seed,m,q[m].mean(),q[m].max(),q[m].idxmax()[2]]
  for k in ['B0','B1','D']:
   delta=q[m]-q[k]
   loo=(delta.sum()-delta)/(len(delta)-1)
   row.extend([delta.mean(),loo.min(),loo.max(),(delta<0).sum()])
  summary.append(row)
s=pd.DataFrame(summary,columns=['scope','seed','model','mean','worst','worst_block']+[k+'_'+v for k in ['B0','B1','D'] for v in ['delta','min','max','wins']])
s.to_csv(D/'summary.csv',index=False)
print(s[s.seed==42].round(5).to_string(index=False))
c=pd.read_csv(D/'contributions.csv')
keys=['pass_key','scope','seed','model']
c=c.merge(o[keys+['block_id','prediction']],on=keys,validate='1:1')
features=f['features']['H']
assert len(c)==(319+259)*6 and np.max(abs(c[features].sum(axis=1)+c.base-c.prediction))<1e-10
def group(k):
 if k.startswith('ae_'):return k[:k.rfind('_')].split('_')[1]
 if k.startswith('v'):return 'Vhigh' if int(k.split('_')[1])>=10000 else 'Vlow'
 return 'settings' if k in ['wheel','rpm','depth'] else 'derived'
groups=sorted(set(map(group,features)))
for name in groups:c[name]=c[[k for k in features if group(k)==name]].sum(axis=1)
ix=['scope','seed','model','block_id']
stats=c.groupby(ix)[groups+features].agg(['mean',lambda x:x.abs().mean()])
stats.columns=[k+'_'+('signed' if v=='mean' else 'absolute') for k,v in stats.columns]
stats.to_csv(D/'attribution.csv')
print(stats.filter(items=[k+'_absolute' for k in groups]).groupby(level=[0,2]).mean())
obs=[]
for b,t in g.groupby('block_id'):
 for k in features:
  x=t[k];y=t.measured_ra_um
  r=x.corr(y,method='spearman') if x.nunique()>1 else np.nan
  obs.append([b,k,len(x),x.median(),x.quantile(.25),x.quantile(.75),y.median(),r])
obs=pd.DataFrame(obs,columns='block feature n median q25 q75 ra_median rho'.split())
obs.to_csv(D/'observations.csv',index=False)
effects=[]
for (scope,seed,m,b),t in c.groupby(ix):
 tr=g.loc[f['splits'][scope][str(b)]['train']]
 for k in features:
  if k not in f['features'][m]:continue
  bins=np.unique(tr[k].quantile([0,.25,.5,.75,1]))
  vals=g.loc[t.pass_key,k].values
  for j,(lo,hi) in enumerate(zip(bins,bins[1:])):
   a=t.loc[(vals>=lo)&((vals<=hi) if j==len(bins)-2 else (vals<hi)),k]
   if len(a):effects.append([scope,seed,m,b,k,lo,hi,len(a),a.mean()])
pd.DataFrame(effects,columns='scope seed model block feature low high n mean_contribution'.split()).to_csv(D/'effects.csv',index=False)
rows=[]
for scope in ['full','omit789']:
 z=obs if scope=='full' else obs[~obs.block.isin([7,8,9])]
 for k,t in z.groupby('feature'):
  def score(m):return stats.xs((scope,m),level=[0,2])[k+'_absolute'].mean()
  rows.append([scope,k,group(k),score('D'),score('H'),t['median'].corr(t.ra_median,method='spearman'),t.rho.dropna().median() if t.rho.count() else np.nan,(t.rho>0).sum(),t.rho.count()])
z=pd.DataFrame(rows,columns='scope feature family D H between_rho within_median positive eligible'.split())
z.to_csv(D/'candidates.csv',index=False)
print(z.groupby('scope').apply(lambda t:t.nlargest(4,'D'),include_groups=False).to_string())
