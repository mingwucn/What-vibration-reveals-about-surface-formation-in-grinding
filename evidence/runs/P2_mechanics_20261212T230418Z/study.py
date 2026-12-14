from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
d=pd.read_csv(D/'passes.csv')
s=['wheel','rpm','depth']
b=d.groupby('block_id').median(numeric_only=True)
b.to_csv(D/'block_medians.csv')
z=d.dropna(subset=['measured_ra_um'])
assert len(z)==319
def slopes(x):
 a=x[s].values
 return np.linalg.lstsq((a-a.mean(0))/a.std(0),x.measured_ra_um-x.measured_ra_um.mean(),rcond=None)[0]
def fit(u,y,v):
 a=u.mean(0);sd=u.std(0);sd[sd==0]=1
 t=(u-a)/sd
 return y.mean()+(v-a)/sd@np.linalg.solve(t.T@t+np.eye(t.shape[1]),t.T@(y-y.mean()))
def loo(x):
 return (x.sum()-x)/(len(x)-1)
settings=[];out=[];corr=[];summary=[];null=[]
rng=np.load(D/'scrambled.npy')
for i,g in z.groupby('block_id'):
 y=g.measured_ra_um.rank().values
 h=np.column_stack([np.ones(len(g)),np.arange(len(g))])
 def adjust(v):return v-h@np.linalg.lstsq(h,v,rcond=None)[0]
 for axis in 'XYZ':
  for k in ['rms','cv','first','second']:
   x=g[axis+k].rank().values
   if np.isfinite(x).all():
    corr.append([i,axis,k,np.corrcoef(x,y)[0,1],np.corrcoef(adjust(x),adjust(y))[0,1],np.corrcoef(np.diff(x),np.diff(y))[0,1]])
pd.DataFrame(corr,columns='block axis feature raw adjusted rank_difference'.split()).to_csv(D/'association.csv',index=False)
for scope,u in [('core',b.drop([7,8,9])),('full',b)]:
 for j,k in enumerate(s):
  sl=slopes(u)[j]
  cut=[slopes(u.drop(i))[j] for i in u.index]
  settings.append([scope,k,sl,min(cut),max(cut),u[k].corr(u.measured_ra_um,method='spearman')])
 for pop in ['blocks','passes','angular']:
  if pop=='blocks':
   data=u.reset_index()
   models={'settings':s,'rpm':['rpm'],'mean':[]}
   models.update({'omit_'+k:[c for c in s if c!=k] for k in s})
  else:
   data=z[z.block_id.isin(u.index)]
   if pop=='angular':data=data[data.turns>=6]
   xyz=[k+'rms' for k in 'XYZ']
   models={'settings':s,'xyz':s+xyz,**{k:s+[k+'rms'] for k in 'XYZ'}}
   if pop=='angular':models.update(orders=s+xyz+[k+a for k in 'XYZ' for a in ['first','second']])
  ids=data.block_id.values;y=data.measured_ra_um.values
  assert np.isfinite(y).all()
  for i in sorted(set(ids)):
   te=ids==i;tr=~te
   assert not set(ids[tr])&set(ids[te])
   for name,cols in models.items():
    x=data[cols].values.astype(float)
    pred=fit(x[tr],y[tr],x[te]) if cols else np.repeat(y[tr].mean(),te.sum())
    for key,actual,p in zip(data.index[te],y[te],pred):
     out.append([scope,pop,i,name,str(i) if pop=='blocks' else d.loc[key,'pass_key'],actual,p,abs(p-actual)])
   if pop=='angular':
    for q in range(99):
     x=np.column_stack([data[s+xyz].values,rng[data.index,q].reshape(len(data),6)])
     pred=fit(x[tr],y[tr],x[te])
     null.append([scope,i,q,np.abs(pred-y[te]).mean()])
o=pd.DataFrame(out,columns='scope population block model key actual predicted error'.split())
o.to_csv(D/'oof.csv',index=False)
n=pd.DataFrame(null,columns='scope block draw mae'.split())
n.to_csv(D/'null.csv',index=False)
for (scope,pop),g in o.groupby(['scope','population']):
 e=g.groupby(['block','model']).error.mean().unstack()
 if pop=='angular':
  draws=n[n.scope==scope].pivot(index='block',columns='draw',values='mae')
  e['scrambled']=draws.mean(axis=1)
  print(scope,'scrambled mean quantiles',draws.mean().quantile([.025,.5,.975]).values)
 ref='settings' if pop=='blocks' else 'orders' if pop=='angular' else 'xyz'
 for k in e:
  diff=e[k]-e[ref]
  summary.append([scope,pop,k,len(e),e[k].mean(),ref,diff.mean(),loo(diff).min(),loo(diff).max(),(diff>0).sum()])
a=pd.DataFrame(settings,columns='scope factor slope min_deleted max_deleted rho'.split())
a.to_csv(D/'settings.csv',index=False)
m=pd.DataFrame(summary,columns='scope population model blocks mae reference difference min_deleted max_deleted reference_wins'.split())
m.to_csv(D/'scores.csv',index=False)
print(a.to_string(index=False),m.round(6).to_string(index=False))
for scope,x in [('core',b.drop([7,8,9])),('full',b)]:
 x=x[x.turns>=6]
 for axis in 'XYZ':
  print(scope,axis,x[[axis+k for k in ['corr','shift','detune','first','second']]].median().values)
print(pd.DataFrame(corr,columns='block axis feature raw adjusted diff'.split()).query('block not in [7,8,9]').groupby(['axis','feature']).median())
