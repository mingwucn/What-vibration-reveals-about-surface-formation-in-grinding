from common import *
h=pd.read_csv(P/'nested_held.csv')
s=pd.read_csv(P/'nested_scores.csv')
print(h.groupby(['scope','split','clock']).size(),h.model.unique())
models=['base','nested','stylus','stylusPlus']
out=[];missing=[]
for split in ['block','rpm','forward']:
 for clock in ['earlyClock','index','time']:
  for model in models:
   u=h.query('scope=="core" and split==@split and clock==@clock and model==@model')
   blocks=ids('core')[6 if split=='forward' else 0:]
   for b in blocks:
    q=u[u.block==b]
    if len(q)!=15:missing.append((split,clock,model,b,len(q)));continue
    z=x[(x.block==b)&(x.position>5)]
    assert q.id.tolist()==z.pass_key.tolist() and np.allclose(q.measured,z.Ra*1000)
    out.append(dict(scope='core',split=split,clock=clock,design=model,block=b,rpm=rpm[b],rank=rank[b],fold=fold(split,b),passes=15,keys=' '.join(q.id),**metrics((q.measured-q.predicted).values)))
pd.DataFrame(missing,columns=['split','clock','model','block','rows']).to_csv(D/'missing.csv',index=False)
assert not missing,missing
t=pd.DataFrame(out)
for (split,clock,model),g in t.groupby(['split','clock','design']):
 v=s.query('scope=="core" and split==@split and clock==@clock').iloc[0]
 assert len(g)==v.n and abs(g.mae_nm.mean()-v[model])<1e-9
t.to_csv(D/'pass5_by_block.csv',index=False)
a=summary(t,['split','clock'],models)
a.to_csv(D/'pass5_summary.csv',index=False)
a.query("metric=='mae_nm' and control=='base'").to_csv(D/'inspection.csv',index=False)
print(a.query("design=='nested' and clock=='earlyClock'").round(5).to_string(index=False))
rows=[]
for prefix,band in [('lowforest','1000-3000'),('forest','5000-10000')]:
 q=pd.read_csv(P/(prefix+'_held.csv'));ref=pd.read_csv(P/(prefix+'_scores.csv'))
 assert np.allclose(q.ensemble,q[['s42','s43','s44']].mean(axis=1))
 for (split,b,m),g in q.groupby(['split','block','model']):
  z=x[(x.block==b)&(x.position>5)]
  assert g.id.tolist()==z.pass_key.tolist() and np.allclose(g.observed,z.Ra*1000)
  assert (g.fold==fold(split,b)).all()
  rows.append(dict(split=split,block=b,rpm=rpm[b],fold=fold(split,b),band_hz=band,clock='time',design=m,passes=len(g),seed='ensemble',**metrics((g.observed-g.ensemble).values)))
 t=pd.DataFrame(rows)
 for r in ref[ref.seed=='ensemble'].itertuples():
  g=t[(t.band_hz==band)&(t.split==r.split)&(t.design==r.model)]
  assert set(g.block)==set(ids('core'))
  np.testing.assert_allclose(g[['mae_nm','mean_nm2','within_nm2']].mean(),[r.mae,r.bias2,r.within],atol=1e-9)
t.to_csv(D/'trajectory_components.csv',index=False)
a=summary(t,['split','band_hz'],['k5','same','both','previous'],True)
a.to_csv(D/'trajectory_summary.csv',index=False)
print(a.query("design=='k5' and metric in ['within_nm2','slope_nm2','remainder_nm2']").round(4).to_string(index=False))
r=[]
for (band,split),g in t.groupby(['band_hz','split']):
 for metric in ['within_nm2','slope_nm2','remainder_nm2']:
  z=g.pivot(index=['block','rpm'],columns='design',values=metric)
  d=z.base-z.k5
  for speed,v in d.groupby(level='rpm'):
   r.append([band,split,metric,speed,len(v),v.mean(),d.drop(speed,level='rpm').mean(),d.std(),d.min(),d.max()])
pd.DataFrame(r,columns='band_hz split metric rpm blocks speed_gain omit_speed_gain gain_sd gain_min gain_max'.split()).to_csv(D/'speed_deletions.csv',index=False)
