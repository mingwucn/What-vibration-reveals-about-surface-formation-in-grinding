from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
M=Path(sys.argv[1])/'evidence/runs/P2_mechanics_20261212T230418Z'
g=pd.read_csv(M/'passes.csv').merge(pd.read_csv(M/'directions.csv'),validate='1:1',on=['block_id','pass_key']).merge(pd.read_csv(D/'clock.csv'),validate='1:1',on=['block_id','pass_key'])
assert len(g)==320 and (g['index']==g['rank']).all() and g.start.is_unique
g.start=pd.to_datetime(g.start,format='mixed')
assert (g.sort_values('start').start.diff().dt.total_seconds()-g.sort_values('start').seconds.shift()).dropna().min()>0
g['elapsed']=(g.start-g.groupby('block_id').start.transform('min')).dt.total_seconds()/60
g['index2']=g['index']**2
g['turns10']=g['index']*g.rpm/6
g['dRa']=g.groupby('block_id').measured_ra_um.diff()
g['pause']=g.step>=2*g.groupby('block_id').step.transform('median')
g['gapratio']=g.step/g.groupby('block_id').step.transform('median')
s=['wheel','rpm','depth'];b=['xy','zbal']
models={'settings':s,'balance':s+b,'position':s+['index'],'time':s+['elapsed'],'turns':s+['turns10'],'curve':s+['index','index2'],'curve_balance':s+['index','index2']+b,'time_balance':s+['elapsed']+b,'position_balance':s+['index']+b,'history':s+['index','index2','elapsed'],'history_balance':s+['index','index2','elapsed']+b}
g[['block_id','pass_key','index','elapsed','step','gapratio','pause','measured_ra_um','dRa','turns10','xy','zbal']].to_csv(D/'sequence.csv',index=False)
g=g[g.measured_ra_um.notna()]
out=[];summary=[];trends=[];contrasts=[]
for i,t in g.groupby('block_id'):
 y=t.measured_ra_um
 trends.append([i,t.global_rank.min(),t.step.median(),t.step.max(),t.elapsed.max(),y[t['index']<=5].mean(),y[t['index']>15].mean(),y.corr(t['index'],method='spearman'),t.pause.sum(),t[t.pause].dRa.mean(),t[~t.pause].dRa.mean()])
tr=pd.DataFrame(trends,columns='block first_rank typical_step max_step elapsed early late rho pauses pause_dRa ordinary_dRa'.split())
tr['change']=tr.late-tr.early
tr.to_csv(D/'trends.csv',index=False)
print(tr.round(5).to_string(index=False))
for scope,u in [('core',g[~g.block_id.isin([7,8,9])]),('full',g)]:
 y=u.measured_ra_um.values
 v=tr[tr.block.isin(u.block_id)]
 print(scope,'median change and rho',v.change.median(),v.rho.median(),'fall',(v.change<0).sum(),'paired gap difference', (v.pause_dRa-v.ordinary_dRa).median())
 for test in ['block_id','rpm']:
  for k in sorted(u[test].unique()):
   train=(u[test]!=k).values
   for name,c in models.items():
    X=u[c].values.astype(float)
    X=(X-X[train].mean(0))/X[train].std(0)
    a=X[train];z=y[train]
    pred=z.mean()+X[~train]@np.linalg.solve(a.T@a+np.eye(len(c)),a.T@(z-z.mean()))
    for key,i,obs,p in zip(u.pass_key[~train],u.block_id[~train],y[~train],pred):out.append([scope,test,i,key,name,obs,p,abs(p-obs)])
o=pd.DataFrame(out,columns='scope test block key model actual prediction error'.split())
o.to_csv(D/'oof.csv',index=False)
e=o.groupby(['scope','test','block','model']).error.mean().unstack()
e.to_csv(D/'errors.csv')
print(e.groupby(level=[0,1]).mean().T.round(6).to_string())
for (scope,test),q in e.groupby(level=[0,1]):
 for a,m in [('settings','position'),('settings','time'),('position','position_balance'),('curve','curve_balance'),('time','time_balance'),('history','history_balance'),('position','time'),('balance','history_balance')]:
  diff=q[a]-q[m];cut=(diff.sum()-diff)/(len(diff)-1)
  contrasts.append([scope,test,a,m,diff.mean(),cut.min(),cut.max(),(diff>0).sum()])
summary=pd.DataFrame(contrasts,columns='scope test reference model gain min_deleted max_deleted wins'.split())
summary.to_csv(D/'contrasts.csv',index=False)
print(summary.query("scope=='core'").round(6).to_string(index=False))
out=[]
for (scope,test,i),t in o.query("model=='balance'").groupby(['scope','test','block']):
 r=t[['prediction','actual']].rank().values
 ix=g[g.block_id==i]
 def partial(x):
  X=np.column_stack([np.ones(len(x)),x])
  a=r-X@np.linalg.lstsq(X,r,rcond=None)[0]
  return np.corrcoef(a.T)[0,1]
 out.append([scope,test,i,np.corrcoef(r.T)[0,1],partial(ix['index']),partial(ix.elapsed),partial(ix[['index','index2','elapsed']]),np.corrcoef(np.diff(t.prediction),np.diff(t.actual))[0,1]])
z=pd.DataFrame(out,columns='scope test block raw position minutes combined difference'.split())
z.to_csv(D/'partial.csv',index=False)
print(z.groupby(['scope','test']).median())
