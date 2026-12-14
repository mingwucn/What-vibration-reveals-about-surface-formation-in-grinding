from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
M,H=map(Path,sys.argv[1:])
x=pd.read_csv(H/'sequence.csv').merge(pd.read_csv(M/'passes.csv')[['pass_key','block_id','wheel','rpm','depth','Xrms','Yrms','Zrms']],on=['pass_key','block_id'],validate='1:1').rename(columns={'index':'position','block_id':'block','measured_ra_um':'Ra'})
assert len(x)==320 and (x.groupby('block').size()==20).all()
x['V']=np.log(np.linalg.norm(x[['Xrms','Yrms','Zrms']].values,axis=1))
x['turns']=x.position*x.rpm
x.to_csv(D/'observed.csv',index=False)
u=x.dropna(subset=['Ra']).reset_index(drop=True)
assert len(u)==319
z=pd.read_csv(D/'grain.csv')
g=pd.read_csv(D/'gains.csv').query('mesh==2 and spacing==12.5')
assert z.balance.max()<1e-9 and (z.cut2>=0).all()
print('no cuts',len(z[z.cut2==0]))
print(z.groupby('mode').ra.agg(['min','median','max']))
# Average sections over replicated wheels before the sensor operator.
suite={}
for (mode,h0),t in z.groupby(['mode','h0']):
 for case,v,loss,operator in [('FE',t[t.density==2],.02,'fe'),('flat',t[t.density==2],.02,'flat'),('thin',t[t.density==1],.02,'fe'),('dense',t[t.density==4],.02,'fe'),('lowLoss',t[t.density==2],.01,'fe'),('highLoss',t[t.density==2],.04,'fe')]:
  a=v.groupby(['block','position'])[['ra','cut2','all2']].mean().reset_index()
  a=u[['block','position']].merge(a,on=['block','position'],validate='1:1').merge(g[g.loss==loss],on='block',validate='m:1',sort=False)
  assert (a[['block','position']].values==u[['block','position']].values).all()
  for force in (['cut2','all2'] if h0 else ['cut2']):
   name=f'{case}_{mode}_{int(h0*1e6)}_{force}'
   power=a[force]*a[operator]
   suite[name]=np.column_stack([a.ra,.5*np.log(power.clip(lower=1e-30))])
keys=list(suite)
P=np.stack(list(suite.values()))
np.savez_compressed(D/'operators.npz',case=np.array(keys),ids=u.pass_key.to_numpy(dtype='U8'),X=P)
signals=['V','xy','zbal']
base=['wheel','rpm','depth']
progress=base+['position','turns','elapsed']
X=u[signals].to_numpy()
def roll(i):
 return u.groupby('block',sort=False)[signals].transform(lambda y:np.roll(y.to_numpy(),i)).values
variants={'same':X,'average':u.groupby('block')[signals].transform('mean').values}
for i in range(1,20):variants['shift%02d'%i]=roll(i)
Y=u[['Ra','V']].values
rows=[];details=[];coef=[]
for scope,eligible in [('core',~u.block.isin([7,8,9]).values),('all',np.ones(len(u),bool))]:
 for split in ['block','rpm']:
  for k in u[split][eligible].unique():
   tr=eligible&(u[split].values!=k);te=eligible&~tr
   assert not set(u.block[tr])&set(u.block[te])
   y=Y[tr];m=y.mean(0)
   center=P[:,tr].mean(axis=1,keepdims=True)
   W=P[:,tr]-center
   bet=np.maximum((W*(y-m)).sum(1)/np.maximum((W*W).sum(1),1e-24),0)
   cal=m+(P-center)*bet[:,None,:]
   loss=np.mean(abs(cal[:,tr]-y)/abs(y-m).mean(0),axis=(1,2))
   allowed=[i for i,name in enumerate(keys) if name.startswith('FE_') and '_3_' not in name]
   best=min(allowed,key=lambda j:loss[j])
   for j,name in enumerate(keys):
    coef.append([scope,split,k,name,*bet[j],*center[j,0],*m,loss[j],j==best])
   def ridge(x):
    a=x[tr];sd=a.std(0);sd[sd==0]=1
    w=(x-a.mean(0))/sd
    return m+w@np.linalg.solve(w[tr].T@w[tr]+np.eye(w.shape[1]),w[tr].T@(y-m))
   preds={'mean':np.tile(m,(len(Y),1)),'settings':ridge(u[base].values),'progress':ridge(u[progress].values),'joint':cal[best]}
   preds.update(dict(zip(keys,cal)))
   for name,f in variants.items():preds[name]=ridge(np.column_stack([u[progress].values,f]))[:,:1]
   ii=np.flatnonzero(te)
   for name,p in preds.items():
    for j in range(p.shape[1]):
     for b in np.unique(u.block.values[ii]):
      ix=ii[u.block.values[ii]==b]
      rows.append([scope,split,k,b,name,['Ra','V'][j],np.mean(abs(p[ix,j]-Y[ix,j]))])
     if name in ['mean','settings','progress','joint','same','average'] or name.startswith('shift'):
      details.extend([scope,split,k,name,['Ra','V'][j],u.pass_key.iat[i],Y[i,j],p[i,j]] for i in ii)
o=pd.DataFrame(rows,columns='scope split fold block model outcome mae'.split())
assert np.isfinite(o.mae).all()
o.to_csv(D/'block_errors.csv',index=False)
pd.DataFrame(details,columns='scope split fold model outcome id observed predicted'.split()).to_csv(D/'held.csv',index=False)
c=pd.DataFrame(coef,columns='scope split fold model betaRa betaV meanXRa meanXV meanRa meanV loss selected'.split())
c.to_csv(D/'fits.csv',index=False)
gg=o.groupby(['scope','split','outcome','model'])
s=gg.mae.agg(['mean','sum','count','min','max'])
s['min_deleted']=(s['sum']-s['max'])/(s['count']-1)
s['max_deleted']=(s['sum']-s['min'])/(s['count']-1)
s.to_csv(D/'scores.csv')
print(o[o.model.isin(['progress','mean','joint','same','average','settings'])].pivot_table(index=['scope','split','outcome'],columns='model',values='mae').round(6).to_string())
print(c[c.selected].groupby(['scope','split','model']).size())
r=[]
for (scope,split),d in o.groupby(['scope','split']):
 v=d[d.outcome=='Ra'].pivot(index='block',columns='model',values='mae')
 delta=v.progress-v.same
 alt=v.filter(like='shift')
 r.append([scope,split,delta.mean(),((delta.sum()-delta)/(len(delta)-1)).min(),alt.mean().min(),alt.mean().median(),(alt.mean()>v.same.mean()).sum(),(v.same<v.average).sum(),len(v)])
r=pd.DataFrame(r,columns='scope split gain min_gain_delete best_shift median_shift shifts_beaten wins_average blocks'.split())
r.to_csv(D/'controls.csv',index=False);print(r.to_string(index=False))
res=[]
for b,t in u.groupby('block'):
 a=np.stack([np.ones(len(t)),t.elapsed.values,t.position.values],axis=1)
 features=t[['Ra',*signals]].values
 z=features-a@np.linalg.lstsq(a,features,rcond=None)[0]
 res.append([b,*np.corrcoef(z.T)[0,1:]])
v=pd.DataFrame(res,columns=['block',*signals])
v.to_csv(D/'residual.csv',index=False);print(v[~v.block.isin([7,8,9])][signals].median())
