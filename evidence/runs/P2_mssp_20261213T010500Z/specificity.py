from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
x=pd.read_csv(Path(sys.argv[1])/'observed.csv')
q=pd.read_csv(D/'bands.csv').query("low==1000 and high==3000").set_index('id').loc[x.pass_key,['X','Y','Z']].values
l=np.log(q)
s=np.c_[np.log(np.linalg.norm(q,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)].reshape(16,20,3)
z=x[['wheel','rpm','depth','position','turns','elapsed']].values.reshape(16,20,6)[:,5:]
y=x.Ra.values.reshape(16,20)[:,5:]*1000
rows=[]
for scope,u in [('core',~np.isin(np.arange(16),[6,7,8])),('all',np.ones(16,bool))]:
 for name,cols in [('joint',[0,1,2]),('level',[0]),('balance',[1,2])]:
  v=s[:,:,cols];sd=v[u,:5].reshape(-1,len(cols)).std(0)
  a=v[:,:5].mean(axis=1)
  X=np.concatenate([z,np.repeat(a[:,None,:],15,axis=1)],axis=2)
  for match in ['rpm','wheel','depth','wheel+rpm','wheel+depth','rpm+depth']:
   fields=match.split('+')
   setting=x[fields].values.reshape(16,20,-1)[:,0]
   for j in np.flatnonzero(u):
    block=np.flatnonzero(u&(setting==setting[j]).all(1))
    if len(block)<2:continue
    nearest=block[np.linalg.norm((v[j,5:,None,:]-a[block])/sd,axis=2).argmin(1)]
    for k in block[block!=j]:
     train=u.copy();train[[j,k]]=False
     h=X[train].reshape(-1,X.shape[2]);m=h.mean(0);w=h.std(0);w[w==0]=1
     h=(h-m)/w
     target=y[train].flatten()
     slope=np.linalg.solve(h.T@h+np.eye(len(m)),h.T@(target-target.mean()))/w
     pred=target.mean()+(X[j]-m)@slope
     swap=pred+(a[k]-a[j])@slope[6:]
     rows.append([scope,name,match,j+1,k+1,(nearest==j).mean(),1/len(block),abs(pred-y[j]).mean(),abs(swap-y[j]).mean()])
r=pd.DataFrame(rows,columns='scope features match block donor accuracy chance own swapped'.split())
r.to_csv(D/'specificity.csv',index=False)
key=['scope','features','match']
b=r.groupby(key+['block']).mean().drop(columns='donor')
v=b.groupby(level=key).mean()
v['blocks']=b.groupby(level=key).size()
v['pairs']=r.groupby(key).size()/2
v['wins']=(b.own<b.swapped).groupby(level=key).sum()
v.to_csv(D/'specificity_scores.csv')
print(v.loc['core'].round(4).to_string())
