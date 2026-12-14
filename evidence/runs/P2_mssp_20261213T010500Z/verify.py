from pathlib import Path
import pandas as pd,numpy as np,sys
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D=Path(__file__).parent
read=lambda k:pd.read_csv(D/(k+'.csv'))
x=pd.read_csv(Path(sys.argv[1])/'observed.csv')
h=read('nested_held')
o=read('outer')
q=read('inner')
clk=pd.read_csv(Path(sys.argv[2])/'clock.csv').groupby('block_id').global_rank.min().rank()
selected=q.loc[q.groupby(['scope','split','clock','fold']).inner_mae.idxmin()].set_index(['scope','split','clock','fold']).band
vectors={};rows=[]
for (lo,hi),b in read('bands').groupby(['low','high']):
 band=f'{lo}-{hi}';z=b.set_index('id').loc[x.pass_key,['X','Y','Z']].values
 l=np.log(z)
 v=np.c_[np.log(np.linalg.norm(z,axis=1)),(l[:,0]-l[:,1])/np.sqrt(2),(2*l[:,2]-l[:,0]-l[:,1])/np.sqrt(6)]
 early=x.position<=5
 a=pd.DataFrame(v[early]).groupby(x.block[early].values).mean()
 vectors[band]=a.loc[x.block].to_numpy()
 for scope,ok in [('core',~x.block.isin([7,8,9])),('all',x.block>0)]:
  sd=v[early&ok].std(0)
  for i in np.flatnonzero(ok&~early):
   j=x.iloc[i];blocks=x.block[ok&(x.rpm==j.rpm)].unique()
   distance=np.linalg.norm((a.loc[blocks].values-v[i])/sd,axis=1)
   rows.append([scope,band,j.block,j.pass_key,j.position,blocks[distance.argmin()],1/len(blocks),int(blocks[distance.argmin()]==j.block)])
r=pd.DataFrame(rows,columns='scope band block id position nearest chance correct'.split())
r.to_csv(D/'retrieval.csv',index=False)
s=[]
for first in [6,16]:
 for k,t in r[r.position>=first].groupby(['scope','band']):
  a=t.groupby('block')[['correct','chance']].mean()
  s.append([first,*k,*a.mean(),(a.correct>a.chance).sum(),len(a)])
s=pd.DataFrame(s,columns='first scope band accuracy chance wins blocks'.split())
s.to_csv(D/'retrieval_scores.csv',index=False);print(s[s.scope=='core'].round(4).to_string(index=False))
z=x[['wheel','rpm','depth','position','turns','elapsed']].values
t=np.c_[x.block.map(clk),x.block.map(x[x.position==5].set_index('block').elapsed)/4]
X={'time':z,'index':z[:,:-1],'earlyClock':np.c_[z[:,:-1],t],'allClock':np.c_[z,t]}
y=1000*x.Ra.values
early=x.block.map(x[x.position.between(2,5)].groupby('block').Ra.mean())*1000
assert not h.duplicated(['scope','split','clock','model','id']).any()
for (scope,split,clock,block),g in h.groupby(['scope','split','clock','block']):
 tr=(x.position>5)&((~x.block.isin([7,8,9])) if scope=='core' else (x.block>0))
 te=(x.position>5)&(x.block==block)
 if split=='block':tr &= x.block!=block;fold=block-1
 elif split=='rpm':fold=x.rpm[te].iloc[0];tr &= x.rpm!=fold
 else:fold=clk[block];tr &= x.block.map(clk)<fold
 band=selected[scope,split,clock,fold]
 a=X[clock];best=np.c_[a,vectors[band]]
 for name,v in {'base':a,'nested':best,'low':np.c_[a,vectors['1000-3000']],'high':np.c_[a,vectors['5000-10000']],'stylus':np.c_[a,early],'stylusPlus':np.c_[best,early]}.items():
  p=make_pipeline(StandardScaler(),Ridge(alpha=1,solver='svd')).fit(v[tr],y[tr]).predict(v[te])
  t=g[g.model==name]
  assert t.id.tolist()==x.pass_key[te].tolist()
  np.testing.assert_allclose(t.predicted,p,atol=1e-7)
print('Independent SVD outer replay',len(h))
s=o.query("scope=='core' and clock=='time'").groupby(['split','model'])[['bias2','within','mae']].mean()
s.to_csv(D/'decomposition.csv');print(s.round(4))
