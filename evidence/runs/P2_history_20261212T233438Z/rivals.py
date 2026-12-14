import sys,numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).parent
M=Path(sys.argv[1])/'evidence/runs/P2_mechanics_20261212T230418Z'
g=pd.read_csv(M/'passes.csv')
u=(np.arange(32)+.5)*2*np.pi/32
def shapes(n):
 a=np.cos(u[None,:]-2*np.pi*np.arange(n)[:,None]/n)
 return np.maximum(a,0)**1.5,np.maximum(-a,0)**1.5
def predict(y,m):
 z=m-m.mean(1,keepdims=True)
 h=np.maximum(z@(y-y.mean())/(z*z).sum(1),0)
 fit=y.mean()+h[:,None]*z
 j=np.argmin(((fit-y)**2).mean(1))
 return fit[j],j
a,b=shapes(32)
fixture,j=predict(1+2*a[3]+b[3],a+.5*b)
np.testing.assert_allclose(fixture,1+2*a[3]+b[3])
rows=[]
with np.load(M/'turns.npz') as data:
 for r in g.itertuples():
  if r.turns<6:continue
  for axis,v in zip('XYZ',data[r.pass_key]):
   first,last=np.split(v,2)
   y=first.mean(0)
   for n in [32,128]:
    a,b=shapes(n)
    for k,weights in [('single',[0]),('equal',[1]),('flexible',[.25,.5,.75,1])]:
     m=np.vstack([a+w*b for w in weights])
     p,j=predict(y,m)
     rows.append([r.block_id,r.pass_key,axis,n,k,weights[j//n],j%n,np.sqrt(np.mean((last-p)**2))/last.mean()])
   for k,h in [('pure',[2]),('mixed',[1,2])]:
    wave=u[:,None]*h
    X=np.column_stack([np.ones(32),np.cos(wave),np.sin(wave)])
    p=X@np.linalg.lstsq(X,y,rcond=None)[0]
    rows.append([r.block_id,r.pass_key,axis,0,k,np.nan,np.nan,np.sqrt(np.mean((last-p)**2))/last.mean()])
q=pd.DataFrame(rows,columns='block key axis resolution model ratio phase_index error'.split())
q.to_csv(D/'rivals.csv',index=False)
core=q[~q.block.isin([7,8,9])]
w=core.groupby(['block','resolution','model']).error.mean().unstack()
print(w.to_string(),w.groupby(level=1).mean().to_string())
print('max resolution change',abs(w.xs(32,level=1).flexible-w.xs(128,level=1).flexible).max())
s=pd.read_csv(D/'sequence.csv')
o=pd.read_csv(D/'oof.csv').merge(s[['pass_key','index']],left_on='key',right_on='pass_key')
rows=[]
for keys,t in o.groupby(['scope','test','block','model']):
 e=t[t['index']<=5]
 z=t[t['index']>5]
 rows.append([*keys,abs((z.actual-e.actual.mean())-(z.prediction-e.prediction.mean())).mean(),abs(z.actual-e.actual.mean()).mean()])
a=pd.DataFrame(rows,columns='scope test block model change_error persistence'.split())
a.to_csv(D/'change.csv',index=False)
print(a.query("scope=='core'").groupby(['test','model']).change_error.mean().unstack().T)
p=pd.read_csv(D/'opposition.csv').merge(s,left_on='key',right_on='pass_key')
rows=[]
for (i,k),t in p.groupby(['block','axis']):
 x=np.column_stack([np.ones(len(t)),t['index']])
 z=t[['gain','measured_ra_um']].rank().values
 rows.append([i,k,np.corrcoef(z.T)[0,1],np.corrcoef((z-x@np.linalg.lstsq(x,z,rcond=None)[0]).T)[0,1]])
df=pd.DataFrame(rows,columns='block axis rho adjusted'.split())
df.to_csv(D/'asymmetry.csv',index=False)
print(df[~df.block.isin([7,8,9])].groupby('axis').median())
