from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
M=Path(sys.argv[1])/'evidence/runs/P2_mechanics_20261212T230418Z'
d=pd.read_csv(M/'passes.csv')
env=np.load(M/'envelopes.npy')
def test(a):
 n=len(a)//2
 x=a[:n].mean(0);y=a[n:]
 even=(x+np.roll(x,16))/2
 err=lambda h:np.sqrt(np.mean((y-h)**2))/y.mean()
 odd=lambda h:h[:16]-h[16:]
 return err(x.mean()),err(even),err(x),np.corrcoef(odd(x),odd(y.mean(0)))[0,1] if np.std(odd(x))>1.e-10 else np.nan
u=np.arange(32)*2*np.pi/32
for j,k in [(1,0),(0,1),(1,1)]:
 t=np.tile(2+j*.25*np.cos(u)+k*.5*np.cos(2*u),(8,1))
 _,even,all_,_=test(t)
 assert all_<1e-10 and (even>.01)==bool(j)
out=[];reg=[];ph=[]
T=(np.arange(800)+.5)/100
with np.load(M/'turns.npz') as z:
 for i,r in d.iterrows():
  if r.turns>=6:
   for axis,a in zip('XYZ',z[r.pass_key]):out.append([r.block_id,r.pass_key,axis,*test(a)])
  for model,orders in [('fixed',[2]),('once',[1]),('twice',[2]),('both',[1,2]),('even',[2,4]),('all',[1,2,3,4])]:
   for scale in ([1] if model=='fixed' else [.99,1,1.01]):
    f=1 if model=='fixed' else r.rpm/60*scale
    w=T[:,None]*2*np.pi*np.array(orders)*f
    X=np.column_stack([np.ones(800),np.cos(w),np.sin(w)])
    y=env[i].T
    beta=np.linalg.lstsq(X[:400],y[:400],rcond=None)[0]
    pred=X[400:]@beta
    errors=np.sqrt(((pred-y[400:])**2).mean(0))/y[400:].mean(0)
    for axis,e in zip('XYZ',errors):reg.append([r.block_id,r.pass_key,axis,model,scale,e])
    if model=='all' and scale==1:
     coef=np.linalg.lstsq(X,y,rcond=None)[0]
     h=coef[1:5]-1j*coef[5:9]
     for j,axis in enumerate('XYZ'):
      ph.append([r.block_id,r.pass_key,axis,*np.angle(h[:2,j]),*abs(h[:,j]/coef[0,j])])
a=pd.DataFrame(out,columns='block key axis constant even full odd_r'.split())
a['gain']=a.even-a.full
a.to_csv(D/'opposition.csv',index=False)
b=pd.DataFrame(reg,columns='block key axis model speed_scale error'.split())
b.to_csv(D/'harmonics.csv',index=False)
p=pd.DataFrame(ph,columns='block key axis phi1 phi2 amp1 amp2 amp3 amp4'.split())
p.to_csv(D/'phase.csv',index=False)
rng=np.random.default_rng(42)
rows=[]
for (i,axis),g in p.groupby(['block','axis']):
 x=np.exp(2j*g.phi1.values);y=np.exp(-1j*g.phi2.values)
 null=[abs(np.mean(x*rng.permutation(y))) for _ in range(499)]
 rows.append([i,axis,abs(np.mean(x*y)),np.median(null),np.percentile(null,95)])
s=pd.DataFrame(rows,columns='block axis concentration shuffled p95'.split())
s.to_csv(D/'coupling.csv',index=False)
for scope,exc in [('core',[7,8,9]),('full',[])]:
 q=a[~a.block.isin(exc)].groupby(['block','axis']).mean(numeric_only=True)
 print(scope,q.groupby('axis').mean(),q.gain.groupby('block').mean())
 print(s[~s.block.isin(exc)].groupby('axis').median(numeric_only=True))
 v=b[~b.block.isin(exc)].groupby(['block','speed_scale','model']).error.mean().unstack()
 print(v.groupby('speed_scale').mean().to_string())
 print(v.xs(1,level=1).round(3).to_string())
