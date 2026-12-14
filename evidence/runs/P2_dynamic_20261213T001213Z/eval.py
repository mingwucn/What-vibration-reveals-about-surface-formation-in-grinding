from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
M=Path(sys.argv[1])
t=np.load(M/'turns.npz')
p=pd.read_csv(M/'passes.csv').dropna(subset=['Xsecond'])
b=pd.read_csv(M/'block_medians.csv').dropna(subset=['Xsecond'])
assert len(p)==160 and len(b)==8
ph=[];curves=[]
for row in p.itertuples():
 y=t[row.pass_key].mean(1)
 y=y/y.mean(1,keepdims=True)
 c=np.fft.rfft(y)/32
 np.testing.assert_allclose(2*abs(c[:,2]),[row.Xsecond,row.Ysecond,row.Zsecond])
 phi=np.angle(c[:,2]);theta=np.angle(np.exp(1j*(phi-phi[1])))
 # Remove odd orders for half-turn ambiguity, shift 2x phase to zero.
 c[:,1::2]=0;c[:,-1]=0
 aligned=np.fft.irfft(32*c*np.exp(-.5j*phi[1]*np.arange(17)))
 for i,k in enumerate('XYZ'):
  ph.append([row.block_id,row.pass_key,k,theta[i],2*abs(c[i,2])])
  curves.append([row.block_id,k,*aligned[i]])
pd.DataFrame(curves,columns=['block','axis',*range(32)]).groupby(['block','axis']).mean().to_csv(D/'polar.csv')
q=pd.DataFrame(ph,columns='block pass_key axis radians amplitude'.split());q.to_csv(D/'phase.csv',index=False)
q['z']=np.exp(1j*q.radians)
m=q.groupby(['block','axis']).z.mean()
pd.DataFrame(dict(resultant=abs(m),angle_deg=np.angle(m,deg=True))).to_csv(D/'phase_summary.csv')
print('core',q[~q.block.isin([7,9])].groupby('axis').z.mean())
def fine(n):return pd.concat([pd.read_csv(D/f'fine{r}_{n}.csv') for r in [60,80]],ignore_index=True)
f=fine(4096)
print('fine change',abs(f.dynamic-fine(2048).dynamic).max(),'vs static',abs(f.dynamic-f.static).max())
assert abs(f.dynamic-fine(2048).dynamic).max()<1e-4
b=b.merge(f,on=['depth','rpm'],validate='m:1')
assert len(b)==8
rows=[]
for scope,u in [('core',b[~b.block_id.isin([7,9])]),('all',b)]:
 for split in ['block_id','rpm']:
  for k in u[split].unique():
   train=u[u[split]!=k];test=u[u[split]==k]
   features=['wheel','rpm','depth']
   x=train[features];sd=x.std(ddof=0).replace(0,1)
   X=((x-x.mean())/sd).values
   T=((test[features]-x.mean())/sd).values
   for axis in 'XYZ':
    y=train[axis+'second'].values
    pred={'mean':np.full(len(test),y.mean()),'settings':y.mean()+T@np.linalg.solve(X.T@X+np.eye(3),X.T@(y-y.mean()))}
    for model in ['static','dynamic']:
     v=train[model].values
     pred[model]=test[model].values*(v@y)/(v@v)
    for model,vals in pred.items():
     for block,truth,val in zip(test.block_id,test[axis+'second'],vals):
      rows.append([scope,split,model,axis,block,truth,val,abs(truth-val)])
o=pd.DataFrame(rows,columns='scope split model axis block measured prediction error'.split())
o.to_csv(D/'held.csv',index=False)
g=o.groupby(['scope','split','model'])
s=g.error.mean().rename('mae').to_frame()
s['worst_deletion']=g.error.sum().sub(g.apply(lambda z:z.groupby('block').error.sum().min(),include_groups=False))/(g.size()-3)
s.to_csv(D/'scores.csv');print(s)
v=o.groupby(['scope','split','block','model']).error.mean().unstack()
v.groupby(level=[0,1]).transform('sum').sub(v).div(v.groupby(level=[0,1]).transform('size')-1,axis=0).to_csv(D/'deletions.csv')
