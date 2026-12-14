from pathlib import Path
import numpy as np,pandas as pd,sys,itertools
D=Path(__file__).parent
M=Path(sys.argv[1])
p=pd.read_csv(M/'passes.csv')
b=pd.read_csv(M/'block_medians.csv').set_index('block_id')
a=np.load(D/'power.npz')
assert list(a['id'])==list(p.pass_key)
rpm=np.arange(20,81,20);wheel=np.arange(25,41,5)
env=a['env'].astype(float);power=a['xyz'].astype(float)
f=np.arange(power.shape[-1])/8
scores=[];blocks=[];checks=[]
def evaluate(method,candidates,v,target):
 for j,axis in enumerate(['X','Y','Z','XYZ']):
  x=v[:,j] if j<3 else v.mean(1)
  assert np.isfinite(x).all()
  y=candidates[np.argmax(x,axis=1)]
  u=pd.DataFrame(x,columns=['s1','s2','s3','s4'])
  u['pass_key']=p.pass_key;u['block']=p.block_id;u['method']=method;u['axis']=axis
  u['estimate']=y;u['nominal']=p[target];scores.append(u)
  z=u.groupby('block')[['s1','s2','s3','s4']].median()
  z['estimate']=candidates[np.argmax(z.values,axis=1)]
  z['nominal']=b[target];z['axis']=axis;z['method']=method
  z['pass_agree']=u.estimate.eq(u.nominal).groupby(p.block_id).sum()
  blocks.append(z.reset_index())
  t=z.drop([7,8,9]);checks.append([method,axis,(t.estimate==t.nominal).sum(),t.pass_agree.sum(),*z.loc[[7,8,9],'estimate']])
for order in [1,2]:evaluate(f'ring{order}',rpm,env[:,:,np.rint(rpm*order*8/60).astype(int)],'rpm')
for pct in [1,2,4]:
 v=[]
 for speed in wheel:
  h=[]
  for k in range(1,6):
   hz=k*speed/(np.pi*.4)
   ix=np.where(abs(f-hz)<=hz*pct/100+.0625)[0]
   peak=ix[power[:,:,ix].argmax(2)]
   around=peak[:,:,None]+np.r_[-12:-4,5:13]
   bg=np.median(np.take_along_axis(power,around,axis=2),axis=2)
   h.append(np.log(power[:,:,ix].max(2)/bg))
  v.append(np.mean(h,axis=0))
 evaluate(f'wheel{pct}',wheel,np.stack(v,axis=-1),'wheel')
s=pd.concat(scores,ignore_index=True);s.to_csv(D/'votes.csv',index=False)
pd.concat(blocks).to_csv(D/'block_votes.csv',index=False)
r=pd.DataFrame(checks,columns='method axis core_blocks core_passes b7 b8 b9'.split())
r.to_csv(D/'checks.csv',index=False);print(r.to_string(index=False))
ids=[158,159,160,161,162]
t=p.iloc[np.array(ids)-1][['pass_key','block_id','wheel','rpm','depth','measured_ra_um']].copy()
t['row']=ids
for k in ['wheel','rpm','depth']:t['printed_'+k]=b.loc[[7,7,7,8,8],k].values
t['printed_ra']=[.2296,.2232,.2316,.096,.0998]
np.testing.assert_allclose(t.measured_ra_um,t.printed_ra,atol=1e-8)
t=t.join(s[s.axis=='XYZ'].pivot(index='pass_key',columns='method',values='estimate'),on='pass_key')
t.to_csv(D/'disputed.csv',index=False);print(t.to_string(index=False))
cols=['wheel','rpm','depth']
def slope(z):
 x=z[cols].values
 return np.linalg.lstsq((x-x.mean(0))/x.std(0),z.measured_ra_um-z.measured_ra_um.mean(),rcond=None)[0]
rows=[]
for perm in itertools.permutations([7,8,9]):
 z=b.copy();z.loc[[7,8,9],cols]=b.loc[list(perm),cols].values
 rows.append([*perm,*slope(z)])
u=pd.DataFrame(rows,columns=['b7','b8','b9',*cols])
u.to_csv(D/'mapping.csv',index=False);print(u)
ref=pd.read_csv(M/'settings.csv')
np.testing.assert_allclose(u.iloc[0,3:].values,ref[ref.scope=='full'].slope.values)
np.testing.assert_allclose(slope(b.drop([7,8,9])),ref[ref.scope=='core'].slope.values)
