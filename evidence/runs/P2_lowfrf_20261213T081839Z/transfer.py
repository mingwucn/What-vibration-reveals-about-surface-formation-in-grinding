"""Low-band adaptation of EVD-012 transfer.py. Run after fe.py."""
from pathlib import Path
import numpy as np,pandas as pd,sys,time
D=Path(__file__).parent
start=time.time()
R=Path(sys.argv[1])/'evidence/runs'
S=R/'P2_state_20261212T235052Z'
x=pd.read_csv(R/'P2_bridge_20261213T005500Z/observed.csv')
p=np.load(R/'P2_lowband_20261213T012500Z/power.npz')
f=p['hz']
assert np.array_equal(f,np.arange(1000,3001)) and p['power'].shape==(320,3,2001)
assert len(x)==len(set(x.pass_key))==len(set(p['id']))==320 and set(x.pass_key)==set(p['id'])
assert all(g.position.tolist()==list(range(1,21)) for _,g in x.groupby('block'))
ix=pd.Series(np.arange(320),index=p['id']).loc[x.pass_key].values
obs=p['power'][ix].reshape(16,20,3,-1)[:,:5].mean(axis=1)
assert (obs>0).all() and x.pass_key.iloc[0]=='1-01'
def relative(v):return np.maximum(v/v.mean(axis=-1,keepdims=True),1e-12)
def db(v):return 10*np.log10(v)
m=relative(obs.sum(axis=1));y=db(m)
np.savez_compressed(D/'measured.npz',hz=f,blocks=np.arange(1,17),keys=x.pass_key.to_numpy(str).reshape(16,20)[:,:5],axis_power=obs,axis_db=db(relative(obs)))
F=pd.read_csv(S/'forces.csv').query("mesh=='w6h1' and shape=='mixed' and n==64 and preload==1")
z=np.load(S/'loads.npz')
g=x.groupby('block').first()
def support(H,hz,load,stiffness):
 k=1.5e5*(load/1e5)**(1/3)
 roller=stiffness*(1+.03j)-(2*np.pi*hz)**2*.1/1000
 v=np.tile(k.astype(complex),(len(hz),1))
 v[:,1:]=1/(1/v[:,1:]+1/roller[:,None])
 A=v[:,:,None]*H
 I=np.eye(9);T=np.linalg.solve(I+A,A)
 err=abs(T-A@(I-T)).max()
 assert err<1e-8
 return np.mean(abs(T[:,1:,0])**2,axis=1),err
cases={'reference':(2,.02,10000,1),'loss01':(2,.01,10000,1),'loss04':(2,.04,10000,1),'soft':(2,.02,1000,1),'stiff':(2,.02,100000,1),'mesh3':(3,.02,10000,1),'step25':(2,.02,10000,2)}
frames=[];scores=[];diag=[];trans=[];curves={};reference={}
for scenario,(mesh,loss,k,step) in cases.items():
 a=np.load(D/f'low{mesh}_{loss}.npz')
 H=a['H'][::step];hz=a['hz'][::step];e=a['errors'][::step]
 assert np.array_equal(hz,np.arange(1000,3001,12.5*step))
 assert e[:,0].max()<1e-5 and e[:,1].max()<1e-6 and e[:,2].min()>-1e-10
 pred={}
 for dep in [20,30,40,50]:
  key,=F[(F.stiffness==k)&(F.depth==dep)].key
  loads=z[key]
  assert loads.shape==(64,9) and (loads>0).all()
  vv,ee=zip(*(support(H,hz,l,k) for l in loads))
  gain=np.mean(vv,axis=0)
  assert (gain>0).all()
  if scenario=='reference':reference[dep]=gain
  diff=db(gain/reference[dep][::step])
  diag.append([scenario,dep,mesh,loss,k,12.5*step,key,int(a['dofs']),float(a['seconds']),e[:,0].max(),e[:,1].max(),e[:,2].min(),max(ee),abs(diff).mean(),abs(diff).max()])
  trans.append(pd.DataFrame(dict(scenario=scenario,depth_um=dep,hz=hz,gain=gain,delta_db=diff)))
  for b,t in g[g.depth==dep].iterrows():
   tau=np.sqrt(400*214/614*dep*.001)/(t.wheel*1000)
   pulse=np.sinc(hz*tau)**4
   flat=relative(np.interp(f,hz,pulse));struct=relative(np.interp(f,hz,pulse*gain))
   frames.append(pd.DataFrame(dict(scenario=scenario,block=b,hz=f,tau_s=tau,measured=m[b-1],flat=flat,structural=struct,measured_db=y[b-1],flat_db=db(flat),structural_db=db(struct))))
   pred[b]=dict(flat=db(flat),structural=db(struct))
 for cohort,blocks in [('core',[i for i in g.index if i not in (7,8,9)]),('all',list(g.index))]:
  for split in ['block','rpm']:
   for b in blocks:
    fold=lambda i:i if split=='block' else int(g.rpm[i])
    tr=[j for j in blocks if fold(j)!=fold(b)]
    key=f'{cohort}_{split}_{fold(b)}'
    emp=y[np.array(tr)-1].mean(axis=0)
    curves[key]=emp
    for model,w in dict(**pred[b],empirical=emp).items():
     scores.append([cohort,split,fold(b),b,int(g.rpm[b]),scenario,model,abs(y[b-1]-w).mean(),' '.join(map(str,tr))])
 print(scenario,time.time()-start)
np.savez_compressed(D/'empirical_db.npz',hz=f,**curves)
pd.DataFrame(diag,columns='scenario depth_um mesh_mm loss stiffness_N_mm spacing_hz load_key dofs grid_seconds residual_max reciprocity_max passivity_min interface_max matched_mae_db matched_max_db'.split()).to_csv(D/'diagnostics.csv',index=False)
pd.concat(trans).to_csv(D/'transfer.csv',index=False)
pd.concat(frames).sort_values(['scenario','block','hz']).to_csv(D/'spectra.csv',index=False)
a=pd.DataFrame(scores,columns='cohort split fold block rpm scenario model mae_db empirical_training_blocks'.split())
a.to_csv(D/'scores.csv',index=False)
w=a.pivot(index=['cohort','split','fold','block','rpm','scenario'],columns='model',values='mae_db').reset_index()
w['flat_gain']=w.flat-w.structural;w['empirical_gain']=w.empirical-w.structural
w.to_csv(D/'per_block.csv',index=False)
def summarize(keys):
 rows=[]
 for vals,t in w.groupby(keys):
  for ctrl in ['flat','empirical']:
   d=t[ctrl]-t.structural
   loo=(d.sum()-d)/(len(d)-1)
   rows.append([*vals,ctrl,len(d),t[ctrl].mean(),t.structural.mean(),d.mean(),(d>0).sum(),loo.min(),loo.max()])
 u=pd.DataFrame(rows,columns=keys+'control n control_db structural_db gain_db wins min_delete max_delete'.split())
 group=[k for k in keys if k!='scenario']+['control']
 u=u.merge(u.query("scenario=='reference'")[group+['gain_db']].rename(columns={'gain_db':'reference_gain_db'}),on=group,validate='m:1')
 u['reversal']=u.gain_db*u.reference_gain_db<0
 return u
u=summarize(['cohort','split','scenario'])
u.to_csv(D/'summary.csv',index=False)
summarize(['cohort','split','rpm','scenario']).to_csv(D/'by_speed.csv',index=False)
print(u.query("cohort=='core' and (scenario=='reference' or (split=='block' and control=='flat'))").round(5).to_string(index=False))
print('seconds',time.time()-start)
