from pathlib import Path
import pandas as pd,numpy as np,sys
D=Path(__file__).parent
M=Path(sys.argv[1])
p=pd.read_csv(M/'passes.csv').dropna(subset=['Xsecond'])
t=np.load(M/'turns.npz')
y=np.stack([t[k].mean(1) for k in p.pass_key])
c=2*np.fft.rfft(y)[:,:,2]/y.sum(-1)
out=[];scores=[]
for scope in ['core','all']:
 ok=~p.block_id.isin([7,9]).values if scope=='core' else np.ones(len(c),bool)
 for split in ['block_id','rpm']:
  for j in [0,2]:
   axis='XYZ'[j]
   rel=c[ok,j]*c[ok,1].conj()
   phase=np.mean(rel/abs(rel))
   for shift in range(20):
    pred=np.zeros(len(c),complex)
    for k in p[split][ok].unique():
     tr=ok&(p[split].values!=k)
     a=c[tr,1];gain=np.vdot(a,c[tr,j])/np.vdot(a,a)
     for b in p.block_id[ok&(p[split].values==k)].unique():
      ix=np.flatnonzero(p.block_id.values==b)
      assert len(ix)==20
      pred[ix]=gain*np.roll(c[ix,1],shift)
      if not shift:
       for i in ix:out.append([scope,split,axis,p.pass_key.iloc[i],c[i,j].real,c[i,j].imag,pred[i].real,pred[i].imag])
    scores.append([scope,split,axis,shift,abs(phase),np.angle(phase,deg=True),np.linalg.norm((pred-c[:,j])[ok])/np.linalg.norm(c[ok,j])])
pd.DataFrame(out,columns='scope split axis pass_key measured_re measured_im pred_re pred_im'.split()).to_csv(D/'cross_held.csv',index=False)
s=pd.DataFrame(scores,columns='scope split axis shift resultant phase_deg relative_error'.split())
s.to_csv(D/'cross.csv',index=False)
g=s.groupby(['scope','split','axis'])
v=g.first()[['resultant','phase_deg','relative_error']]
v['best_shifted']=s[s['shift']>0].groupby(['scope','split','axis']).relative_error.min()
v.to_csv(D/'cross_summary.csv');print(v.to_string())
