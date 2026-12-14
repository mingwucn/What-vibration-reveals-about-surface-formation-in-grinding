from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
read=lambda k:pd.read_csv(D/(k+'.csv'))
def out(rows,names,name):
 t=pd.DataFrame(rows,columns=names.split());t.to_csv(D/(name+'.csv'),index=False);return t
def gain(x):
 d=(x.sum()-x)/(len(x)-1)
 return [x.mean(),d.min(),d.max(),int((x>0).sum())]
key=['scope','split','band']
o=read('errors')
rows=[]
for k,v in o.groupby(key+['clock']):
 base=v[v.model=='base'].set_index('block')
 for name,z in v.groupby('model'):
  p=z.set_index('block')
  rows.append([*k,name,len(p),*p[['mae','mse','bias2','within']].mean(),*gain(base.mae-p.mae),*gain(base.bias2-p.bias2),*gain(base.within-p.within)])
q=out(rows,'scope split band clock model n mae mse bias2 within gain min_del max_del wins bias_gain bias_min bias_max bias_wins within_gain within_min within_max within_wins','scores')
rows=[]
for k,g in read('swaps').groupby(key+['training']):
 t=g.groupby('block')[['correct','swapped']].mean()
 rows.append([*k,len(t),*t.mean(),*gain(t.swapped-t.correct)])
s=out(rows,'scope split band training n correct swapped gain min_del max_del wins','donor')
rows=[]
for k,g in read('alignment').groupby(key):
 p=g.pivot(index='block',columns='offset',values='mse')
 ref=g[g.offset==0].set_index('block').null
 rows.append([*k,len(p),ref.mean(),p[0].mean(),p.iloc[:,1:].mean().min(),(p.iloc[:,1:].mean()>p[0].mean()).sum(),*gain(ref-p[0])])
a=out(rows,'scope split band n zero same best_shift shifts_beaten gain min_del max_del wins','residual_test')
x=pd.read_csv(Path(sys.argv[1])/'observed.csv')
y=x.Ra.to_numpy().reshape(16,20)[:,5:]*1000
r=np.load(D/'residuals.npz')
rows=[]
for scope,u in [('core',~np.isin(np.arange(16),[6,7,8])),('all',np.ones(16,bool))]:
 for name,t,z in [('Ra',y,r['y'])]:
  w=t[u];between=w.mean(1).var();within=w.var(1).mean();remain=(z[u]**2).mean()
  np.testing.assert_allclose(w.var(),between+within)
  rows.append([scope,name,w.var(),between,within,remain,between/w.var()])
v=out(rows,'scope variable total between within detrended between_fraction','variance')
print(v.to_string(index=False))
p=q.query("scope=='core' and clock=='time' and band=='5000-10000'")
print(p[['split','model','mae','bias2','within','gain','min_del','wins','bias_min']].round(4).to_string(index=False))
print(q.query("scope=='core' and clock=='time' and model=='k5'")[['split','band','gain','min_del','bias_min']].round(4).to_string(index=False))
print(s.query("scope=='core' and band=='5000-10000'").round(4).to_string(index=False))
print(a.query("scope=='core'").round(4).to_string(index=False))
