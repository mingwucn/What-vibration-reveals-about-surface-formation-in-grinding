from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,sys
root=Path(__file__).resolve().parent
out=Path(sys.argv[1])
def read(k):return pd.read_csv(root/(k+'.csv'))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'pdf.fonttype':42})
blue='#146582';orange='#be5329';ink='#193447'
def save(fig,k):
 fig.savefig(out/(k+'.pdf'),bbox_inches='tight')
 plt.close(fig)
s=read('summary')
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,(scope,title) in zip(axes,[('full','All 16 blocks'),('omit789','13 blocks · refit excluding 7–9')]):
 for j,m in enumerate(['B0','B1','D','H','noAE','noV','low']):
  t=s[(s.scope==scope)&(s.model==m)]
  ax.scatter(t['mean'],j+np.array([0,.12,-.12]),color=[blue,orange,ink],s=[40,18,18])
 ax.set(yticks=range(7),yticklabels=['Median','Settings','Multimodal','Hybrid','Remove AE','Remove vibration','Vibration <10 kHz'],xlabel='Equal-block MAE (µm)',title=title)
 ax.invert_yaxis()
 if scope=='omit789':ax.set_xticks([.008,.0085,.009,.0095])
 ax.grid(axis='x',alpha=.2)
fig.suptitle('Held-out roughness error   /   large marker: seed 42 · small: 43 and 44',color=ink)
save(fig,'prediction')
r=read('index_sensitivity')
h=read('harmonic_check').query("source=='band' and model=='twice'")
fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
ax.axvspan(6.5,9.5,color='#eee')
for x,y,c,label in [(r.block,r.rho,blue,'Pass values'),(h.block,h.adjusted_rho,orange,'Index-adjusted ranks'),(r.block,r.diff_rho,ink,'Adjacent differences')]:
 ax.scatter(x,y,c=c,label=label)
ax.axhline(0,color='.75',lw=.8)
ax.set(xticks=range(1,17),xlabel='Archived block · shaded assignments disputed',ylabel='Rank correlation with Ra',ylim=(-1,1),title='Z vibration at 5–10 kHz and pass roughness')
ax.legend(ncol=3,loc='lower center',fontsize=9)
save(fig,'association')
fig,axes=plt.subplots(2,1,figsize=(10,6),layout='constrained')
for ax,t,title in [(axes[0],read('validation').query("search=='wide'"),'Original · Z low-pass envelope, once per turn vs fixed 1 Hz'),(axes[1],read('harmonic_check').query("source=='band'"),'Exploratory · Z 5–10 kHz envelope, twice per turn vs fixed 2 Hz')]:
 t=t[~t.block.isin([7,8,9])]
 u=t[t.model!='fixed'] if 'model' in t else t[t.rival!='fixed']
 x=u.block.values
 ax.vlines(x,u.low,u.high,color=ink,lw=2)
 ax.scatter(x,u.observed,label='Observed median and 95% resampling interval',color=ink,s=21)
 for j,(k,g) in enumerate(t.groupby('model' if 'model' in t else 'rival')):
  pos=g.block.values+.16*(1 if j else -1)
  ax.vlines(pos,g.sim_low,g.sim_high,color=[orange,blue][j],lw=3)
  ax.scatter(pos,g.sim_low,color=[orange,blue][j],marker='_',label=k)
 ax.set(xticks=x,ylabel='Dominant peak (Hz)',title=title)
 ax.legend(fontsize=8,loc='upper left',ncol=3)
 ax.set_ylim(0,5.25)
axes[1].set_xlabel('Archived block · simulated ranges span stress scenarios')
save(fig,'validation')
