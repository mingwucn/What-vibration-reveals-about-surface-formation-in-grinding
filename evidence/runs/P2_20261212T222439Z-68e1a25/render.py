from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd,sys
p=Path(__file__).resolve().parent
out=Path(sys.argv[1])
b=pd.read_csv(p/'blocks.csv')
q=pd.read_csv(p/'mae.csv')
fig,axes=plt.subplots(2,1,figsize=(9,6),layout='constrained')
for ax,shaft in zip(axes,['wheel','ring']):
 for col,label in [('_corr','Nominal'),('_null','Shifted'),('_detuned_corr','+5% speed')]:
  ax.scatter(b.block_id,b[shaft+col],label=label)
 ax.set(xticks=range(1,17),ylim=(-1,1),ylabel=shaft+' · median r')
 ax.axhline(0,color='.8',zorder=-1)
axes[0].legend(ncol=3)
axes[1].set_xlabel('Archived block · blank when fewer than six turns')
fig.savefig(out/'folds.pdf')
fig,axes=plt.subplots(2,1,figsize=(9,6),layout='constrained')
for ax,(scope,g) in zip(axes,q.groupby('scope')):
 for k in ['median','settings','signals','both','augmented']:ax.scatter(g.block_id,g[k],label=k)
 ax.set(xticks=range(1,17),ylabel='MAE (µm)',yscale='log',title=scope)
axes[0].legend(ncol=5,fontsize=8)
axes[1].set_xlabel('Held-out block')
fig.savefig(out/'errors.pdf')
a=np.load(p/'3-01.npz')['ring']
fig=plt.figure(figsize=(9,4),layout='constrained')
ax=fig.add_subplot(121)
ax.imshow(a,aspect='auto',origin='lower',extent=(0,360,0,len(a)))
ax.set(xlabel='Nominal angle (degrees)',ylabel='Turn',title='3-01 · arbitrary origin')
ax=fig.add_subplot(122,projection='polar')
ax.grid(False)
im=ax.pcolormesh(np.linspace(0,2*np.pi,33),np.arange(len(a)+1),a)
fig.colorbar(im,label='Z RMS (recorded units)')
fig.savefig(out/'example.pdf')
