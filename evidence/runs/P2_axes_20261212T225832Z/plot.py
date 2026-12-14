from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,sys
D=Path(__file__).parent
a=np.load(D/'xyz.npy')
v=100*(a/np.median(a,axis=(1,2),keepdims=True)-1)
lim=np.ceil(abs(v).max())
fig=plt.figure(figsize=(10,6.6),layout='constrained')
gs=fig.add_gridspec(2,3,height_ratios=[1,2])
for j,k in enumerate('XYZ'):
 ax=fig.add_subplot(gs[0,j])
 ax.imshow(v[j],origin='lower',extent=(0,360,.5,8.5),aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim)
 ax.set(xticks=[0,90,180,270,360],yticks=[1,4,8],title=k+' vibration',xlabel='Nominal angle (°)')
 if not j:ax.set_ylabel('Turn')
 ax=fig.add_subplot(gs[1,j],projection='polar')
 ax.grid(False)
 im=ax.pcolormesh(np.linspace(0,2*np.pi,33),np.arange(9),v[j],cmap='RdBu_r',vmin=-lim,vmax=lim)
 ax.set_yticks([])
 ax.set_xticks(np.arange(4)*np.pi/2)
fig.suptitle('Pass 3-01   /   5–10 kHz RMS   /   60 rpm assumed\nSame data in both rows · first turn at centre · arbitrary shared origin',fontsize=14)
fig.colorbar(im,ax=fig.axes,orientation='horizontal',shrink=.7,pad=.05,label='Deviation from each axis median (%)')
for ext in ['pdf','png']:fig.savefig(Path(sys.argv[1])/('xyz.'+ext),dpi=120)
