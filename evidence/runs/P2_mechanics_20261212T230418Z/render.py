from pathlib import Path
import numpy as np,pandas as pd,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
P=Path(__file__).parent
O=Path(sys.argv[1])
O.mkdir(exist_ok=True)
ink='#183449';blue='#007b86';orange='#be5329'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','pdf.fonttype':42})
def read(k):return pd.read_csv(P/(k+'.csv'))
def header(fig,title,sub):
 fig.text(.055,.949,title,fontsize=18,weight='bold')
 fig.text(.055,.914,sub,fontsize=10)
def save(pdf,fig):
 pdf.savefig(fig)
 plt.close(fig)
d=read('passes')
b=read('block_medians')
core=b[~b.block_id.isin([7,8,9])]
with PdfPages(O/'mechanics.pdf') as pdf:
 fig,axs=plt.subplots(2,2,figsize=(11,8))
 fig.subplots_adjust(left=.1,right=.955,bottom=.11,top=.815,wspace=.31,hspace=.57)
 header(fig,'Process settings and surface formation','13 blocks excluding 7–9   /   Each dot represents one archived setting.   /   Ra in µm')
 ax=axs[0,0]
 for _,r in core.iterrows():
  ax.scatter(r.rpm,r.measured_ra_um,color=blue)
  ax.annotate(str(int(r.block_id)),(r.rpm,r.measured_ra_um),xytext=(5,0),textcoords='offset points',fontsize=8)
 ax.set(xticks=[20,40,60,80],xlim=(15,88),xlabel='Workpiece speed (rpm)',ylabel='Block median Ra (µm)',title='A    Recorded roughness')
 ax=axs[0,1]
 q=read('settings').query("scope=='core'")
 ax.axvline(0,color='.75')
 for i,r in enumerate(q.itertuples()):
  ax.plot([r.min_deleted,r.max_deleted],[i,i],color=blue,lw=3)
  ax.scatter(r.slope,i,color=ink,zorder=3)
 ax.set(yticks=[0,1,2],yticklabels=['Wheel','Workpiece','Depth'],ylim=(-.6,2.6),xlabel='µm per setting SD · lines span block deletions',title='B    Adjusted linear slopes')
 ax=axs[1,0];tracks=np.load(P/'tracks.npy')
 for t,k in [(1,ink),(3,orange),(10,blue)]:
  ax.plot((np.arange(512)+.5)/512,tracks[t-1],label=str(t),color=k)
 ax.legend(title='Encounters',frameon=False)
 ax.set(xlabel='Position / track pitch',ylabel='Normalized height',title='C    Simulated profile at one virtual site')
 ax=axs[1,1]
 q=read('speed_oof').query("scope=='core'").groupby(['model','test']).error.mean().unstack()
 for i,k in enumerate(['fixed_pitch','rpm','inverse','inverse2','mean']):
  ax.scatter(q.loc[k,'block'],i,color=blue,label='Hold block' if not i else None)
  ax.scatter(q.loc[k,'speed'],i,color=orange,marker='s',label='Hold speed' if not i else None)
 ax.set(yticks=range(5),yticklabels=['Repeat, fixed pitch','Linear rpm','1 / rpm','1 / rpm²','Mean'],xlabel='Held-out block-median MAE (µm)',ylim=(-.6,6),title='D    Rival trends at 10 s')
 ax.legend(ncol=2,frameon=False,loc='upper left')
 save(pdf,fig)
 fig,axs=plt.subplots(2,2,figsize=(11,8))
 fig.subplots_adjust(left=.095,right=.96,bottom=.1,top=.815,wspace=.33,hspace=.6)
 header(fig,'Directional vibration and roughness','5–10 kHz   /   Experimental XYZ channels   /   Nominal speed, no encoder')
 ax=axs[0,0]
 for j,(k,col) in enumerate(zip('XYZ',[ink,blue,orange])):
  ax.scatter(core.rpm+(j-1)*1.6,core[k+'peak'],label=k,color=col,s=20)
 ax.plot([20,80],[2/3,8/3],color=ink,ls='--',label='2× rpm / 60')
 ax.axhline(2,color='.7',ls=':')
 ax.set(title='A    Dominant envelope frequency',ylabel='Block median (Hz)',xlabel='Workpiece speed (rpm) · symbols offset',xticks=[20,40,60,80])
 ax.legend(ncol=2,fontsize=8,frameon=False)
 ax=axs[0,1]
 for j,(k,col) in enumerate(zip(['corr','shift','detune'],[blue,ink,orange])):
  for i,axis in enumerate('XYZ'):
   ax.scatter(i+.14*(j-1)+np.linspace(-.04,.04,6),core[axis+k].dropna(),s=16,color=col,label=['Nominal','Shifted','+5%'][j] if i==0 else None)
 ax.set(xticks=range(3),xticklabels=list('XYZ'),ylabel='Median split-half r',title='B    Repeatability across six blocks',ylim=(-1,1.4))
 ax.legend(loc='upper left',ncol=3,fontsize=8,frameon=False)
 ax=axs[1,0]
 q=read('challenge_summary').query("scope=='core' and alpha==1")
 for j,(k,col) in enumerate(zip(['block_id','rpm'],[blue,orange])):
  ax.scatter(q[q.test==k][['settings','common','balance','all']].values[0],range(4),color=col,label=['Hold block','Hold speed'][j])
 ax.set(yticks=range(4),yticklabels=['Settings','+ common','+ balance','+ both'],xlabel='Equal-block pass MAE (µm)',title='C    Held-out prediction',ylim=(-.6,4.4))
 ax.legend(ncol=2,frameon=False)
 ax=axs[1,1]
 q=read('pairing').query("scope=='core' and test=='block_id'")
 ax.axhline(0,color='.7')
 for i,k in enumerate(['rho','adjusted']):
  ax.scatter(q.block,q[k],color=[blue,orange][i],label=['Raw ranks','Index adjusted'][i])
 ax.set(xticks=q.block,xlabel='Block',ylabel='Prediction vs Ra rank correlation',title='D    Sensitivity to archive order',ylim=(-1,1.35))
 ax.legend(ncol=2,frameon=False,fontsize=9)
 save(pdf,fig)
# Each page is a deterministic polar lookup into the stored turn arrays.
n=180
yy,xx=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
rad=np.hypot(xx,yy);sector=(np.arctan2(-yy,xx)%(2*np.pi)*32/(2*np.pi)).astype(int)
cm=plt.get_cmap('RdBu_r');norm=Normalize(-12,12,clip=True)
with np.load(P/'turns.npz') as data,PdfPages(O/'atlas.pdf') as pdf:
 for i,g in d.groupby('block_id'):
  fig=plt.figure(figsize=(12,10))
  r=g.iloc[0]
  flag='   /   disputed settings' if i in (7,8,9) else ''
  header(fig,f'Block {i:02}    /    XYZ polar atlas{flag}',f'{r.wheel:g} m/s wheel   ·   {r.rpm:g} rpm workpiece   ·   {r.depth:g} µm depth   ·   {int(r.turns)} nominal turns   ·   '+('descriptive only' if r.turns<6 else 'split-half eligible'))
  for j,row in enumerate(g.itertuples()):
   x=.046+(j%4)*.236;y=.742-(j//4)*.155
   a=data[row.pass_key]
   vals=20*np.log10(a/np.median(a,axis=(1,2),keepdims=True))
   tile=vals[:,np.minimum((rad*a.shape[1]).astype(int),a.shape[1]-1),sector]
   tile[:,rad>1]=np.nan
   ax=fig.add_axes([x,y,.207,.085])
   ax.imshow(np.hstack(tile),cmap=cm,norm=norm,interpolation='nearest')
   ax.set_axis_off()
   ra=f'Ra {row.measured_ra_um:.4f} µm' if j or i!=1 else 'No paired target'
   fig.text(x+.103,y+.095,row.pass_key+'    ·    '+ra,ha='center',weight='bold',fontsize=9)
   for l,k in enumerate('XYZ'):fig.text(x+.0345+l*.069,y-.012,k,ha='center',fontsize=8)
  fig.colorbar(ScalarMappable(norm=norm,cmap=cm),cax=fig.add_axes([.29,.061,.42,.012]),orientation='horizontal',extend='both',label='5–10 kHz RMS relative to each pass-axis median (dB)')
  fig.text(.5,.088,'First turn at centre  ·  0° at right, increasing counterclockwise  ·  arbitrary origin per pass  ·  colour clipped at ±12 dB',ha='center',fontsize=9)
  save(pdf,fig)
