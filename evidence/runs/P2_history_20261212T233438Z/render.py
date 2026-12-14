from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np,pandas as pd,sys
D=Path(__file__).parent
O=Path(sys.argv[1])
O.mkdir(exist_ok=True)
def read(k):return pd.read_csv(D/(k+'.csv'))
def core(t):return t[~t.block.isin([7,8,9])]
navy='#16334b';teal='#007b80';rust='#bd4c23'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':navy,'pdf.fonttype':42})
def page(title,sub):
 f,ax=plt.subplots(2,2,figsize=(11.7,8.3))
 f.subplots_adjust(left=.1,bottom=.1,top=.81,right=.96,wspace=.37,hspace=.6)
 f.text(.06,.94,title,color=navy,weight='bold',fontsize=18)
 f.text(.06,.9,sub,fontsize=11,color=navy)
 return f,ax.ravel()
with PdfPages(O/'history.pdf') as pdf:
 f,(a,b,c,e)=page('Roughness declines along the recording sequence','Block medians and predictions use separate units of comparison. Panels B–D omit disputed blocks 7–9.')
 t=read('trends').sort_values('first_rank')
 for j,r in enumerate(t.itertuples()):
  color=rust if r.block in [7,8,9] else teal
  a.plot([j,j],[r.early,r.late],color=color,lw=2)
  a.scatter(j,r.early,facecolor='white',edgecolor=color,s=22,zorder=3)
  a.scatter(j,r.late,color=color,s=18,zorder=3)
 a.set(title='A   First five (open) and last five (filled)',xticks=np.arange(16),xticklabels=t.block,xlabel='Block in header time order · disputed in orange',ylabel='Mean Ra (µm)')
 q=core(read('plot_blocks'))
 for rpm,y in q.groupby('rpm'):
  b.scatter([rpm]*len(y),-y.change,color=teal)
  b.plot([rpm-6,rpm+6],[-y.change.median()]*2,color=navy,lw=2)
 b.set(title='B   Early minus late roughness',xticks=[20,40,60,80],xlabel='Workpiece speed (rpm) · bars show median',ylabel='Decrease (µm)')
 for r in q.itertuples():
  c.plot([0,1],[r.raw,r.minutes],color='#c2ccd1')
 c.scatter(np.zeros(len(q)),q.raw,color=teal)
 c.scatter(np.ones(len(q)),q.minutes,color=rust)
 c.axhline(0,color=navy,lw=.6)
 c.set(title='C   Directional prediction vs Ra',xticks=[0,1],xticklabels=['Raw ranks','Elapsed-time adjusted'],ylabel='Within-block correlation',xlim=(-.28,1.28))
 v=read('plot_errors')
 for j,test in enumerate(['block_id','rpm']):
  y=v[v.test==test]
  e.scatter(y.mae,np.arange(len(y)),c=[teal,rust][j],marker=['o','s'][j],label=['Hold block','Hold rpm'][j])
 e.set(yticks=np.arange(len(y)),yticklabels=y.label,title='D   Change from early mean',xlabel='Later-pass MAE (µm)',ylim=(-.6,len(y)+.5))
 e.legend(loc='upper left',ncol=2,frameon=False,fontsize=9)
 pdf.savefig(f);plt.close(f)
 f,(a,b,c,e)=page('A dominant second harmonic with unequal half turns','Nominal angular origin only. Templates are fitted on early turns and evaluated on later turns.')
 for ax,k in [(a,3),(b,10)]:
  q=read('profiles').query('block==@k')
  for col,color,label in [('first',navy,'Early'),('last',teal,'Later'),('even',rust,'Symmetric')]:
   ax.plot(q.angle,q[col],color=color,label=label,ls='--' if col=='even' else '-')
  ax.set(title=f'Pass {k}-01   /   Y axis',xlabel='Nominal workpiece angle (°)',xticks=[0,90,180,270,360],ylabel='RMS / early mean')
  ax.legend(frameon=False,ncol=3,fontsize=8)
 q=read('shape_scores')
 for ax,cols,title in [(c,['even','full'],'C   Measured profiles'),(e,['equal','flexible','mixed'],'D   Competing response shapes')]:
  for j,k in enumerate(cols):
   ax.scatter(q.block,q[k],color=[rust,teal,navy][j],marker=['s','o','x'][j],label={'even':'Symmetric','full':'Full turn','equal':'Equal','flexible':'Variable','mixed':'1× + 2×'}[k])
  ax.set(xticks=q.block,xlabel='Eligible block',title=title,ylabel='Normalized prediction error',ylim=(.3,.68))
  ax.legend(frameon=False,ncol=3,fontsize=8)
 pdf.savefig(f);plt.close(f)
