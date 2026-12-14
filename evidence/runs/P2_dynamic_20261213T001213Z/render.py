from pathlib import Path
import numpy as np,pandas as pd,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D=Path(__file__).parent
O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
def read(k):return pd.read_csv(D/(k+'.csv'))
navy,teal,red='#183953','#008578','#bf5124'
colors=[navy,teal,red]
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
def title(f,a,b):
 f.text(.06,.935,a,size=19,weight='bold',color=navy)
 f.text(.06,.89,b,size=11)
with PdfPages(O/'dynamic.pdf') as pdf:
 f,axs=plt.subplots(2,3,figsize=(11.7,8.3),subplot_kw=dict(projection='polar'))
 f.subplots_adjust(top=.77,bottom=.12,wspace=.3,hspace=.61)
 title(f,'Shared modulation across vibration channels','5–10 kHz RMS envelope   /   Y sets the 2× phase   /   even orders only   /   radius relative to each pass mean')
 p=read('polar')
 for ax,b in zip(axs.flat,[3,4,6,10,13,16]):
  for k,col in zip('XYZ',colors):
   v=p[(p.block==b)&(p.axis==k)].iloc[0,2:].to_numpy(dtype=float)
   ax.plot(np.linspace(0,2*np.pi,33),np.r_[v,v[0]],color=col,label=k,lw=2)
  ax.set_ylim(0,2.4);ax.set_yticks([1,2]);ax.set_xticks(np.arange(4)*np.pi/2)
  ax.grid(alpha=.35);ax.set_title(f'Block {b}',weight='bold',pad=10)
 f.legend(*axs.flat[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.882),ncol=3,frameon=False)
 f.text(.06,.032,'20 passes per block. Half-turn symmetry is imposed for display. Angles do not locate the shaft or identify a defect.')
 pdf.savefig(f);plt.close(f)
 f,(a,b)=plt.subplots(1,2,figsize=(11.7,7))
 f.subplots_adjust(top=.74,bottom=.23,wspace=.5,left=.13,right=.95)
 title(f,'Two tests of the second harmonic','Six blocks   /   leave one block out   /   smaller errors are better   /   the two panels use different error metrics')
 s=read('scores').query("scope=='core' and split=='block_id'").set_index('model')
 m=['mean','settings','static','dynamic']
 a.barh(m,s.loc[m,'mae'],color=[teal,navy,navy,red])
 a.set_xlim(0,.35);a.set_xlabel('Mean absolute error in relative amplitude')
 a.set_title('A    Predict from process settings',loc='left',weight='bold',pad=18)
 u=read('cross_summary').query("scope=='core' and split=='block_id'")
 b.barh(np.arange(2)+.18,u.relative_error,.34,color=teal,label='Same pass')
 b.barh(np.arange(2)-.18,u.best_shifted,.34,color=navy,label='Best mismatched pass offset')
 b.set_yticks([0,1],['X','Z']);b.legend(frameon=False,loc='upper left');b.set_ylim(-.5,2)
 b.set_xlabel('Relative complex vector error')
 b.set_title('B    Estimate from simultaneous Y',loc='left',weight='bold',pad=18)
 f.text(.06,.08,'Static and transient forces use an axis-specific training gain. Panel B requires a measured Y channel during the test pass.')
 pdf.savefig(f)
