from pathlib import Path
import numpy as np,pandas as pd,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D=Path(__file__).parent
O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
def read(k):return pd.read_csv(D/(k+'.csv'))
navy,teal,red='#183953','#008578','#bf5124'
plt.rcParams.update({'font.size':11,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
def page(title,sub):
 f,(a,b)=plt.subplots(1,2,figsize=(11,6))
 f.subplots_adjust(top=.73,bottom=.22,wspace=.4,left=.12,right=.96)
 f.text(.06,.91,title,size=18,weight='bold',color=navy)
 f.text(.06,.85,sub)
 return f,a,b
with PdfPages(O/'carrier.pdf') as pdf:
 f,a,b=page('Envelope timing and carrier coherence','120 passes   /   six blocks   /   twice-per-turn phase from nominal workpiece speed')
 t=read('timing').query("scope=='core'")
 for ax,key,title in [(a,'resultant','A    Envelope phase concentration'),(b,'coh2048','B    Median squared coherence')]:
  for i,col in enumerate([navy,teal]):
   v=t[t.band==i]
   ax.bar(np.arange(3)+.19*(2*i-1),v[key],.36,color=col,label=['5–7.5 kHz','7.5–10 kHz'][i])
  ax.set_xticks(range(3),v.pair);ax.set_ylim(0,1.05);ax.set_title(title,loc='left',pad=14,weight='bold')
 a.legend(loc='lower center',bbox_to_anchor=(.5,-.35),ncol=2,frameon=False)
 f.text(.56,.07,'2048 samples per segment   /   25 Hz bins')
 pdf.savefig(f);plt.close(f)
 f,a,b=page('Do the impact scenarios predict held blocks?','Mean absolute error across six relative amplitudes and six coherence values   /   lower is better')
 for ax,split,label in [(a,'block_id','A    Leave one block out'),(b,'rpm','B    Leave one speed out')]:
  t=read('scores').query("scope=='core' and split==@split").set_index('model')
  names=['mean','selected','(1.0, 0.6, 8.0)','(0.0, 0.6, 8.0)','(1.0, 0.0, 8.0)','(0.0, 0.0, 8.0)']
  ax.barh(range(6),t.loc[names,'mae'],color=[teal,red]+[navy]*4)
  ax.set_yticks(range(6),['Mean','Selected','Shared AM','Separate AM','Shared','Separate'])
  ax.set_xlim(0,.67);ax.set_title(label,loc='left',pad=14,weight='bold')
 f.text(.06,.071,'AM denotes periodic amplitude modulation. Fixed examples use Q = 8. Selection uses training blocks only.')
 pdf.savefig(f)
