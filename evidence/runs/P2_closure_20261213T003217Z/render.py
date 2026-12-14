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
with PdfPages(O/'closure.pdf') as pdf:
 f,a,b=page('Carrier coupling persists across the campaign','Each dot represents one of 13 primary blocks. Edges have unknown engagement status.')
 t=read('band_blocks').query('block not in [7,8,9]')
 for ax,w,title in [(a,'center','A    Central eight seconds'),(b,'edge','B    First and last second')]:
  u=t[t.window2==w]
  for j,(k,col) in enumerate([('raw',navy),('partial',teal)]):
   v=u.pivot(index='block',columns='band',values=k)
   x=np.arange(len(v))+1
   ax.scatter(x+.12*(2*j-1),v.hi-v.lo,s=30,color=col,label=['Original','After AI3 and AI7 projection'][j])
  ax.set_ylim(-.06,.54);ax.set_xticks(x,v.index)
  ax.set_title(title,loc='left',pad=10,weight='bold');ax.set_xlabel('Block')
 a.set_ylabel('Upper minus lower coherence')
 a.legend(loc='lower left',frameon=False,fontsize=9)
 f.text(.06,.05,'Upper band 7.5–10 kHz   /   lower band 5–7.5 kHz   /   mean across the three channel pairs')
 pdf.savefig(f);plt.close(f)
 f,a,b=page('Testing the mechanism and roughness prediction','Phase test uses opposite ten-pass halves within each block. Roughness errors use held blocks or speeds.')
 c=read('closure').query("split=='time' and block not in [7,8,9]")
 for j,(k,col) in enumerate([('lo',navy),('hi',teal)]):
  v=c[c.band==k];x=np.arange(len(v))
  a.scatter(x+.12*(2*j-1),100*v.gain,color=col,label=['5–7.5 kHz','7.5–10 kHz'][j])
 a.set_xticks(x,v.block);a.set_xlabel('Block');a.set_ylim(0,100);a.set_ylabel('Squared error reduction (%)');a.legend(frameon=False,loc='lower right',fontsize=9)
 a.set_title('A    Phase closure versus zero',loc='left',pad=12,weight='bold')
 s=read('scores').query("scope=='core' and sample=='full'").set_index('split')
 cols=['base','drop_rpm','reference','center']
 for j,(k,col) in enumerate([('block',navy),('rpm',teal)]):
  b.barh(np.arange(4)+.17*(2*j-1),1000*s.loc[k,cols].astype(float),.32,color=col,label=['Block','Speed'][j])
 b.set_yticks(range(4),['Settings + pass','Omit rpm','Reference','Add contrast'],fontsize=9)
 b.set_ylim(-.6,4.2);b.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
 b.set_title('B    Roughness error',loc='left',pad=12,weight='bold');b.set_xlabel('Mean absolute error (nm)')
 f.text(.06,.045,'Reference adds elapsed time and directional RMS balance. Contrast adds two central coherence differences.',fontsize=10)
 pdf.savefig(f)
