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
with PdfPages(O/'source.pdf') as pdf:
 f,a,b=page('Rotational signatures and the disputed blocks','Each bar counts passes matching the workbook speed. Blocks 7–9 are outlined in orange.')
 t=read('block_votes').query("axis=='XYZ'")
 for ax,k,label in [(a,'ring2','A    Workpiece speed'),(b,'wheel2','B    Wheel speed')]:
  u=t[t.method==k]
  ax.bar(u.block,u.pass_agree,color=teal,edgecolor=[red if i in (7,8,9) else teal for i in u.block],linewidth=2)
  ax.set_xticks(u.block);ax.tick_params(axis='x',labelsize=9);ax.set_ylim(0,21);ax.set_yticks(range(0,21,5));ax.set_xlabel('Archive block')
  ax.set_title(label,loc='left',pad=10,weight='bold')
 a.set_ylabel('Matching passes out of 20')
 f.text(.06,.05,'The workpiece diagnostic assumes a dominant second harmonic. Wheel scoring combines five harmonics.')
 pdf.savefig(f);plt.close(f)
 f,a,b=page('Checking the 40 versus 80 rpm ambiguity','Positive gain means successive 0.75 s intervals differ reproducibly. Block 7 has a disputed setting.')
 t=read('cycle_blocks').query('rpm in [40,80]').sort_values(['rpm','block'])
 for j,k in enumerate(['0','50']):
  a.barh(np.arange(len(t))+.17*(2*j-1),100*t[k],.33,color=[navy,teal][j],label=['First 7.5 s','Last 7.5 s'][j])
 a.set_yticks(range(len(t)),[f'{int(i)}  /  {int(r)}' for i,r in zip(t.block,t.rpm)],fontsize=9)
 a.axvline(0,color='gray',lw=.8);a.set_xlabel('Held error reduction (%)');a.legend(frameon=False,fontsize=9)
 a.set_title('A    Block / nominal rpm',loc='left',weight='bold')
 u=read('agreement')
 b.barh(np.arange(6),u.joint,color=[teal]+[navy]*5)
 b.set_yticks(range(6),[f'{r.b7}  {r.b8}  {r.b9}' for r in u.itertuples()])
 b.set_xlabel('Both speed votes agree out of 60')
 b.set_title('B    Assigned setting IDs for 7, 8, 9',loc='left',weight='bold')
 f.text(.06,.05,'Votes describe recorded signals. They cannot establish depth, specimen identity or linkage to a roughness row.')
 pdf.savefig(f)
