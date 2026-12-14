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
with PdfPages(O/'bridge.pdf') as pdf:
 f,a,b=page('What does vibration add to roughness prediction?','Passes 6–20   /   13 primary blocks   /   lower roughness error is better')
 t=read('timing_scores').query("scope=='core'").set_index('split')
 cols=['progress','early','same','previous','deviation','both']
 for ax,split,title in [(a,'block','A    Hold out one block'),(b,'rpm','B    Hold out one speed')]:
  vals=t.loc[split,cols].astype(float)*1000
  ax.barh(range(6),vals,color=[navy,teal,navy,navy,navy,navy])
  ax.axvline(vals.iloc[0],ls='--',color=red,lw=1.5)
  ax.set_yticks(range(6),['Baseline','Early mean','Same pass','Previous','Deviation','Both'],fontsize=10)
  ax.invert_yaxis();ax.set_xlim(0,10.4);ax.set_xlabel('Mean absolute error (nm)')
  ax.set_title(title,loc='left',weight='bold',pad=10)
  for j,y in enumerate(vals):ax.text(y+.1,j,f'{y:.2f}',va='center',fontsize=9)
 f.text(.06,.08,'Baseline includes settings, pass progression and elapsed time. Early mean uses the first five vibration records.')
 f.text(.06,.04,'Deviation subtracts that mean from the current signal. Both includes the early mean and the deviation.')
 pdf.savefig(f);plt.close(f)
 f,a,b=page('A close median can conceal large errors','2% residual advance scenario   /   each point is one primary block   /   last five passes minus first five')
 t=read('change_blocks').query("scope=='core' and advance==0.02 and first==1")
 for ax,key,title,unit in [(a,'Ra','A    Roughness','nm'),(b,'V','B    Vibration','log RMS ratio')]:
  v=t[t.outcome==key];scale=1000 if key=='Ra' else 1
  X=v.measured*scale;Y=v.simulated*scale
  low=min(X.min(),Y.min())-max(X.max()-X.min(),Y.max()-Y.min())*.12
  high=max(X.max(),Y.max())+max(X.max()-X.min(),Y.max()-Y.min())*.12
  ax.plot([low,high],[low,high],ls='--',color=navy,lw=1)
  ax.scatter(X,Y,color=teal,s=44)
  ax.set_xlim(low,high);ax.set_ylim(low,high);ax.set_xlabel(f'Measured change ({unit})');ax.set_ylabel(f'Simulated change ({unit})')
  ax.set_title(title,loc='left',weight='bold',pad=10)
 f.text(.06,.06,'Dashed line indicates agreement. The advance fraction and grain geometry were assumed. Block 1 lacks the first Ra label.',fontsize=10)
 pdf.savefig(f);plt.close(f)
