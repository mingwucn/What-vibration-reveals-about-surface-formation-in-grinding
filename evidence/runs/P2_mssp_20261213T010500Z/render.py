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
with PdfPages(O/'mssp.pdf') as pdf:
 f,a,b=page('What does vibration predict within this campaign?','13 blocks   /   passes 6–20   /   held-block ridge predictions   /   early features use passes 1–5')
 t=read('decomposition').query("split=='block'").set_index('model').loc[['base','nested','stylus']]
 idx=np.arange(3)
 a.bar(idx,t.bias2,color=navy,label='Block mean error²')
 a.bar(idx,t.within,bottom=t.bias2,color=teal,label='Within-block error variance')
 a.set_xticks(idx,['Settings\n+ time','Add early\nvibration','Add early\nroughness'])
 a.set_ylabel('Mean squared error (nm²)');a.legend(frameon=False,fontsize=9,loc='upper right');a.set_ylim(0,105)
 a.set_title('A    Error decomposition',loc='left',pad=12,weight='bold')
 for j,(x,y) in enumerate(zip(t.bias2,t.within)):
  for value,z in [(x,x/2),(y,x+y/2)]:a.text(j,z,f'{value:.1f}',ha='center',va='center',color='white',weight='bold',size=10)
 u=read('residual_test').query("split=='block' and scope=='core'").set_index('band').loc[['100-1000','1000-3000','3000-5000','5000-7000','7000-10000','5000-10000']]
 b.barh(np.arange(6),-u.gain,color=red)
 b.set_yticks(range(6),['0.1–1','1–3','3–5','5–7','7–10','5–10'])
 b.set_ylabel('Band (kHz)');b.invert_yaxis();b.set_xlabel('Excess error over zero (nm²)')
 b.set_title('B    Detrended pass deviations',loc='left',pad=12,weight='bold')
 f.text(.06,.046,'Vibration band selected inside training folds. Early roughness uses passes 2–5. Positive excess error means poorer prediction.',size=9.5)
 pdf.savefig(f);plt.close(f)
 f,a,b=page('How persistent are the vibration signatures?','Exploratory 1–3 kHz comparison   /   the later pass is matched to the closest early block average')
 t=read('specificity_scores').query("scope=='core' and features=='joint'").set_index('match').loc[['rpm','wheel','depth']]
 idx=np.arange(3)
 for i,(r,col) in enumerate([('accuracy',teal),('chance',navy)]):
  a.bar(idx+(i-.5)*.36,t[r]*100,.34,color=col,label=['Observed','Uniform guess'][i])
 a.set_xticks(idx,['Workpiece\nspeed','Wheel\nspeed','Depth']);a.set_ylim(0,114);a.legend(ncol=2,frameon=False,fontsize=9,loc='upper center')
 a.set_ylabel('Correct block (%)');a.set_title('A    Match one setting at a time',loc='left',weight='bold',pad=12)
 s=read('scores').query("split=='block' and clock=='time' and scope=='core'")
 for band,col,label in [('1000-3000',teal,'1–3 kHz'),('5000-10000',navy,'5–10 kHz')]:
  u=s[s.band==band].set_index('model')
  b.plot(range(1,6),u.loc[['k'+str(i) for i in range(1,6)]].mae,'o-',color=col,label=label)
 b.axhline(u.loc['base','mae'],color=red,ls='--',label='Settings + time')
 b.set_xticks(range(1,6));b.set_ylim(3.2,8);b.set_xlabel('Early passes averaged');b.set_ylabel('Held-block MAE (nm)')
 b.legend(frameon=False,ncol=3,fontsize=8,loc='lower center');b.set_title('B    Fixed test passes 6–20',loc='left',weight='bold',pad=12)
 f.text(.06,.05,'Panel A uses early examples from every block. Panel B excludes the test block during fitting. Fixed bands are exploratory.',size=9.5)
 pdf.savefig(f);plt.close(f)
