from pathlib import Path
import numpy as np,pandas as pd,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
D=Path(__file__).parent;O=Path(sys.argv[1]);O.mkdir(exist_ok=True)
read=lambda k:pd.read_csv(D/(k+'.csv'))
navy='#14344b';teal='#007c83';orange='#be5227'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlecolor':navy,'pdf.fonttype':42})
def page(title,sub):
 f,ax=plt.subplots(2,2,figsize=(11.7,8.3))
 f.subplots_adjust(left=.1,bottom=.1,top=.81,right=.96,wspace=.37,hspace=.52)
 f.text(.06,.94,title,color=navy,weight='bold',size=19)
 f.text(.06,.9,sub,size=10,color=navy)
 return f,ax.ravel()
with PdfPages(O/'simulation.pdf') as pdf:
 f,(a,b,c,e)=page('Ring compliance and unilateral contact','Cubic plane stress  /  214 mm outside diameter  /  assumed 6 mm wall and 15 mm width  /  simulated values only')
 data=np.load(D/'field.npz')
 x,y,u,v=[data[k] for k in ['x','y','ux','uy']]
 im=a.pcolormesh(x,y,np.hypot(u,v)*1000,shading='gouraud',rasterized=True,cmap='viridis')
 th=data['angle']
 a.scatter(114*np.cos(th[1:]),114*np.sin(th[1:]),color=teal,s=27)
 a.annotate('',xy=(107,0),xytext=(140,0),arrowprops=dict(arrowstyle='->',color=orange,lw=2))
 a.text(0,0,'8 support ports\n30 µm approach\nangle 0°',ha='center',va='center',fontsize=9)
 a.set(aspect='equal',title='A   Elastic displacement',xlim=(-125,145),ylim=(-125,125))
 a.axis('off');f.colorbar(im,ax=a,label='Magnitude (µm)',pad=.02)
 z=read('forces').query("mesh=='w6h1' and depth==30 and n==64 and preload==1")
 loads=np.load(D/'loads.npz')
 for row in z[z.stiffness==10000].itertuples():
  b.plot(np.arange(64)*360/64,loads[row.key][:,0],label={'round':'Round','one':'1×','two':'2×','mixed':'Mixed'}[row.shape])
 b.set(title='B   Prescribed shape perturbations',xlabel='Angle (°)',ylabel='Tool reaction (N)',xticks=[0,90,180,270,360],ylim=(37.8,41))
 b.legend(frameon=False,ncol=4,fontsize=8)
 for k,color in zip([1000,10000,100000],[teal,navy,orange]):
  q=z[(z.stiffness==k)&(z['shape']=='mixed')].iloc[0]
  r=loads[q.key][:,0]
  c.plot(np.arange(64)*360/64,100*(r/r.mean()-1),label=f'{k/1000:g} kN/mm',color=color)
 c.set(title='C   Support stiffness sensitivity',xlabel='Angle (°)',ylabel='Variation about mean (%)',xticks=[0,90,180,270,360],ylim=(-5,7))
 c.legend(frameon=False,fontsize=8,ncol=3)
 q=read('orders')
 for j,k in enumerate(['a2','Xsecond','Ysecond','Zsecond']):
  e.scatter(q.block_id,q[k],label=['Force','X','Y','Z'][j],marker=['s','o','^','x'][j])
 e.set(title='D   Relative 2× components',xticks=q.block_id,xlabel='Block · different physical observables',ylabel='Amplitude / mean',ylim=(0,1.3))
 e.legend(frameon=False,ncol=4,fontsize=8)
 pdf.savefig(f);plt.close(f)
 f,(a,b,c,e)=page('Surface evolution and predictive checks','13 blocks excluding 7–9  /  10 s assumed cut  /  Later-pass errors use a measured early baseline.')
 q=np.load(D/'sections.npy')
 for j,(k,color) in enumerate(zip([1,5,20],[orange,teal,navy])):
  a.plot((np.arange(400)+.5)*.002,1000*q[j,0,:400],color=color,label=f'Pass {k}',lw=.9)
 a.set(title='A   Retained local profile · block 3, seed 42',xlabel='Transverse position (mm)',ylabel='Height (µm)',ylim=(-.25,4))
 a.legend(frameon=False,ncol=3,fontsize=8)
 z=read('profile_summary')
 for k,col in zip(['retain','reset','infeed'],[teal,navy,orange]):b.plot(z.position,z[k],color=col,label=k)
 b.set(title='B   Simulated profile deviation',xlabel='Pass',ylabel='Mean absolute deviation (µm)',ylim=(0,.7),xticks=[1,5,10,15,20])
 b.legend(frameon=False,ncol=3)
 z=read('state_summary').query("scope=='core' and duration==10")
 for test,color,marker in [('block',teal,'o'),('rpm',orange,'s')]:
  r=z[z.test==test].iloc[0]
  c.scatter([r[k] for k in ['turns','ring','wheel','heat','heat_load','pass']],range(6),color=color,marker=marker,label='Hold '+test)
  q=read('micro_scores').query("scope=='core' and seconds==10 and density==2 and forcing=='mixed'")
  q=q[q.test==test]
  vals=[q[(q.fraction==v)&(q.boundary==s)].mae.item() for v,s in [(1,'retain'),(.5,'retain'),(.25,'retain'),(1,'reset'),(1,'infeed')]]
  e.scatter(vals,range(5),color=color,marker=marker,label='Hold '+test)
 c.set(yticks=range(6),yticklabels=['Linear turns','Ring decay','Wheel travel','Thermal','Load × thermal','Pass index'],title='C   History models',xlabel='Held-out change MAE (µm)',ylim=(-.5,6.6))
 e.set(yticks=range(5),yticklabels=['Retain 100%','Retain 50%','Retain 25%','Reset 100%','Infeed 100%'],title='D   Grain models · overlap fraction',xlabel='Held-out change MAE (µm)',ylim=(-.5,5.4))
 c.set_xticks([.0045,.005,.0055,.006])
 for ax in [c,e]:ax.legend(frameon=False,ncol=2,fontsize=9)
 pdf.savefig(f);plt.close(f)
