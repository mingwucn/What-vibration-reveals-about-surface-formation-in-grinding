from pathlib import Path
import matplotlib.pyplot as plt,numpy as np,pandas as pd,sys
D=Path(__file__).parent
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
b=pd.read_csv(D/'plot_pairs.csv')
d=pd.read_csv(D/'plot_mae.csv')
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(10,3.55),layout='constrained')
for ax,var,label in zip(axes,['wheel','rpm'],['a   Wheel speed','b   Workpiece speed']):
 ax.plot([-1,1],[-1,1],lw=.8,color='0.6')
 for name,col in [('shape','#145d85'),('detail','#c85420')]:
  a=b[(b.speed==var)&(b.kind==name)]
  ax.scatter(a.scaled,a.fixed,s=14,alpha=.7,color=col,label=name.capitalize())
 ax.set(xlim=(-1,1),ylim=(-1,1),xlabel='Speed-scaled correlation',ylabel='Fixed-frequency correlation')
 ax.set_title(label,loc='left',weight='bold',fontsize=10)
 ax.legend(frameon=False,loc='lower right')
ax=axes[2]
v=d[d.model=='xyz'].error.to_list()
h=[d[d.model=='base'].error.iloc[0]]+v
bars=ax.bar(range(5),h,color=['#818990','#145d85']+['#168075']*3)
ax.bar_label(bars,fmt='%.2f',padding=3)
ax.set(xticks=range(5),xticklabels=['Base','Raw','11','51','101'],ylabel='Held-block MAE (nm)',xlabel='Local median window (Hz)',ylim=(0,max(h)*1.18))
ax.set_title('c   Peak clipping',loc='left',weight='bold',fontsize=10)
fig.savefig(out/'lowband.pdf')
