"""P2 mechanics plates from archived arrays. MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import numpy as np
from matplotlib.image import imread
from matplotlib.patches import Circle, Wedge, Polygon
from render import (FigureRenderer,FigureSpec,IFigureEvidence,ROOT,VENDOR,RUNS,REV,WIDTH,
                    Canvas,WHITE,BLUE,GOLD,PALETTE,STROKE,GREY,LINE,INK,check,digest,write,dot,key)
from overview import RAMP, DEEP

FOLDER=Path(__file__).resolve().parent
DYNAMIC='P2_dynamic_20261213T001213Z'
STATE='P2_state_20261212T235052Z'
MECH='P2_mechanics_20261212T230418Z'
CLOSURE='P2_closure_20261213T003217Z'
BRIDGE='P2_bridge_20261213T005500Z'
CORE=[1,2,3,4,5,6,10,11,12,13,14,15,16]
FAST=[3,4,6,10,13,16]
B,G=STROKE['blue'],STROKE['gold']
PLATES={
  '05':(77,{STATE:['ports.py','multiscale.md']},'Exploded, nominal geometry. Runout enlarged 3000 times.'),
  '12':(68,{STATE:['forces.csv','loads.npz','orders.csv']},'64 computed reactions, 30 µm, round and mixed. Relative second harmonics from orders.'),
  '18':(72,{DYNAMIC:['phase_summary.csv']},'Circular mean phase of X and Z relative to Y. No shaft registration.'),
  '21':(76,{STATE:['sections.npy','multiscale.md'],BRIDGE:['design.md']},'Earlier pilot. Site one retained profiles, block 3. First 400 sample centres in mm.'),
  '22':(76,{STATE:['field.npz','loads.npz'],DYNAMIC:['fine60_4096.csv','fine80_4096.csv']},'Plane-stress displacements in µm at true scale. Normalised force second harmonics.'),
  '23':(73,{MECH:['frequency.csv'],CLOSURE:['band_blocks.csv']},'Envelope peak medians and nominal rival peaks. Central-window block coherence.'),
  '24':(76,{BRIDGE:['changes.csv','change_blocks.csv']},'Early minus late = -1000 times archived signed change. Core at 2% advance.')
}

class Mechanics(IFigureEvidence):
    def __init__(self,n,scenes):
        self.n=n
        lock=json.loads((ROOT/'evidence/runs.lock.json').read_bytes())['runs']
        self.pins={}
        for folder,names in PLATES[n][1].items():
            base=RUNS/folder
            check(base/'manifest.json',lock[folder])
            hashes=json.loads((base/'manifest.json').read_bytes())['files']
            for name in names:
                self.pins[base/name]=hashes[name]
        self.scenes=scenes
        self.aux={}
        if n in ('05','18','21','22'):
            self.aux={p:digest(scenes/p) for p in ['anchors.json',f'f{n}.png']}

    def verify(self):
        for p,v in self.pins.items():check(p,v)
        for p,v in self.aux.items():check(self.scenes/p,v)

    def load(self):
        data={}
        for p in self.pins:
            if p.suffix=='.csv':
                with p.open(encoding='utf-8-sig') as f:data[p.stem]=list(csv.DictReader(f))
            if p.suffix=='.npz':
                with np.load(p) as z:
                    data[p.stem]={k:z[k] for k in z.files if p.stem!='loads' or k in ('c69','c84')}
            if p.suffix=='.npy':data[p.stem]=np.load(p)
        if self.aux:data['anchors']=json.loads((self.scenes/'anchors.json').read_bytes())[self.n]
        return data

    def provenance(self):
        return dict(purpose=PLATES[self.n][2],myvis=REV,
                    sources={p.relative_to(ROOT).as_posix():h for p,h in self.pins.items()},
                    blender=self.aux)

class Drawing(Canvas):
    def image(self,x,y,w,file,points):
        a=self.axes(x,y,w,.75*w)
        a.imshow(imread(file),extent=(0,1,0,1),aspect='auto',interpolation='none')
        a.set_axis_off()
        a.set(xlim=(0,1),ylim=(0,1))
        self.points=points
        return a

    def call(self,ax,name,x,y,title,ha='left'):
        p=self.points[name]
        ax.plot(*p,'o',mfc=WHITE,ms=2.8,mew=.5,mec=GREY,zorder=4)
        ax.annotate(title,p,(x,y),ha=ha,va='center',fontsize=6.4,
                    arrowprops=dict(arrowstyle='-',color=GREY,lw=.55,shrinkA=1.5,shrinkB=1),
                    bbox=dict(fc=WHITE,ec='none',pad=.75,alpha=.92),zorder=3)

class Atlas(FigureRenderer):
    def draw(self,fig,d):
        n=self.evidence.n
        c=Drawing(fig,self.spec.height_mm)
        fn=self.evidence.scenes/f'f{n}.png'
        getattr(self,'plate'+n)(c,d,fn)

    def plate05(self,c,d,file):
        a=c.image(0,5,86,file,d['anchors'])
        c.panel(a,'a',1,'Exploded view of the contact assembly')
        for i in '12':
            a.plot(*zip(d['anchors']['guide'+i], d['anchors']['ground'+i]),color=GREY,ls=(0,(3,3)),lw=.56)
        c.call(a,'ring',.065,.926,'Steel ring')
        c.call(a,'rollers',.015,.088,'Rollers')
        c.call(a,'rim',.78,.12,'CBN wheel','center')
        c.text(43,3,'Axial and radial separations enlarged','center')
        b=c.axes(89,9,75,60)
        c.panel(b,'b',89,'Radial contact model')
        b.set(xlim=(-1.65,1.85),ylim=(-1.4,1.4),aspect='equal')
        b.set_axis_off()
        b.add_patch(Wedge((0,0),1,0,360,width=6/107,ec=B,fc=BLUE,lw=.6))
        b.add_patch(Wedge((1+200/107,0),200/107,137,223,fc=PALETTE['gold_light'],ec=G,lw=.8))
        b.plot([-1.05,1.36],[0,0],color=LINE,lw=.6,ls=':')
        for phi in [103,118,144,160,-103,-118,-144,-160]:
            t=np.deg2rad(phi)
            u=np.array([np.cos(t),np.sin(t)])
            v=np.array([-u[1],u[0]])
            xy=np.outer([1,1.06,1.09,1.13,1.17,1.21,1.24,1.29],u)
            xy+=np.outer([0,0,.045,-.045,.045,-.045,0,0],v)
            b.plot(*xy.T,color=GREY,lw=.64)
            b.plot(*np.array([1.29*u-.07*v,1.29*u+.07*v]).T,color=GREY,lw=1)
            dot(b,*u,'o',WHITE,3)
        t=np.linspace(0,2*np.pi,401)
        r=1+.003*1000/107*(np.cos(t)+2*np.cos(2*t))
        b.plot(r*np.cos(t),r*np.sin(t),color=DEEP,lw=.8,ls='--')
        b.annotate('',(.97,0),(1.57,0),arrowprops=dict(arrowstyle='-|>',color=GREY,lw=.9))
        b.text(1.42,.16,'Tool, 0°',ha='center')
        b.text(0,.24,'214 mm OD',ha='center')
        b.text(0,-.32,'6 mm wall',ha='center')
        b.plot([0],[0],'+',color=GREY,ms=4,mew=.7)
        b.annotate('Runout',(.56,.84),(.95,1.15),arrowprops=dict(arrowstyle='-',lw=.55))
        c.text(126,3,'Dashed curve shows runout at 3,000×','center')

    def plate12(self,c,d,file):
        a=c.axes(12,15,64,42)
        b=c.axes(97,15,65,42)
        c.panel(a,'a',1,'Tool reaction at 30 µm approach')
        c.panel(b,'b',83,'Second harmonic relative to mean')
        for j,(k,title,col) in enumerate([('c69','Round',B),('c84','Mixed runout',DEEP)]):
            values=d['loads'][k][:,0]
            theta=np.arange(65)*360/64
            a.plot(theta,np.r_[values,values[0]],color=col,lw=1,ls=['--','-'][j],label=title)
        a.set(xlim=(0,360),xticks=[0,90,180,270,360],ylim=(38,40.5),yticks=[38,38.5,39,39.5,40,40.5],
              xlabel='Prescribed rotation (°)',ylabel='Tool reaction (N)')
        a.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,borderaxespad=0)
        symbols=[('Force','D',WHITE),('X','o',BLUE),('Y','^',GOLD),('Z','s',GREY)]
        for i,(k,(label,m,face)) in enumerate(zip(('a2','Xsecond','Ysecond','Zsecond'),symbols)):
            y=[float(r[k]) for r in d['orders']]
            b.plot(np.arange(len(y))+(i-1.5)*.145,y,ls='none',marker=m,mec=GREY,mew=.6,mfc=face,ms=4.2,label=label)
        b.set(xlim=(-.6,5.6),xticks=range(6),xticklabels=[r['block_id'] for r in d['orders']],
              xlabel='Block',ylabel='Amplitude / mean',ylim=(-.035,1),yticks=[0,.25,.5,.75,1])
        b.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=4,frameon=False,borderaxespad=0,
                 columnspacing=1,handletextpad=.1)

    def plate18(self,c,d,file):
        a=c.image(0,7,79,file,d['anchors'])
        c.panel(a,'a',1,'Possible path to the accelerometer')
        arc=np.array(d['anchors']['path'])
        a.plot(*arc.T,color=WHITE,lw=2.2)
        a.plot(*arc.T,color=G,lw=.95,ls='--')
        for k in (3,14,25,36,47,54):
            a.annotate('',arc[k+4],arc[k],arrowprops=dict(arrowstyle='-|>',lw=.7,fc=GOLD,ec=G,shrinkB=0,mutation_scale=10))
        a.annotate('',d['anchors']['sensor'],arc[-1],arrowprops=dict(arrowstyle='-|>',ls='--',color=WHITE,lw=1))
        c.call(a,'tip',.63,.08,'Contact','center')
        c.call(a,'sensor',.65,.93,'Sensor')
        c.call(a,'port',.115,.61,'Support')
        # Local frame at tool side, unrelated to acquisition labels.
        cen=np.array(d['anchors']['center'])
        rad=arc[0]-cen
        tan=(arc[1]-arc[0])/.035
        for vec,text in [(rad,'Radial'),(tan,'Tangential')]:
            a.annotate('',cen+.46*vec,cen,arrowprops=dict(arrowstyle='-|>',lw=.8,color=GREY))
            a.text(*(cen+.63*vec),text,fontsize=6,ha='center',va='center')
        b=c.axes(100,15,61,45)
        c.panel(b,'b',86,'Measured second-harmonic phase')
        b.axvline(0,color=LINE,ls='--',lw=.65)
        for j,(axis,m,fill) in enumerate([('X','o',BLUE),('Z','^',GOLD)]):
            rows={int(r['block']):float(r['angle_deg']) for r in d['phase_summary'] if r['axis']==axis}
            b.plot([rows[k] for k in FAST],np.arange(6)+.19*(2*j-1),
                   ls='none',marker=m,mec=GREY,mfc=fill,mew=.6,ms=5,label=axis+' relative to Y')
        b.set(xlim=(-14,3),ylim=(5.65,-.65),xticks=[-12,-8,-4,0],yticks=range(6),yticklabels=FAST,
              xlabel='Phase difference (°)',ylabel='Block')
        b.legend(loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False,ncol=2,borderaxespad=0,handletextpad=.15)
        c.text(40,3,'Dashed arrows show an assumed path','center')

    def plate21(self,c,d,file):
        a=c.image(0,16.3,61,file,d['anchors'])
        c.panel(a,'a',1,'Grain and transverse groove')
        c.call(a,'grain',.16,.95,'Abrasive edge')
        c.call(a,'cut',.04,.07,'Wake')
        a.annotate('Travel',(.96,.87),(.77,.68),fontsize=6.5,ha='center',
                   arrowprops=dict(arrowstyle='-|>',lw=.8,color=GREY))
        c.text(30.5,10,'Schematic contact','center')
        b=c.axes(63,17,31,42)
        c.panel(b,'b',63,'Interference')
        b.set(xlim=(-1,1),ylim=(-.3,1.8))
        b.set_axis_off()
        t=np.linspace(-.94,.94,220)
        cut=np.minimum(1,1.28*t*t+.38)
        tip=1.28*t*t+.10
        b.fill_between(t,-.12,cut,color=PALETTE['blue_light'])
        b.fill_between(t,cut,1,color=BLUE)
        b.fill_between(t,tip,cut,where=tip<cut,color=GOLD)
        b.plot(t,cut,color=B,lw=.83)
        b.plot(t,tip,color=GREY,lw=.8)
        b.axhline(1,color=GREY,lw=.6,ls='--')
        b.text(0,1.46,'Incoming surface',ha='center',fontsize=6)
        b.annotate('',(0,.1),(0,1),arrowprops=dict(arrowstyle='<->',color=GREY,lw=.7))
        b.text(.1,.64,'h',fontsize=7)
        c.text(78.6,11.5,'Blue   removal','center')
        c.text(78.6,7,'Gold   recovery','center')
        c.panel(b,'c',98,'Retained simulated profiles')
        for i,j in enumerate([1,5,20]):
            z=c.axes(111,47-17*i,51,13.4)
            z.plot((np.arange(400)+.5)*.002,d['sections'][i,0,:400]*1000,
                   lw=.52,color=[DEEP,B,G][i])
            z.set(ylim=(-.06,3.15),xlim=(0,.8),yticks=[0,1.5,3])
            z.tick_params(pad=1.5)
            if i==2:z.set(xticks=[0,.2,.4,.6,.8],xlabel='Transverse position (mm)')
            else:z.set_xticks([])
            if i==1:z.set_ylabel('Height (µm)')
            z.text(.98,1.025,'Pass '+str(j),ha='right',va='bottom',transform=z.transAxes,fontsize=6,
                   bbox=dict(fc=WHITE,ec='none',pad=.5))

    def plate22(self,c,d,file):
        a=c.image(0,18,49,file,d['anchors'])
        c.panel(a,'a',1,'Support geometry')
        c.call(a,'carrier',.03,.055,'Carrier')
        c.call(a,'tool',.93,.09,'Tool side','right')
        c.text(24.5,12,'Eight radial supports','center')
        c.text(24.5,7,'30 µm approach at 0°','center')
        b=c.axes(50,17.5,51,51)
        c.panel(b,'b',50,'Elastic displacement')
        q=d['field']
        if not np.allclose(q['load'],d['loads']['c84'][0]):raise ValueError('Unexpected field case')
        b.set(xlim=(-123,123),ylim=(-123,123),aspect='equal')
        b.set_axis_off()
        mag=1000*np.hypot(q['ux'],q['uy'])
        b.pcolormesh(q['x'],q['y'],mag,cmap=RAMP,shading='gouraud',vmin=0,vmax=22)
        for k,theta in enumerate(q['angle']):
            u=np.array([np.cos(theta),np.sin(theta)])
            b.annotate('',xy=107*u,xytext=121*u,
                       arrowprops=dict(arrowstyle='-|>',color=GREY,lw=.6,shrinkA=0,shrinkB=0))
        b.text(0,8,'In-plane magnitude',ha='center',fontsize=6)
        b.text(0,-10,'True section scale',ha='center',fontsize=6)
        z=c.axes(55,12.5,41,2.75)
        z.pcolormesh(np.linspace(0,22,129),[0,1],np.arange(128)[None,:],cmap=RAMP,
                     edgecolors='face',linewidth=.25)
        z.set(yticks=[],xticks=[0,5,10,15,20],xlabel='Displacement (µm)')
        z.tick_params(pad=1,length=1.8)
        e=c.axes(115,15,47,43)
        c.panel(e,'c',104,'Force modulation')
        for i,(name,field,marker,face,offset) in enumerate([
             ('Static','static','D',WHITE,-.75),('60 rpm','dynamic','o',BLUE,0),
             ('80 rpm','dynamic','^',GOLD,.75)]):
            rows=d['fine80_4096' if i==2 else 'fine60_4096']
            e.plot([float(r['depth'])+offset for r in rows],[float(r[field]) for r in rows],
                   marker=marker,mec=GREY,mfc=face,mew=.6,ms=4,lw=0,label=name)
        e.set(xlim=(16,54),xticks=[20,30,40,50],ylim=(0,.04),yticks=[0,.01,.02,.03,.04],
              xlabel='Approach (µm)',ylabel='Second harmonic / mean')
        e.legend(loc='lower center',bbox_to_anchor=(.48,1.055),frameon=False,ncol=3,
                 borderaxespad=0,handletextpad=.03,columnspacing=.25,fontsize=6)

    def plate23(self,c,d,file):
        a=c.axes(12,20,66,43)
        b=c.axes(96,20,66,43)
        c.panel(a,'a',1,'Envelope peak and candidate drives')
        c.panel(b,'b',84,'Coherence of simultaneous channels')
        obs=d['frequency']
        idx=sorted(CORE,key=lambda t:next(float(r['rpm']) for r in obs if int(r['block'])==t))
        for order,color,ls,label in [('1',GREY,'--','1×'),('2',DEEP,'-','2×'),('0',G,':','2 Hz')]:
            ys=[next(float(r['nominal']) for r in obs if r['order']==order and int(r['block'])==k) for k in idx]
            a.step(range(13),ys,where='mid',lw=.9,color=color,ls=ls,label=label)
        for i,(axis,m,face) in enumerate(zip('XYZ','o^s',[BLUE,GOLD,WHITE])):
            values=[next(float(r['median']) for r in obs if r['axis']==axis and int(r['block'])==k) for k in idx]
            a.plot(np.arange(13)+.19*(i-1),values,marker=m,ms=3.6,mew=.45,mec=GREY,mfc=face,ls='none',label=axis)
        a.set(xlim=(-.5,12.5),ylim=(0,3),xticks=range(13),xticklabels=idx,yticks=[0,1,2,3],
              ylabel='Peak frequency (Hz)',xlabel='Block in increasing speed order')
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.31),ncol=6,handlelength=1.6,handletextpad=.25,
                 columnspacing=.7,frameon=False)
        b.axhline(1,ls='--',lw=.7,color=GREY)
        for i,(pair,m,fill) in enumerate(zip(['XY','XZ','YZ'],'o^s',[BLUE,GOLD,WHITE])):
            dat=[{int(r['block']):float(r[pair]) for r in d['band_blocks'] if
                    r['band']==band and r['window2']=='center'} for band in ['lo','hi']]
            for j,block in enumerate(CORE):
                x=np.array([0,.72])+2*i+.022*(j-6)
                y=[p[block] for p in dat]
                b.plot(x,y,color=LINE,lw=.55,zorder=1)
                dot(b,x[0],y[0],'o',BLUE,3.4)
                dot(b,x[1],y[1],'^',GOLD,3.7)
        b.set(xticks=[.36,2.36,4.36],xticklabels=['XY','XZ','YZ'],xlim=(-.52,5.2),
              ylim=(0,1.035),yticks=[0,.25,.5,.75,1],ylabel='Magnitude squared coherence',
              xlabel='Axis pair')
        handles=[b.plot([],[],ls='none',marker=m,mfc=col,mec=GREY,mew=.6,ms=4,label=t)[0] for
                 m,col,t in [('o',BLUE,'5–7.5 kHz'),('^',GOLD,'7.5–10 kHz')]]
        b.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.31),ncol=2,
                 frameon=False,handletextpad=.3,columnspacing=1.2)

    def plate24(self,c,d,file):
        for j,first in enumerate(('1','2')):
            a=c.axes(13+82*j,21,67,44)
            c.panel(a,'ab'[j],1+82*j,f'Early passes {first}–5 versus passes 16–20')
            def keep(r):
                return r['scope']=='core' and r['first']==first and r['outcome']=='Ra' and r['advance']=='0.02'
            q=[r for r in d['change_blocks'] if keep(r)]
            med=next(r for r in d['changes'] if keep(r))
            a.axhline(0,ls='--',color=LINE,lw=.6)
            for i,r in enumerate(q):
                v=-1000*float(r['measured'])
                w=-1000*float(r['simulated'])
                a.plot([i-.12,i+.12],[v,w],color=LINE,lw=.7)
                dot(a,i-.12,v,'o',BLUE,4)
                dot(a,i+.12,w,'^',GOLD,4.3)
            a.set(xticks=range(len(q)),xticklabels=[r['block'] for r in q],xlabel='Block',
                  xlim=(-.5,12.5),yticks=[-20,0,20,40,60,80],ylim=(-27,81))
            a.set_ylabel('Roughness decrease (nm)')
            c.text(46+82*j,5,
                   'Medians     Measured  %.2f nm     Simulated  %.2f nm'%(
                       -1000*float(med['observed']),-1000*float(med['predicted'])),'center')
            for k,(m,fill,t) in enumerate([('o',BLUE,'Measured'),('^',GOLD,'Simulated')]):
                a.plot([],[],marker=m,ls='none',mec=GREY,mfc=fill,ms=4,mew=.6,label=t)
            a.legend(loc='upper left',ncol=1,frameon=False,handletextpad=.1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scenes',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('numbers',nargs='*')
    args=p.parse_args()
    out=args.out.resolve()
    if out.is_relative_to(ROOT):raise ValueError('External temporary output required')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('Unexpected MyVis version')
    (out/'receipts').mkdir(exist_ok=True,parents=True)
    for n in args.numbers or PLATES:
        print('Figure',n,flush=True)
        spec=FigureSpec('p2_f'+n,WIDTH,PLATES[n][0])
        result=Atlas(spec,Mechanics(n,args.scenes)).render(out/'images')
        result['outputs']['pdf']['path']='images/p2_f'+n+'.pdf'
        write(out/'receipts'/('f'+n+'.json'),result)

if __name__=='__main__':
    main()
