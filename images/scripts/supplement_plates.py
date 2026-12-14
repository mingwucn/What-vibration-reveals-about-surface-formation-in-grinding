"""Supplementary graphics. MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.

Draw only retained display values. No model code is imported from an evidence run.
Usage: python -B images/scripts/supplement_plates.py NEW_EXTERNAL_DIRECTORY
"""
import argparse
from pathlib import Path
import json
import subprocess
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from render import (ROOT, VENDOR, REV, WIDTH, RUNS, PALETTE, STROKE, GREY, LINE,
                    WHITE, BLUE, GOLD, Canvas, Frozen, FigureSpec, FigureRenderer,
                    check, write, key, dot)

CONTROL = PALETTE['gold_light']
PINK, MINT = PALETTE['pink'], PALETTE['mint']
BLUE_S, GOLD_S = STROKE['blue'], STROKE['gold']
RAMP = LinearSegmentedColormap.from_list('level', [PALETTE['blue_light'], BLUE, BLUE_S])
COHORT = ('omit789', 'full')
BANDS = ['100-1000','1000-3000','3000-5000','5000-7000','7000-10000','5000-10000']
BLOCKS = [i for i in range(1,17) if i not in (7,8,9)]
# Source folders and manifest pins (EVD numbers).
PINS = {
    3: ('P2_full_20261212T223803Z_r2', 'fb7fdd864ea9a53eddd3d7a24b738e30e21549524e056e55b3514fda2860811a'),
    5: ('P2_mechanics_20261212T230418Z', '32dc5fbed17ca3935b9a4990cf33949362adc57dd2c39264e320fda1d752e952'),
    6: ('P2_history_20261212T233438Z', '9f23d05344cc98a3c257d428b61fd5e1d50dec4816641ab12d03ea5d46474453'),
    7: ('P2_state_20261212T235052Z', '4e320b18702aebeaaae5b8410681b8b610d8b2d1b3f1a4277d0dfef8c165d59a'),
    8: ('P2_dynamic_20261213T001213Z', 'f14a93854640c14427a3dc29d1c0040fb773ced3e623edb85d9c1ce3cfccb07a'),
    10: ('P2_closure_20261213T003217Z', 'd44712147b7768352eba590d104e4a37847d82b178d5ca37420bca5ee9a53d9b'),
    11: ('P2_source_20261213T004257Z', '2a9caa8f5355a55a855c5c1a26d1cdf29252c42786e36cb19831db9177655593'),
    12: ('P2_bridge_20261213T005500Z', 'f9aee0c1ad68494739fab3e8e4471a2cae2a3e85202eb18b6c7e09f3f0b1e660'),
    13: ('P2_mssp_20261213T010500Z', '35c3cf730fabf7f266f44d1f4329d68bb61c64fdf33e62804341be7c7d885afa'),
    14: ('P2_lowband_20261213T012500Z', 'bd13737240eda21e723aa10e3e490aef99bc6eb92217eb59f1221ce23f27871e'),
}


def get(rows, **kwargs):
    return [r for r in rows if all(r[k]==str(v) for k,v in kwargs.items())]


def one(rows, **kwargs):
    values = get(rows, **kwargs)
    if len(values)!=1:
        raise ValueError(f'Expected one retained observation for {kwargs}')
    return values[0]


def seq(rows, k):
    return np.array([float(r[k]) for r in rows])


def chrono(rows):
    return [int(r['block_id']) for r in sorted(get(rows,index=1),key=lambda r:float(r['global_rank']))]


class Inputs(Frozen):
    def __init__(self, refs, description):
        super().__init__({'inputs':[x for k,x in refs if k==15], 'description':description})
        for code, name in refs:
            if code==15:
                continue
            folder, pin = PINS[code]
            path = RUNS/folder/'manifest.json'
            check(path,pin)
            self.inputs[path.parent/(name+'.csv')] = json.loads(path.read_bytes())['files'][name+'.csv']


class Supplement(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig,self.spec.height_mm)
        self.paint(c,data)
        for ax in fig.axes:
            ax.tick_params(pad=2, length=2.1)


def cells(ax, values, maximum, fmt, minimum=0, marks=()):
    nr,nc = values.shape
    for (i,j),v in np.ndenumerate(values):
        color = WHITE if not np.isfinite(v) else RAMP((v-minimum)/(maximum-minimum))
        ax.add_patch(Rectangle((j-.482,i-.47),.964,.94,fc=color,ec='none'))
        selected = (i,j) in marks
        if selected:
            ax.add_patch(Rectangle((j-.46,i-.45),.92,.90,fc=GOLD,ec=GREY,lw=.8))
        ax.text(j,i,format(v,fmt) if np.isfinite(v) else '–',ha='center',va='center',
                fontsize=6.15,weight='bold' if selected else 'normal')
    ax.set(xlim=(-.5,nc-.5),ylim=(nr-.5,-.5))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(bottom=False,left=False)


class Linkage(Supplement):
    def paint(self,c,d):
        a,b = c.axes(1,10,75,34),c.axes(105,12,57,30)
        c.panel(a,'a',1,'Five conflicting assignments')
        c.panel(b,'b',80,'Adjusted slopes for block medians')
        a.set(xlim=(0,76),ylim=(-.55,5.3))
        a.set_axis_off()
        for x,label in zip([5,20,41,64],['Row','Finish (nm)','Printed','Archived']):
            a.text(x,4.95,label,ha='center',weight='bold',fontsize=6.5)
        for i,r in enumerate(d['disputed']):
            y=3.95-i
            for j,prefix in enumerate(['printed_','']):
                triple=' / '.join(str(int(float(r[prefix+k]))) for k in ('wheel','rpm','depth'))
                x=41+23*j
                a.add_patch(Rectangle((x-10,y-.45),20,.9,fc=[CONTROL,PALETTE['blue_light']][j]))
                a.text(x,y,triple,ha='center',va='center',fontsize=6.5)
            a.text(5,y,r['row'],ha='center',va='center',fontsize=6.5)
            a.text(20,y,f"{float(r['printed_ra'])*1000:.1f}",ha='center',va='center',fontsize=6.5)
        c.text(39,5,'Wheel (m/s) / workpiece (rpm) / depth (µm)','center')
        b.axvline(0,color=LINE,lw=.6)
        for j,(scope,mark,fill) in enumerate([('core','o',BLUE),('full','s',WHITE)]):
            for i,f in enumerate(('wheel','rpm','depth')):
                r = one(d['settings'],scope=scope,factor=f)
                lo,mid,hi = [float(r[k])*1000 for k in ('min_deleted','slope','max_deleted')]
                y = 2-i+.16-.32*j
                b.plot([lo,hi],[y,y],color=GREY,lw=.75)
                dot(b,mid,y,mark,fill,4.5)
        b.set(xlim=(-38,18),xticks=[-30,-20,-10,0,10],ylim=(-.43,2.45),yticks=[2,1,0],
              yticklabels=['Wheel speed','Workpiece speed','Depth'],xlabel='Slope (nm per SD)')
        for x,m,fill,t in [(110,'o',BLUE,'13 blocks'),(137,'s',WHITE,'16 blocks')]:
            c.text(x,46,t)
            b.plot((x-3-105)/57,34/30,marker=m,ms=4.6,mfc=fill,mec=GREY,mew=.65,
                   clip_on=False,transform=b.transAxes)


class Chronology(Supplement):
    def paint(self,c,d):
        a,b = c.axes(14,12,63,33),c.axes(96,12,66,33)
        c.panel(a,'a',1,'Intervals between successive recordings')
        c.panel(b,'b',82,'Change in roughness from early to late passes')
        blocks=chrono(d['clock'])
        for i,k in enumerate(blocks):
            t=get(d['clock'],block_id=k)[1:]
            r=one(d['trends'],block=k)
            a.plot([i]*len(t),seq(t,'step'),ls='none',marker='o',ms=2.2,mec=BLUE_S,
                   mfc=PALETTE['blue_light'],mew=.35)
            dot(a,i,float(r['typical_step']),'D',GOLD,3.3)
            b.bar(i,1000*float(r['change']),width=.69,fc=GOLD if k in (7,8,9) else BLUE,ec=GREY,lw=.5)
        for ax in (a,b):
            ax.set(xticks=range(16),xticklabels=blocks,xlim=(-.6,15.6),
                   xlabel='Block in recording order')
            ax.axvline(2.5,color=GREY,ls='--',lw=.6)
        a.set(ylabel='Interval (s)',ylim=(0,1350),yticks=[0,300,600,900,1200])
        b.set(ylabel='Late minus early (nm)',ylim=(-35,1),yticks=[-30,-20,-10,0])
        b.axhline(0,color=GREY,lw=.6)


class Errors(Supplement):
    def paint(self,c,d):
        for j,(scope,title) in enumerate(zip(COHORT,['Primary blocks','All blocks'])):
            a=c.axes(13+82*j,17,65,38)
            c.panel(a,'ab'[j],1+82*j,title)
            y=get(d['bias'],scope=scope,seed=42,model='D')
            ids=[r['block_id'] for r in y]
            a.axhline(0,color=GREY,lw=.55)
            for i,r in enumerate(y):
                b=r['block_id']
                e=1000*float(one(d['mae'],scope=scope,seed=42,block_id=b)['D'])
                bias=1000*float(r['bias'])
                a.plot([i-.15,i+.15],[bias,e],lw=.65,color=LINE)
                dot(a,i-.15,bias,'o',BLUE,4)
                dot(a,i+.15,e,'s',WHITE,3.4)
                if int(r['outside']):
                    a.axvspan(i-.48,i+.48,fc=CONTROL,ec='none',zorder=0)
                    a.text(i,(21 if not j else 198),r['outside'],ha='center',va='center',fontsize=6.2,weight='bold')
            a.set(xlim=(-.6,len(ids)-.4),xticks=range(len(ids)),xticklabels=ids,
                  ylabel='Error (nm)',xlabel='Held-out block',ylim=((-19,24) if not j else (-175,230)),
                  yticks=([-15,0,15] if not j else [-150,-75,0,75,150]))
        key(a,[('Signed bias','o',BLUE),('Mean absolute error','s',WHITE),
               ('Targets outside the training range','s',CONTROL)],3,.04)


class Attribution(Supplement):
    def paint(self,c,d):
        features = ['vY_0','vZ_5000','vX_0','vX_2000','vY_24000','vZ_24000',
                    'wheel','rpm','depth','speed','ratio','thickness']
        labels = ['Y  0–2 kHz','Z  5–10 kHz','X  0–2 kHz','X  2–5 kHz','Y  24–25.6 kHz','Z  24–25.6 kHz',
                  'Wheel speed','Workpiece speed','Depth','Surface speed','Speed ratio','Thickness proxy']
        for j,(scope,title) in enumerate(zip(COHORT,['Primary blocks','All blocks'])):
            x=25+82*j
            a=c.axes(x,8,54,58)
            c.panel(a,'ab'[j],1+82*j,title)
            z=np.full((12,6),np.nan)
            for i,feat in enumerate(features):
                for m,model in enumerate('DH'):
                    if i>=9 and model=='D':
                        continue
                    for n,seed in enumerate((42,43,44)):
                        rr=get(d['attribution'],scope=scope,model=model,seed=seed)
                        z[i,3*m+n]=1000*seq(rr,feat+'_absolute').mean()
                    avg=float(one(d['candidates'],scope=scope,feature=feat)[model])
                    if abs(z[i,3*m:3*m+3].mean()/1000-avg)>1e-9:
                        raise ValueError('Path contribution aggregation does not match retained values')
            cells(a,z,6 if j==0 else 32,'.2f')
            a.set(yticks=range(12),yticklabels=labels,xticks=range(6),xticklabels=[42,43,44]*2)
            a.axvline(2.5,lw=.8,color=WHITE)
            for ij in (5.5,8.5):a.axhline(ij,lw=.6,color=GREY)
            for k,t in enumerate(['Empirical','Hybrid']):c.text(x+13.5+27*k,69.5,t,'center')
            c.text(1+82*j,4.9,'Seed',weight='bold')


class Selection(Supplement):
    def paint(self,c,d):
        a=c.axes(20,13,142,34)
        q=np.zeros((6,13))
        marked=[]
        for j,b in enumerate(BLOCKS):
            common=dict(scope='core',clock='time',split='block')
            chosen=one(d['outer'],**common,block=b,model='nested')['band']
            for i,band in enumerate(BANDS):
                q[i,j]=float(one(d['inner'],**common,fold=float(b-1),band=band)['inner_mae'])
            marked.append((BANDS.index(chosen),j))
            if q[:,j].argmin()!=marked[-1][0]:
                raise ValueError('Training choice differs from archived band')
        cells(a,q,13,'.2f',4,marked)
        a.set(yticks=range(6),yticklabels=['0.1–1','1–3','3–5','5–7','7–10','5–10'],
              xticks=range(13),xticklabels=BLOCKS,xlabel='Outer test block',ylabel='Band (kHz)')
        c.text(20,51,'Training-fold mean absolute error (nm)',weight='bold')
        c.text(162,51,'Outlined cell marks the selected band','right')


class Clipping(Supplement):
    def paint(self,c,d):
        a,b=c.axes(13,13,64,37),c.axes(98,13,64,37)
        c.panel(a,'a',1,'Early band power removed')
        c.panel(b,'b',83,'Roughness error after capping')
        for j,w in enumerate((0,11,51,101)):
            r=get(d['errors'],width=w,model='xyz')
            x=100*np.array([float(one(r,id=f'{i}-06')['removed']) for i in BLOCKS])
            a.plot(np.full(len(x),j),x,marker='o',ms=3.8,mec=BLUE_S,mfc=BLUE,mew=.48,ls='none')
            dot(a,j,x.mean(),'D',GOLD,5)
            a.text(j,x.max()+1.7,f'{x.mean():.1f}',ha='center',fontsize=6.5)
            y=float(one(d['plot_mae'],width=w,model='xyz')['error'])
            dot(b,j,y,'o',BLUE,5)
            b.text(j,y+.0055,f'{y:.3f}',ha='center',fontsize=6.5)
        for ax in (a,b):
            ax.set(xticks=range(4),xticklabels=['None',11,51,101],xlim=(-.55,3.55),xlabel='Median window (bins)')
        a.set(ylim=(-1,25),yticks=[0,5,10,15,20],ylabel='Power removed (%)')
        b.set(ylim=(4.58,4.66),yticks=[4.58,4.60,4.62,4.64,4.66],ylabel='Mean absolute error (nm)')
        b.axhline(float(one(d['plot_mae'],width=0,model='xyz')['error']),ls='--',lw=.6,color=GREY,zorder=0)


class Forward(Supplement):
    def paint(self,c,d):
        a,b = c.axes(12,17,65,34),c.axes(96,17,65,34)
        c.panel(a,'a',1,'Forward evaluation after six training blocks')
        c.panel(b,'b',83,'Effect of adding early vibration')
        ids=[i for i in chrono(d['clock']) if i in BLOCKS][6:]
        for i,k in enumerate(ids):
            base,early=[float(one(d['outer'],scope='core',split='forward',clock='time',block=k,model=m)['mae'])
                        for m in ('base','nested')]
            a.plot([i-.13,i+.13],[base,early],color=LINE,lw=.85)
            dot(a,i-.13,base,'o',WHITE)
            dot(a,i+.13,early,'s',BLUE,4.1)
            v=base-early
            b.bar(i,v,width=.59,fc=BLUE if v>0 else GOLD,ec=GREY,lw=.56)
            b.text(i,v+(.96 if v>0 else -.96),f'{v:+.2f}',va='center',ha='center',fontsize=6.2)
        for ax in (a,b):
            ax.set(xlim=(-.52,6.52),xticks=range(7),xticklabels=ids,xlabel='Test block in recording order')
        a.set(ylim=(0,19),yticks=[0,5,10,15],ylabel='Mean absolute error (nm)')
        b.set(ylim=(-6,13),yticks=[-5,0,5,10],ylabel='Reduction in error (nm)')
        b.axhline(0,lw=.6,color=GREY)
        key(a,[('Progression only','o',WHITE),('Progression and early vibration','s',BLUE)],2,.04)


class History(Supplement):
    def paint(self,c,d):
        a,b = c.axes(14,17,63,37),c.axes(97,17,65,37)
        c.panel(a,'a',1,'Profile history in the pilot model')
        c.panel(b,'b',83,'Residual advance in the joint model')
        for name,mark,fill,edge in [('retain','o',BLUE,BLUE_S),('reset','s',WHITE,GREY),('infeed','^',GOLD,GOLD_S)]:
            a.plot(range(1,21),1000*seq(d['profile_summary'],name),color=edge,marker=mark,
                   ms=3.5,mec=edge,mfc=fill,mew=.52,lw=.71)
        a.set(xlim=(.5,20.5),xticks=[1,5,10,15,20],xlabel='Pass number',
              ylim=(160,570),yticks=[200,300,400,500],ylabel='Profile roughness (nm)')
        for j,first in enumerate((1,2)):
            q=get(d['changes'],scope='core',outcome='Ra',first=first)
            for i,advance in enumerate((.005,.01,.02,.04)):
                r=one(q,advance=advance)
                val=float(r['predicted'])*1000
                b.bar(i+(j-.5)*.33,val,width=.30,fc=(BLUE,CONTROL)[j],ec=GREY,lw=.55)
                dot(b,i+(j-.5)*.33,float(r['observed'])*1000,'D',GREY,3.1)
        b.set(xlim=(-.55,3.55),xticks=range(4),xticklabels=['0.5','1','2','4'],xlabel='Advance (% of depth)',
              ylim=(-80,8),yticks=[-80,-60,-40,-20,0],ylabel='Median roughness change (nm)')
        b.axhline(0,color=GREY,lw=.54)
        key(a,[('Retained','o',BLUE),('Reset','s',WHITE),('Continuing infeed','^',GOLD),
               ('Early 1–5','s',BLUE),('Early 2–5','s',CONTROL),('Observed','D',GREY)],6,.048)


class Symmetry(Supplement):
    def paint(self,c,d):
        for j,num in enumerate((3,10)):
            a=c.axes(12+53*j,17,39,38)
            c.panel(a,'ab'[j],1+53*j,f'Pass {num}-01, Y')
            q=get(d['profiles'],block=num)
            for k,color,style,m in [('first',BLUE_S,'-','o'),('last',GOLD_S,'-','^'),('even',GREY,'--',None)]:
                a.plot(seq(q,'angle'),seq(q,k),marker=m,color=color,ms=2.6,lw=.73,ls=style,
                       mfc=(BLUE if k=='first' else GOLD),mec=color,mew=.42)
            a.set(xlim=(0,360),xticks=[0,90,180,270,360],ylim=(0,3.3),yticks=[0,1,2,3],
                  xlabel='Nominal phase (°)',ylabel='Relative RMS')
        b=c.axes(120,17,42,38)
        c.panel(b,'c',107,'Error on later turns')
        rows=d['shape_scores']
        for i,r in enumerate(rows):
            y,w=float(r['even']),float(r['full'])
            b.plot([i-.12,i+.12],[y,w],lw=.75,color=LINE)
            dot(b,i-.12,y,'s',WHITE,4.3)
            dot(b,i+.12,w,'o',MINT,4.8)
        b.set(xlim=(-.5,5.5),xticks=range(6),xticklabels=[r['block'] for r in rows],
              ylim=(.32,.57),yticks=[.35,.40,.45,.50,.55],xlabel='Block',ylabel='Normalised RMSE')
        key(a,[('First half','o',BLUE),('Second half','^',GOLD),('Symmetric template','s',WHITE),
               ('Full template','o',MINT)],4,.047)


class Controls(Supplement):
    def paint(self,c,d):
        a,b = c.axes(13,17,63,35),c.axes(96,17,65,35)
        c.panel(a,'a',1,'Randomly rotated turns')
        c.panel(b,'b',83,'Complex second harmonic relative to Y')
        rows=get(d['null'],scope='core')
        vals=[1000*seq(get(rows,draw=i),'mae').mean() for i in range(99)]
        observed=float(one(d['scores'],scope='core',population='angular',model='orders')['mae'])*1000
        heights=a.hist(vals,bins=np.arange(8,12.51,.25),fc=BLUE,ec=WHITE,lw=.45)[0]
        a.axvline(observed,color=GREY,lw=1)
        a.text(observed-.15,max(heights)*1.13,f'{observed:.3f} nm',fontsize=6.4,
               ha='right',va='center',weight='bold')
        a.set(xlim=(8,12.5),ylim=(0,max(heights)*1.3),xticks=[8,9,10,11,12],
              xlabel='Mean absolute error (nm)',ylabel='Shifted controls (count)')
        for i,r in enumerate(get(d['cross_summary'],scope='core')):
            x,y=float(r['relative_error']),float(r['best_shifted'])
            b.plot([i-.09,i+.09],[x,y],lw=.85,color=LINE)
            dot(b,i-.09,x,'o',BLUE)
            dot(b,i+.09,y,'s',GOLD,4.1)
        b.set(xlim=(-.56,3.56),xticks=range(4),xticklabels=['X','Z','X','Z'],
              ylim=(0,1.43),yticks=[0,.4,.8,1.2],ylabel='Relative complex error')
        b.axvline(1.5,color=LINE,ls='--',lw=.55)
        c.text(113,10,'Held block','center')
        c.text(144,10,'Held speed','center')
        key(a,[('Same pass','o',BLUE),('Best incorrect pairing','s',GOLD)],2,.043)


class Resolution(Supplement):
    def paint(self,c,d):
        a,b = c.axes(15,16,61,38),c.axes(98,16,64,38)
        c.panel(a,'a',1,'Uniform pressure on the annulus')
        c.panel(b,'b',83,'Transient force at twice the rotation rate')
        mesh=get(d['mesh_verified'],wall=6)
        u=1000*float(mesh[0]['exact'])
        diff=1e9*(seq(mesh,'pressure')/seq(mesh,'exact')-1)
        a.plot(range(3),diff,marker='o',mfc=BLUE,mec=GREY,mew=.6,ms=5,color=BLUE_S,lw=.8)
        a.text(1.86,3.45,f'Analytical displacement\n{u:.6f} µm',ha='right',va='center',fontsize=6.6)
        a.set(xticks=range(3),xticklabels=[4,2,1],xlim=(-.22,2.22),ylim=(-.15,4.18),
              yticks=[0,1,2,3,4],xlabel='Maximum element size (mm)',ylabel='Relative displacement error × 10⁹')
        a.axhline(0,color=LINE,ls='--',lw=.54)
        for j,rpm in enumerate((60,80)):
            q=get(d['response'],rpm=rpm,depth=30,roundcase=False,h=1,kg=0.1,damping=0.03)
            for n in (2048,4096):
                q+=get(d[f'fine{rpm}_{n}'],depth=30)
            amp=[float(one(q,n=n)['dynamic']) for n in (128,256,512,2048,4096)]
            static=float(q[0]['static'])
            b.plot(np.array([7,8,9,11,12]),1e6*(np.array(amp)-static),marker=('o','s')[j],mfc=(BLUE,GOLD)[j],
                   mec=GREY,mew=.55,color=(BLUE_S,GOLD_S)[j],lw=.85,ms=4.5)
        b.set(xticks=[7,8,9,11,12],xticklabels=[128,256,512,2048,4096],xlim=(6.55,12.52),
              xlabel='Time steps per turn',ylabel='Amplitude difference × 10⁶')
        b.axhline(0,color=LINE,ls='--',lw=.54)
        key(a,[('60 rpm','o',BLUE),('80 rpm','s',GOLD)],2,.046)


class Coherence(Supplement):
    def paint(self,c,d):
        a,b = c.axes(15,13,60,40),c.axes(98,13,64,40)
        c.panel(a,'a',1,'Modelled support reactions')
        c.panel(b,'b',83,'Measured fixture vibration')
        for i,eta in enumerate((.01,.02,.04)):
            series=[]
            for band in ('lo','hi'):
                q=dict(mass=0.1,index=16,eta=eta,ratio=1.0,band=band)
                vals=[float(one(d['fixture'],h=2,spacing=step,**q)['cos_sum']) for step in (50,25)]
                vals.append(float(one(d['refined'],**q)['cos_sum']))
                series.append(np.array(vals))
            a.plot(np.arange(3)+.12*(i-1),series[1]-series[0],marker='os^'[i],mfc=[BLUE,GOLD,WHITE][i],mew=.55,
                   ms=4.6,lw=.7,ls=['-','--',':'][i],mec=GREY,color=[BLUE_S,GOLD_S,GREY][i])
        a.set(xticks=range(3),xticklabels=['50','25','12.5'],xlim=(-.38,2.38),
              ylabel='Upper minus lower coherence',xlabel='Frequency spacing (Hz)')
        for i,pair in enumerate(('XY','XZ','YZ')):
            for j,window in enumerate(('center','short','edge')):
                r=one(d['contrasts'],scope='core',feature=pair,window=window,upper='hi')
                x=i+(j-1)*.23
                b.plot([x,x],[float(r['minimum']),float(r['maximum'])],color=LINE,lw=.9)
                dot(b,x,float(r['mean']),'os^'[j],[BLUE,GOLD,WHITE][j],4.6)
        b.set(xticks=[0,1,2],xticklabels=['X–Y','X–Z','Y–Z'],xlim=(-.52,2.52),
              xlabel='Channel pair',ylabel='Upper minus lower coherence')
        for ax,x0,labels in [(a,.14,['0.01','0.02','0.04']),(b,.08,['8 s','1 s','Edges'])]:
            for i,t in enumerate(labels):
                x=x0+i*.30
                ax.plot(x,1.12,marker='os^'[i],mfc=[BLUE,GOLD,WHITE][i],mec=GREY,mew=.6,ms=4.3,
                        transform=ax.transAxes,clip_on=False)
                ax.text(x+.04,1.12,t,fontsize=6,va='center',transform=ax.transAxes)


GRAPHICS = [
    (Linkage, 55, [(11,'disputed'),(15,'settings')], 'Printed assignments and adjusted slopes, µm to nm.'),
    (Chronology, 54, [(6,'clock'),(6,'trends')], 'Acquisition order, step in seconds, change in nm.'),
    (Errors, 63, [(3,'bias'),(3,'mae')], 'Empirical forest D, seed 42, signed and absolute errors in nm.'),
    (Attribution, 79, [(3,'attribution'),(3,'candidates')], 'Equal-block mean absolute forest path increments in nm by seed.'),
    (Selection, 55, [(13,'inner'),(13,'outer')], 'Core block holdout, elapsed timing. Inner MAE in nm.'),
    (Clipping, 59, [(14,'plot_mae'),(14,'errors')], 'Early power removed in percent and fixed-band error in nm.'),
    (Forward, 60, [(6,'clock'),(13,'outer')], 'Forward evaluation in the core cohort with elapsed time. MAE in nm.'),
    (History, 63, [(7,'profile_summary'),(12,'changes')], 'Pilot profile means and later sweep of residual advance. Medians in nm.'),
    (Symmetry, 64, [(6,'profiles'),(6,'shape_scores')], 'Profiles normalised to first half, errors normalised to later turns.'),
    (Controls, 61, [(5,'null'),(5,'scores'),(8,'cross_summary')], 'Six eligible blocks, 99 independent control draws and incorrect pairing errors.'),
    (Resolution, 63, [(7,'mesh_verified'),(8,'response')]+[(8,f'fine{rpm}_{n}') for rpm in (60,80) for n in (2048,4096)],
     'Analytical displacement comparison and dynamic minus static relative second harmonic.'),
    (Coherence, 67, [(10,'fixture'),(10,'refined'),(10,'contrasts')], 'Cosine-sum projected support coherence and measured upper minus lower contrasts.'),
]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('figures',nargs='*',type=int)
    args=parser.parse_args()
    out=args.destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error('Choose a new destination outside the manuscript repository')
    if REV!='17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880':
        raise ValueError('Unexpected profile pin')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('Unexpected MyVis revision')
    if subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain','--untracked-files=no']):
        raise ValueError('Modified MyVis checkout')
    (out/'receipts').mkdir(parents=True)
    for n in args.figures or range(1,len(GRAPHICS)+1):
        renderer,height,files,description=GRAPHICS[n-1]
        stem=f'p2_sf{n:02d}'
        print(stem,flush=True)
        receipt=renderer(FigureSpec(stem,WIDTH,height),Inputs(files,description)).render(out/'images')
        receipt['outputs']['pdf']['path']=f'images/{stem}.pdf'
        receipt['myvis_revision']=REV
        write(out/'receipts'/(stem+'.json'),receipt)


if __name__=='__main__':
    main()
