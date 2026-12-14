"""Display frozen P2 observations, predictions and contrasts in the manuscript.

MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880 at 164.6 mm.
Run python -B images/scripts/prediction_plates.py FRESH_EXTERNAL_DIRECTORY.
No learner or signal-processing code is executed.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Rectangle, Polygon, Wedge

from render import (ROOT, VENDOR, REV, RUNS, WIDTH, PALETTE, STROKE, BLUE, GOLD,
                    WHITE, GREY, LINE, INK, Frozen, Canvas, FigureRenderer,
                    FigureSpec, PublicationPlotter, write, check, digest, dot)

PINS = {
    3: ('P2_full_20261212T223803Z_r2', 'fb7fdd864ea9a53eddd3d7a24b738e30e21549524e056e55b3514fda2860811a'),
    5: ('P2_mechanics_20261212T230418Z', '32dc5fbed17ca3935b9a4990cf33949362adc57dd2c39264e320fda1d752e952'),
    6: ('P2_history_20261212T233438Z', '9f23d05344cc98a3c257d428b61fd5e1d50dec4816641ab12d03ea5d46474453'),
    11: ('P2_source_20261213T004257Z', '2a9caa8f5355a55a855c5c1a26d1cdf29252c42786e36cb19831db9177655593'),
    13: ('P2_mssp_20261213T010500Z', '35c3cf730fabf7f266f44d1f4329d68bb61c64fdf33e62804341be7c7d885afa'),
}
DISPUTED = (7, 8, 9)
CORE = tuple(i for i in range(1,17) if i not in DISPUTED)
PALE, CREAM = PALETTE['blue_light'], PALETTE['gold_light']
B, G = STROKE['blue'], STROKE['gold']
DARK = tuple(.49 * np.asarray(to_rgb(B)))
RAMP = LinearSegmentedColormap.from_list('amplitude', [PALE, BLUE, B, DARK])
SEEDS = ('42','43','44')
SYMBOL = [('o', BLUE),('^', GOLD),('s', WHITE)]
BANDS = ['100-1000','1000-3000','3000-5000','5000-7000','7000-10000','5000-10000']
BAND_LABELS = ['0.1–1','1–3','3–5','5–7','7–10','5–10']


def subset(rows, **filters):
    return [r for r in rows if all(r[k]==str(v) for k,v in filters.items())]


def one(rows, **filters):
    found = subset(rows, **filters)
    if len(found)!=1:
        raise ValueError(f'Expected one retained row, got {len(found)} for {filters}')
    return found[0]


def val(rows, field, **filters):
    return float(one(rows, **filters)[field])


class Archive(Frozen):
    """Pin the upstream manifests and the journal-neutral extracts separately."""
    def __init__(self, source, meaning):
        super().__init__({'inputs':source.get(15,'').split(),
                          'myvis_revision':REV, 'encoding':meaning, 'manifests':{}})
        for number, stems in source.items():
            if number==15:
                continue
            run, sha = PINS[number]
            pin = RUNS/run/'manifest.json'
            check(pin,sha)
            self.spec['manifests'][run] = sha
            hashes = json.loads(pin.read_bytes())['files']
            for key in stems.split():
                self.inputs[pin.parent/(key+'.csv')] = hashes[key+'.csv']
        self.spec['inputs'] = [p.name for p in self.inputs]
        if len(set(self.spec['inputs'])) != len(self.inputs):
            raise ValueError('Ambiguous display input')


class Sheet(Canvas):
    """Millimetres from lower left. All typography stays editable in the PDF."""
    def __init__(self, fig, height):
        super().__init__(fig,height)
        self.base = self.axes(0,0,WIDTH,height)
        self.base.set(xlim=(0,WIDTH), ylim=(0,height))
        self.base.set_axis_off()

    def head(self, x, letter, title, y=None):
        yy = self.h-3 if y is None else y
        PublicationPlotter.add_panel_label(self.base, letter, x=x/WIDTH, y=yy/self.h,
                                           transform=self.fig.transFigure, ha='left',va='center')
        self.note(x+4.6,yy,title,7,bold=True)

    def note(self,x,y,text,size=6.4,ha='left',bold=False,**kw):
        self.fig.text(x/WIDTH,y/self.h,text,fontsize=size,ha=ha,va='center',
                      weight='bold' if bold else 'normal',**kw)

    def key(self,x,y,label,marker,fill,ms=4.6):
        dot(self.base,x,y,marker,fill,ms)
        self.note(x+2.45,y,label,6.1)

    def box(self,x,y,w,h,fill,edge='none',lw=.45):
        self.base.add_patch(Rectangle((x,y),w,h,fc=fill,ec=edge,lw=lw))

    def line(self,points,color=GREY,lw=.6,**kw):
        self.base.plot(*zip(*points),lw=lw,color=color,**kw)

    def gradient(self,x,y,w,ticks,height=2.15):
        for k in range(120):
            self.box(x+k*w/120,y,w/120+.02,height,RAMP(k/119))
        for pos,title in ticks:
            self.line([(x+w*pos,y),(x+w*pos,y-.7)],GREY,.42)
            self.note(x+pos*w,y-2.5,title,5.8,'center')

    def axis(self,x,y,w,h,pad=2.5):
        a=self.axes(x,y,w,h)
        a.tick_params(length=2.2,pad=pad)
        return a


class Passes(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Roughness across 16 blocks')
        s.head(102,'b','Early and late means in the 13 primary blocks')
        s.box(60,78,3,2,CREAM,G)
        s.note(64.5,79,'Disputed pairing',6.1)
        if {int(r['row']) for r in d['disputed']}!=set(range(158,163)):
            raise ValueError('Check historical pairings')
        for i in range(16):
            block=i+1
            x,y=11+23.65*(i%4),10.4+17.3*(3-i//4)
            a=s.axis(x,y,16.6,11.15,pad=1.3)
            a.tick_params(labelsize=5.6,length=1.45)
            marked=block in DISPUTED
            if marked:
                a.set_facecolor(CREAM)
            rows=subset(d['passes'],block_id=block)
            if [r['pass_key'] for r in rows]!=[f'{block}-{k:02d}' for k in range(1,21)]:
                raise ValueError('Wrong pass order')
            v=[1000*float(r['measured_ra_um']) if r['measured_ra_um'] else np.nan for r in rows]
            lo={7:330,8:210}.get(block,65)
            a.plot(range(1,21),v,color=GREY if marked else DARK,lw=.76,
                   marker='s' if marked else 'o',ms=1.5,mec='none',mfc=G if marked else B)
            a.set(xlim=(.25,20.75),ylim=(lo,lo+60),yticks=[lo,lo+60],xticks=[1,10,20])
            if i<12:
                a.tick_params(labelbottom=False)
            s.note(x+8.3,y+13.45,f'Block {block}',6.1,'center',True)
            if block==1:
                a.plot(1,65,'x',ms=3.85,mew=.75,color=INK,clip_on=False,zorder=5)
        s.note(1.95,42,'Roughness (nm)',6.6,'center',rotation=90)
        s.note(55,2.4,'Pass number',6.6,'center')
        s.key(109,72.7,'Passes 1–5','o',WHITE)
        s.key(135,72.7,'Passes 16–20','s',BLUE)
        a=s.axis(111.5,16.4,49.5,52)
        for i,k in enumerate(CORE):
            r=one(d['trends'],block=k)
            e,l=(1000*float(r[z]) for z in ('early','late'))
            a.plot([l,e],[i,i],lw=1,color=B)
            dot(a,e,i,'o',WHITE,4.55)
            dot(a,l,i,'s',BLUE,4.25)
        a.set(xlim=(65,115),xticks=range(70,111,10),ylim=(12.7,-.7),
              yticks=range(13),yticklabels=CORE)
        s.note(103,42,'Block',6.5,'center',rotation=90)
        s.note(136,8.5,'Mean roughness (nm)',6.6,'center')
        delta=np.median([-1000*float(r['change']) for r in d['trends'] if int(r['block']) in CORE])
        s.note(136,2.5,f'Median decrease   {delta:.2f} nm',6.6,'center',True)


class Prediction(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Empirical forest')
        s.head(49,'b','Test error by block')
        keys=[('B0','Median','o',WHITE),('B1','Settings','^',GOLD),
              ('D','Empirical','s',BLUE),('H','Kinematic','D',PALETTE['mint'])]
        for x,(_,name,m,f) in zip((86,103.5,123,144),keys):
            s.key(x,79,name,m,f)
        for i,(scope,count,high,maximum,blocks) in enumerate([
                ('omit789',259,130,25,CORE),('full',319,400,300,range(1,17))]):
            y=46.3-35.6*i
            p=s.axis(13.5,y,25,25,pad=1.7)
            e=s.axis(57.5,y,104.8,25,pad=1.7)
            ticks=[60,90,120] if i==0 else [0,200,400]
            low=60 if i==0 else 0
            p.plot([low,high],[low,high],ls='--',lw=.7,color=GREY)
            rows=subset(d['predictions'],scope=scope,model='D',seed=42)
            if len(rows)!=count:
                raise ValueError('Unexpected parity cohort')
            scores=subset(d['mae'],scope=scope,seed=42)
            worst=max(scores,key=lambda r:float(r['D']))
            worst_id=int(worst['block_id'])
            for marked in (False,True):
                rr=[r for r in rows if (int(r['block_id'])==worst_id)==marked]
                p.plot([1000*float(r['measured_ra_um']) for r in rr],
                       [1000*float(r['prediction']) for r in rr],ls='none',marker='s' if marked else 'o',
                       ms=2.6 if marked else 2.2,mec=G if marked else DARK,mfc=GOLD if marked else BLUE,
                       mew=.38,alpha=.9 if marked else .72)
            p.set(xlim=(low,high),ylim=(low,high),xticks=ticks,yticks=ticks)
            for j,k in enumerate(blocks):
                row=one(scores,block_id=k)
                if k==worst_id:
                    e.axvspan(j-.48,j+.48,fc=CREAM,ec='none',zorder=0)
                v=[1000*float(row[q[0]]) for q in keys]
                e.plot([j,j],[min(v),max(v)],lw=.6,color=LINE)
                for m,((_,_,symbol,fill),vv) in enumerate(zip(keys,v)):
                    dot(e,j+(m-1.5)*.185,vv,symbol,fill,3.75 if m!=3 else 3.45)
            e.set(xlim=(-.65,len(blocks)-.35),xticks=range(len(blocks)),xticklabels=blocks,
                  ylim=(-maximum*.035,maximum),yticks=([0,5,10,15,20,25] if i==0 else [0,100,200,300]))
            s.note(25.5,y+3+25,f'{len(blocks)} blocks, {count} pairs',6.15,'center',True)
            s.note(57.5,y+3+25,f'Largest empirical MAE   Block {worst_id}, {1000*float(worst["D"]):.2f} nm',
                   6.15,bold=True)
            s.note(2.1,y+12.5,'Predicted (nm)',6.3,'center',rotation=90)
            s.note(46.5,y+12.5,'MAE (nm)',6.3,'center',rotation=90)
        s.note(26,2.45,'Measured roughness (nm)',6.4,'center')
        s.note(110,2.45,'Held-out block',6.4,'center')


class PathMaps(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        norm=lambda v:np.log(v/.05)/np.log(30/.05)
        edges=[0,2000,5000,10000,16000,24000]
        labels=['0–2','2–5','5–10','10–16','16–24','24–25.6']
        for i,(scope,name) in enumerate([('omit789','Primary cohort, 13 blocks'),('full','Full cohort, 16 blocks')]):
            off=82.4*i
            x=off+7.3
            s.head(off+1,'ab'[i],name)
            for j,axis in enumerate('XYZ'):
                y=35.6-7.8*j
                s.note(off+3.3,y,axis,6.7,'center',True)
                for k,edge in enumerate(edges):
                    key=f'v{axis}_{edge}'
                    v=1000*val(d['candidates'],'D',feature=key,scope=scope)
                    src=subset(d['attribution'],scope=scope,model='D')
                    if not np.isclose(v,1000*np.mean([float(r[key+'_absolute']) for r in src])):
                        raise ValueError('Contribution definition changed')
                    z=x+12.1*k
                    if not 0<=norm(v)<=1:
                        raise ValueError('Contribution outside shared scale')
                    s.box(z,y-3.7,11.8,7.4,RAMP(norm(v)))
                    if k==5 and axis=='Y':
                        s.box(z+.3,y-3.4,11.2,6.8,'none',INK,1.15)
                        s.box(z+.3,y-3.4,11.2,6.8,'none',WHITE,.48)
                    s.note(z+5.9,y,f'{v:.2f}',6.4,'center',k==5 and axis=='Y',
                           color=WHITE if norm(v)>.61 else INK)
                    if j==0:
                        s.note(z+5.9,42.4,labels[k],6.1,'center')
            s.line([(x+36.15,15.1),(x+36.15,44.5)],INK,.8,ls='--')
        s.note(43.4,12.75,'Forest band (kHz)',6.5,'center')
        s.note(125.8,12.75,'Forest band (kHz)',6.5,'center')
        s.note(27,6.6,'Mean absolute contribution (nm)',6.3)
        s.gradient(65,5.5,72,[(norm(v),f'{v:g}') for v in (.05,.1,.25,.5,1,2,5,10,30)])


class Matched(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Retrieving the source block')
        s.head(86,'b','Exchanging early vibration between blocks')
        s.key(26,41.8,'Uniform chance','o',WHITE)
        s.key(51,41.8,'Retrieved','s',BLUE)
        s.key(108,41.8,'Own signal','s',BLUE)
        s.key(133,41.8,'Exchanged signal','^',GOLD)
        a=s.axis(24,10.3,54.5,27.7)
        b=s.axis(88.6,10.3,59.8,27.7)
        matching=['rpm','wheel','depth']
        for j,k in enumerate(matching):
            r=one(d['matching'],match=k)
            for ax,fields,scale,markers,colors in [
                    (a,('chance','accuracy'),100,'os',(WHITE,BLUE)),
                    (b,('own','swapped'),1,'s^',(BLUE,GOLD))]:
                vals=[float(r[v])*scale for v in fields]
                ax.plot(vals,[j,j],color=B,lw=.88)
                for i,(v,m,face) in enumerate(zip(vals,markers,colors)):
                    dot(ax,v,j,m,face,5.2)
                    txt=f'{v:.1f}' if scale==100 else f'{v:.2f}'
                    ax.text(v+(-1 if i==0 else 1)*(6.8 if scale==100 else 1.07),j,txt,
                            fontsize=6.2,va='center',ha='center')
            s.note(162,10.3+27.7*(2.5-j)/3,f"{r['wins']}/{r['blocks']}",6.2,'right')
        s.note(163,37.5,'Wins',5.8,'right',True)
        a.set(yticks=range(3),yticklabels=['Workpiece speed','Wheel speed','Depth of cut'],
              ylim=(2.5,-.5),xlim=(0,100),xticks=range(0,101,20))
        b.set(yticks=[],ylim=(2.5,-.5),xlim=(0,15),xticks=range(0,16,3))
        s.note(51,2.3,'Correct assignments (%)',6.5,'center')
        s.note(118,2.3,'Mean absolute error (nm)',6.5,'center')


class Associations(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Signed contributions to the empirical forest')
        s.head(81,'b','Within-block association with roughness')
        # A segment spans the actual occupied training-bin boundaries for one
        # held-out block. No common quantiles or interpolation across folds.
        for j,(feature,name,lim,xticks,yticks,mult) in enumerate([
                ('vZ_5000','Z, 5–10 kHz',.45,[0,.1,.2,.3,.4],[-6,-3,0,3,6],1),
                ('vY_24000','Y, 24–25.6 kHz',20,[.1,1,10],[-.2,0,.2,.4],1000)]):
            x=12.8+j*36.9
            a=s.axis(x,17.3,27.7,32.3)
            s.note(x+13.85,54.5,name,6.4,'center',True)
            rows=subset(d['effects'],scope='omit789',seed=42,model='D',feature=feature)
            a.axhline(0,color=LINE,lw=.6)
            for r in rows:
                y=1000*float(r['mean_contribution'])
                lo,hi=[mult*float(r[k]) for k in ('low','high')]
                a.plot([lo,hi],[y,y],lw=.66,color=(B,G)[j],alpha=.67)
                a.plot(np.sqrt(lo*hi) if j else (lo+hi)/2,y,marker=('o','^')[j],ms=2.9,mfc=(BLUE,GOLD)[j],
                       mec=GREY,mew=.45,ls='none')
            if j:
                a.set_xscale('log')
                a.minorticks_off()
            a.set(xlim=((.06,lim) if j else (0,lim)),ylim=((-6.5,6.5) if j==0 else (-.22,.42)),
                  xticks=xticks,yticks=yticks)
            if j:
                a.set_xticklabels(['0.1','1','10'])
            s.note(x+13.85,9.1,'Band RMS' if j==0 else 'Band RMS (×1,000)',6.35,'center')
        s.note(2,33.45,'Mean contribution (nm)',6.4,'center',rotation=90)
        s.note(43.5,3.3,'Recorded units, logarithmic scale for Y RMS',6,'center',color=GREY)
        a=s.axis(93.6,17.3,68.7,32.3)
        a.axhline(0,color=LINE,lw=.6)
        s.key(95,54.5,'Z, raw','o',BLUE)
        s.key(115.6,54.5,'Z, adjusted','s',WHITE)
        s.key(142.5,54.5,'Y, raw','^',GOLD)
        for i,k in enumerate(CORE):
            z=val(d['index_sensitivity'],'rho',block=k)
            z_adj=val(d['harmonic_check'],'adjusted_rho',source='band',model='twice',block=k)
            y=val(d['observations'],'rho',block=k,feature='vY_24000')
            a.plot([i-.21,i],[z,z_adj],color=B,lw=.78)
            dot(a,i-.21,z,'o',BLUE,4.2)
            dot(a,i,z_adj,'s',WHITE,4)
            dot(a,i+.24,y,'^',GOLD,4.2)
        a.set(yticks=[-1,-.5,0,.5,1],ylim=(-1,1),xlim=(-.65,12.65),
              xticks=range(13),xticklabels=CORE)
        s.note(82.7,33.45,'Rank correlation',6.4,'center',rotation=90)
        s.note(127.8,9.1,'Block',6.35,'center')
        s.note(127.8,3.3,'Adjustment removes the linear trend in pass position',6,'center',color=GREY)


class Removed(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Removing a sensor family')
        s.head(82.3,'b','Removing vibration bands')
        for x,seed,(m,fill) in zip((121,135.5,150),SEEDS,SYMBOL):
            s.key(x,65,'Seed '+seed,m,fill,4)
        # Separate axes show the different magnitudes without hiding changes
        # of sign close to zero. Points retain the three seed identities.
        for i,(scope,name) in enumerate([('omit789','13 blocks'),('full','16 blocks')]):
            y=37.5-i*27.6
            for j,(models,labels) in enumerate([(('noV','noAE'),['Vibration','Acoustic emission']),
                                                (('low','drop'),['All ≥10 kHz','Z, 5–10 kHz'])]):
                x=24.2+79.6*j
                a=s.axis(x,y,57.4,18.5)
                s.note(x+28.7,y+21.57,name,6.35,'center',True)
                a.axvline(0,color=GREY,lw=.7,ls='--')
                for k,model in enumerate(models):
                    for l,(seed,(m,fill)) in enumerate(zip(SEEDS,SYMBOL)):
                        if model=='drop':
                            rows=subset(d['drop_mae'],scope=scope,seed=seed)
                            v=1000*np.mean([float(r['delta']) for r in rows])
                        else:
                            v=1000*val(d['summary'],'D_delta',model=model,scope=scope,seed=seed)
                        ordinate=k+.25*(l-1)
                        a.plot([0,v],[ordinate,ordinate],lw=.7,color=B)
                        dot(a,v,ordinate,m,fill,4.25)
                lim,ticks=[
                    ((-.26,1.14),[-.2,0,.2,.4,.6,.8,1]),((-.04,.4),[0,.1,.2,.3,.4]),
                    ((-4.5,52),[0,10,20,30,40,50]),((-1.5,13.5),[0,3,6,9,12])
                ][i*2+j]
                a.set(yticks=[0,1],yticklabels=labels,ylim=(1.52,-.52),xlim=lim,xticks=ticks)
        s.note(82.3,2.2,'Change in mean absolute error after refitting (nm)',6.6,'center')


class Direction(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        for i,(band,heading) in enumerate([('1000-3000','Fixed 1–3 kHz'),('5000-10000','Fixed 5–10 kHz')]):
            x=23+82*i
            a=s.axis(x,13.8,56.6,37)
            s.head(x-22,'ab'[i],heading)
            for j,model in enumerate(['base','level','balance','k5']):
                for k,split in enumerate(['block','rpm']):
                    y=j+(k-.5)*.372
                    v=val(d['scores'],'mae',scope='core',clock='time',model=model,band=band,split=split)
                    if split=='block' and not np.isclose(v,val(d['direction'],'mae',model=model,band=band)):
                        raise ValueError('Journal-neutral values disagree')
                    a.barh(y,v,height=.334,color=(BLUE,CREAM)[k],edgecolor=(B,G)[k],linewidth=.57)
                    a.text(v-.26,y,f'{v:.3f}',fontsize=6.15,ha='right',va='center')
            a.set(xticks=range(0,11,2),xlim=(0,10.7),yticks=range(4),ylim=(3.6,-.6),
                  yticklabels=['Progression','+ Level','+ Contrasts','+ Both'])
            s.note(x+28.3,6.5,'Mean absolute error (nm)',6.45,'center')
        for x,fill,edge,label in [(51,BLUE,B,'Block held out'),(82,CREAM,G,'Workpiece speed held out')]:
            s.box(x,1.35,3.5,2.1,fill,edge)
            s.note(x+4.85,2.4,label,6.15)


class Later(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        for i,k in enumerate((4,3)):
            cond=dict(scope='core',split='block',clock='time',block=k)
            x=12.2+81.3*i
            s.head(1+81.3*i,'ab'[i],f'Block {k}')
            a=s.axis(x,15.2,68.4,34.8)
            rr=subset(d['nested_held'],**cond)
            names=['base','nested']
            values={}
            for model in names:
                vv=[one(rr,model=model,id=f'{k}-{pos:02d}') for pos in range(6,21)]
                values[model]=[float(r['predicted']) for r in vv]
                measured=[float(r['measured']) for r in vv]
                if model=='base':
                    values['measured']=measured
                elif values['measured']!=measured:
                    raise ValueError('Pass pairing changed')
            errors=[val(d['outer'],'mae',model=model,**cond) for model in names]
            s.note(x+68,55,f'MAE   {errors[0]:.2f} → {errors[1]:.2f} nm',6.25,'right')
            for name,ls,tone,m,face,lab in [
                    ('measured','-',GREY,'o',WHITE,'Measured'),
                    ('base','--',G,'^',GOLD,'Progression'),
                    ('nested','-',DARK,'s',BLUE,'Progression + early vibration')]:
                a.plot(range(6,21),values[name],ls=ls,lw=.82 if name=='measured' else 1,
                       color=tone,marker=m,ms=3.7 if name=='measured' else 3.1,
                       mfc=face,mec=tone,mew=.55,label=lab)
            a.set(xlim=(5.6,20.4),xticks=range(6,21,2),ylim=(65,105),yticks=range(70,101,10))
            s.note(x-10,32.5,'Roughness (nm)',6.45,'center',rotation=90)
            s.note(x+34.2,8.1,'Pass number',6.55,'center')
        a.legend(loc='center',bbox_to_anchor=(.5,2.5/s.h),bbox_transform=fig.transFigure,
                 frameon=False,borderpad=0,fontsize=6.2,ncol=3,columnspacing=2.5,handletextpad=.6)


class Residuals(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Same-pass residual prediction')
        s.head(74,'b','Circular shifts of the vibration residuals')
        a=s.axis(18.4,18,49.3,33.9)
        same=[val(d['residuals'],'same',band=b) for b in BANDS]
        zero=val(d['residuals'],'zero',band=BANDS[0])
        a.axvline(zero,ls='--',color=GREY,lw=.72)
        a.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=BAND_LABELS,
              xlim=(11.75,12.95),xticks=np.arange(11.8,13,.2))
        s.note(2.1,34.95,'Band (kHz)',6.45,'center',rotation=90)
        s.note(43,10.45,'Mean squared error (nm²)',6.45,'center')
        s.line([(24.5,4.7),(29,4.7)],GREY,.72,ls='--')
        s.note(31,4.7,f'Zero prediction   {zero:.2f} nm²',6.15)
        left=74.3
        step=5.48
        norm=lambda v:(v-11.8)/1
        for i,band in enumerate(BANDS):
            a.plot([zero,same[i]],[i,i],lw=.95,color=B)
            dot(a,same[i],i,'o',BLUE,4.6)
            a.text(same[i]+.055,i,f'{same[i]:.2f}',ha='left',va='center',fontsize=6.1)
            seq=subset(d['alignment'],band=band,scope='core',split='block')
            y=51.9-(i+.5)*33.9/6
            count=0
            for o in range(15):
                rows=subset(seq,offset=o)
                if len(rows)!=13:
                    raise ValueError('Expected 13 paired block errors')
                mse=np.mean([float(r['mse']) for r in rows])
                if not o:
                    if not np.isclose(mse,same[i]):
                        raise ValueError('Unshifted MSE mismatch')
                    continue
                if not 0<=norm(mse)<=1:
                    raise ValueError('Shifted MSE outside the scale')
                x=left+(o-1)*step
                s.box(x,y-2.70,step-.18,5.4,RAMP(norm(mse)))
                if mse>same[i]:
                    count+=1
                    s.base.add_patch(Circle((x+step/2,y),.48,ec=INK,fc=WHITE,lw=.48))
                if i==5:
                    s.note(x+step/2,15.5,str(o),5.9,'center')
            beaten=one(d['residuals'],band=band)['shifts_beaten']
            if int(beaten)!=count:
                raise ValueError('Shift wins disagree')
            s.note(158.5,y,f'{beaten}/14',6.1,'center')
        s.note(158.5,54.7,'Wins',6.1,'center',True)
        s.note(112.6,10.65,'Shift (passes)',6.4,'center')
        s.note(74.3,5.8,'MSE (nm²)',6.15)
        s.gradient(88,4.8,33,[(0,'11.8'),(.5,'12.3'),(1,'12.8')])
        s.base.add_patch(Circle((126,5.8),.48,ec=INK,fc=WHITE,lw=.48))
        s.note(128,5.8,'Same pass has lower error',6.1)


class Decisions(FigureRenderer):
    def draw(self,fig,d):
        s=Sheet(fig,self.spec.height_mm)
        s.head(1,'a','Estimate the typical finish')
        s.head(64,'b','Detect an unusual pass')
        s.head(116,'c','Locate a defect')
        s.note(31.6,57.1,'Later-pass MAE (nm)',6.4,'center',True)
        for j,(m,f,lab) in enumerate([('o',WHITE,'Base'),('s',BLUE,'Vibration'),('^',GOLD,'Stylus')]):
            s.key([10,24.6,44][j],51.9,lab,m,f,4)
        a=s.axis(20.6,25.9,38.1,22.7)
        for i,(split,clock) in enumerate([('block','time'),('block','index'),('forward','time')]):
            r=one(d['validation'],scope='core',split=split,clock=clock)
            for j,(m,f,k) in enumerate([('o',WHITE,'base'),('s',BLUE,'nested'),('^',GOLD,'stylus')]):
                v=float(r[k])
                y=i+(j-1)*.24
                a.plot([4,v],[y,y],color=LINE,lw=.5)
                dot(a,v,y,m,f,4.1)
        a.set(xlim=(4,9),xticks=range(4,10),ylim=(2.52,-.52),yticks=range(3),
              yticklabels=['Elapsed time','No clock inputs','Forward'])
        s.note(88.1,57.1,'Residual MSE (nm²)',6.4,'center',True)
        b=s.axis(77.6,25.9,33.8,25.8)
        zero=val(d['residuals'],'zero',band=BANDS[0])
        b.axvline(zero,color=GREY,ls='--',lw=.76)
        for i,band in enumerate(BANDS):
            v=val(d['residuals'],'same',band=band)
            b.plot([zero,v],[i,i],lw=.85,color=B)
            dot(b,v,i,'o',BLUE,4)
        b.set(ylim=(5.5,-.5),yticks=range(6),yticklabels=BAND_LABELS,
              xlim=(11.76,12.85),xticks=[11.8,12.3,12.8])
        s.note(65.3,39,'kHz',6,'center',rotation=90)
        s.note(140,57.1,'Unknown phase origin',6.35,'center',True)
        # Schematic azimuth references only. These are not surface traces.
        for j,phi in enumerate((40,144)):
            x,y=128.6+j*22.4,39.7
            s.base.add_patch(Wedge((x,y),8.65,0,360,width=2.1,ec=B,fc=PALE,lw=.7))
            s.base.add_patch(Wedge((x,y),8.65,phi-13,phi+13,width=2.1,ec=G,fc=GOLD,lw=.7))
            ang=np.deg2rad(phi)
            s.line([(x,y),(x+9.7*np.cos(ang),y+9.7*np.sin(ang))],GREY,.65,ls='--')
            s.line([(x,y),(x+9.7,y)],GREY,.55)
            s.note(x,37.8,'?',7,'center',True)
            s.note(x,28,'Origin '+('A','B')[j],6,'center')
        s.note(139.7,22.5,'Same nominal turn',6.2,'center')
        r=one(d['validation'],scope='core',split='forward',clock='time')
        for x,w,bar,conclusion,need in [
            (1,59.8,BLUE,f"Vibration improved {r['wins']} of {r['n']} future runs",
             'Check repeated settings and timing'),
            (64,48.6,GOLD,'No band beat zero residual',
             'Check outliers against stylus data'),
            (116,47.3,GOLD,'Surface position unresolved',
             'Pair encoder and surface traces')]:
            s.box(x,16.5,w,.85,bar)
            s.note(x+w/2,12.35,conclusion,6.15,'center',True)
            s.note(x+w/2,6.7,need,6.1,'center')

# Figure number, renderer, height in mm, retained EVD inputs and selections.
PLATES={
    6: (Passes,82,{5:'passes',6:'trends',11:'disputed'},
        'All 320 records, 319 targets, primary paired means across 13 blocks. µm × 1000.'),
    7: (Prediction,82,{3:'predictions mae'},
        'Forest D parity and per-block errors. Seed 42, omit789 and full, µm × 1000.'),
    8: (PathMaps,52,{3:'attribution candidates'},
        'Forest D, mean absolute increment over blocks and seeds. µm × 1000. Log scale.'),
    14: (Matched,51,{15:'matching'},
         'Matched retrieval accuracy and paired donor substitution. Joint 1–3 kHz descriptor.'),
    15: (Associations,64,{3:'effects index_sensitivity observations harmonic_check'},
         'Primary D, seed 42. Signed mean per occupied training interval in nm and within-block rank correlations.'),
    16: (Removed,68,{3:'summary drop_mae'},
         'D refits, equal-block mean ablated minus intact MAE by seed. µm × 1000.'),
    17: (Direction,59,{15:'direction',13:'scores'},
         'Primary time-model MAE in nm, fixed-band comparisons, block and rpm holdout.'),
    19: (Later,58,{13:'nested_held outer'},
         'Primary time-model held-block predictions, blocks 4 and 3 on passes 6–20. nm.'),
    20: (Residuals,61,{13:'alignment',15:'residuals'},
         'Primary held-block comparison, equal mean of the 13 MSEs per band and offset, nm².'),
    25: (Decisions,66,{15:'validation residuals'},
         'Primary target time, no clock inputs and forward MAE plus detrended residual MSE. Ring origins are illustrative.'),
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--figures',type=int,nargs='+',choices=sorted(PLATES),default=list(PLATES))
    args=parser.parse_args()
    out=args.destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error('Use a fresh external destination')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('Unexpected MyVis revision')
    if subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain','--untracked-files=no']):
        raise ValueError('MyVis checkout is modified')
    (out/'receipts').mkdir(parents=True)
    failed=[]
    for number in args.figures:
        tag=f'f{number:02d}'
        renderer,height,sources,description=PLATES[number]
        try:
            ev=Archive(sources,description)
            receipt=renderer(FigureSpec('p2_'+tag,WIDTH,height),ev).render(out/'images')
            receipt['outputs']['pdf']['path']=f'images/p2_{tag}.pdf'
            receipt['recipe_sha256']={n:digest(Path(__file__).with_name(n))
                                      for n in ('render.py','prediction_plates.py','visual_specs.json')}
            write(out/'receipts'/(tag+'.json'),receipt)
            print(tag,receipt['validation']['summary'],flush=True)
        except Exception as exc:
            print(tag,repr(exc),flush=True)
            failed.append((tag,exc))
    if failed:
        raise RuntimeError('Rejected displays '+', '.join(k for k,_ in failed)) from failed[0][1]


if __name__=='__main__':
    main()
