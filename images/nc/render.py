"""Main and supplementary figures for the grinding Article. No modelling or signal processing."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MYVIS = ROOT / 'vendor/myvis'
sys.path.insert(0, str(MYVIS))
from src.abstract.figure_interface import IFigureEvidence
from src.visualization.figure_contract import FigureRenderer, FigureSpec
from src.visualization.plot_engine import PublicationPlotter, NATURE_TOKENS as T

REV = '17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880'
SOURCE = json.loads((HERE/'sources.json').read_text(encoding='utf-8-sig'))
W = 164.6
P, S = T['palette'], T['palette_strokes']
K, G, L, WHITE = (T[k+'_color'] for k in ('text','muted','keyline','background'))
CORE = [1,2,3,4,5,6,10,11,12,13,14,15,16]
MODELS = [('ridge','fixed','Ridge'), ('forest','ensemble','Forest'), ('lightgbm','42','LightGBM')]


def subset(rows, **kw):
    return [r for r in rows if all(r[k] == str(v) for k,v in kw.items())]


def single(rows, **kw):
    records = subset(rows, **kw)
    if len(records) != 1:
        raise ValueError(f'{kw}: found {len(records)} records')
    return records[0]


def floats(rows, key, factor=1):
    return np.array([float(r[key])*factor for r in rows])


def saved(*keys, **criteria):
    def loader():
        for key in keys:
            yield key, criteria
    return loader()


def sheet(spec):
    return {k:v for section in spec for k,v in section}


class Frozen(IFigureEvidence):
    def __init__(self, queries, notes):
        self.queries = sheet(queries)
        self.notes = notes

    def verify(self):
        for key in self.queries:
            item = SOURCE['files'][key]
            raw = (ROOT/item['path']).read_bytes()
            oid = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            if oid != item['blob'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
                raise ValueError('Changed evidence: '+item['path'])

    def load(self):
        data = {}
        for key,selector in self.queries.items():
            path = ROOT/SOURCE['files'][key]['path']
            if path.suffix == '.npz':
                with np.load(path, allow_pickle=False) as z:
                    data[key] = {name: z[name] for name in z.files}
                continue
            if path.suffix == '.npy':
                data[key] = np.load(path, allow_pickle=False)
                continue
            if path.suffix != '.csv':
                data[key] = path.read_text(encoding='utf8')
                continue
            with path.open(encoding='utf-8-sig',newline='') as source:
                data[key] = subset(csv.DictReader(source), **selector)
            if not data[key]:
                raise ValueError(f'No data in {key} for {selector}')
        return data

    def provenance(self):
        return dict(myvis_revision=REV,commit=SOURCE['commit'],notes=self.notes,
                    sources={k:dict(**SOURCE['files'][k],filters=v) for k,v in self.queries.items()})


class Canvas:
    """Top-left origin, distances in millimetres. Plots retain native data axes."""
    def __init__(self, fig, height):
        fig.set_layout_engine('none')
        self.fig, self.h = fig, height
        self.ax = fig.add_axes([0,0,1,1])
        self.ax.set(xlim=(0,W),ylim=(height,0))
        self.ax.axis('off')

    def text(self,x,y,s,ha='left',*,bold=False,size=6.5,color=K,**kw):
        self.ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,
                     weight='bold' if bold else 'normal',**kw)

    def panel(self,x,y,letter,title):
        PublicationPlotter.add_panel_label(self.ax,letter,x/W,1-y/self.h,ha='left',va='center')
        self.text(x+4.4,y,title,bold=True,size=7)

    def axis(self,x,y,w,h,*,xlabel='',ylabel=''):
        a = self.fig.add_axes([x/W,1-(y+h)/self.h,w/W,h/self.h])
        a.spines[['top','right']].set_visible(False)
        a.set_xlabel(xlabel,fontsize=6.5,labelpad=2)
        a.set_ylabel(ylabel,fontsize=6.5,labelpad=2)
        a.tick_params(pad=2,labelsize=6)
        return a

    def line(self,ps,color=G,lw=.65,ls='-',**kw):
        self.ax.plot(*zip(*ps),c=color,lw=lw,ls=ls,**kw)

    def point(self,x,y,mark='o',fill=WHITE,edge=K,ms=4.3):
        self.ax.plot(x,y,ls='none',marker=mark,ms=ms,mec=edge,mew=.65,mfc=fill,zorder=5)

    def rect(self,x,y,w,h,fill,edge='none',lw=.55):
        self.ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=edge,lw=lw))

    def key(self,x,y,label,mark,fill=WHITE,edge=K):
        self.point(x,y,mark,fill,edge)
        self.text(x+2.4,y,label,size=6.3)

    def rule(self,x,y,w,bounds,ticks,fmt='g'):
        lo,hi=bounds
        def scale(value):
            if not lo-1e-9 <= value <= hi+1e-9:
                raise ValueError(f'{value} outside {bounds}')
            return x+(value-lo)*w/(hi-lo)
        self.line([(x,y),(x+w,y)],K,.55)
        for tick in ticks:
            px=scale(tick)
            self.line([(px,y),(px,y+.85)],K,.55)
            self.text(px,y+2.8,format(tick,fmt).replace('-','−'),'center',size=6)
        return scale


def legend(ax,**kw):
    ax.legend(frameon=False,fontsize=6,handlelength=2,columnspacing=1.3,
              handletextpad=.45,borderaxespad=0,**kw)


def trace(ax,x,y,role,name):
    color,ls,mark,face = {
        'observed':(K,'-','o',K), 'base':(G,'--','o',WHITE),
        'vibration':(S['blue'],'-','s',P['blue']), 'physical':(S['pink'],'--','^',P['pink'])
    }[role]
    ax.plot(x,y,label=name,color=color,lw=.86,ls=ls,marker=mark,ms=3.2,
            markeredgewidth=.55,markerfacecolor=face)


def forecast(rows,metric='mae_nm',learner='ridge',seed='fixed',scope='core',
             clock='earlyClock',split='block'):
    return single(rows,scope=scope,split=split,clock=clock,learner=learner,seed=seed,
                  design='nested',control='base',metric=metric)


def fig1(c,d):
    c.panel(1,2.5,'a','External cylindrical grinding')
    c.panel(84,2.5,'b','Archived pass correspondence')
    c.panel(1,60,'c','Timing of the forecast in run 3')

    # Original schematic. Relative diameters are fixed by the nominal workpiece and wheel.
    r=float(single(d['25.setup'],quantity='ring outer diameter')['value'])/20
    assert r==10.7 and single(d['25.setup'],quantity='wheel diameter')['value']=='400'
    for x,y,radius,fill,stroke in [(23,28,r,'blue','blue'),(53.7,28,20,'neutral_light','mint')]:
        c.ax.add_patch(Circle((x,y),radius,fc=P[fill],ec=S[stroke],lw=.9))
        c.ax.add_patch(Circle((x,y),r*.79 if x==23 else 4,fc=WHITE,ec=S[stroke],lw=.65))
    for phi in (135,225):
        a=math.radians(phi)
        x,y=23+(r+2.5)*math.cos(a),28+(r+2.5)*math.sin(a)
        c.ax.add_patch(Circle((x,y),2.5,fc=P['mint_light'],ec=S['mint'],lw=.7))
        c.ax.add_patch(Circle((x,y),.8,fc=WHITE,ec=S['mint'],lw=.6))
        c.line([(x-2.6,y),(6,y)],G)
    c.rect(3.5,14.5,2.5,27,P['neutral_light'],G)
    c.rect(1,25,2.5,6,P['gold'],G)
    c.point(33.7,28,'D',P['pink'],K,4)
    c.text(23,28,'Ring','center',bold=True)
    c.text(53.7,17,'CBN wheel','center',bold=True)
    c.line([(33.7,29.4),(33.7,42),(30,47)],G,.55)
    c.text(30,49,'Contact','center')
    c.line([(2.2,24),(2.2,9),(5,9)],G,.55)
    c.text(6,9,'Fixture vibration')
    c.line([(23,15.8),(23,12.7),(28,12.7)],G,.55)
    c.text(29,12.7,'Surface')
    c.text(1,54,'Stylus roughness averaged over five positions',size=6.3)

    links=d['25.linkage']
    assert len(links)==320 and len(subset(links,match_status='contradictory'))==5
    x0=97
    for i in range(1,17):
        y=10.5+(i-1)*2.25
        c.text(x0-2.8,y,str(i),'right',size=5.7,bold=i in (7,8,9))
        for j in range(1,21):
            x=x0+(j-1)*3.27
            rec=single(links,pass_key=f'{i}-{j:02}')
            status=rec['match_status']
            c.rect(x-1.44,y-.93,2.88,1.86,P['gold'] if i in (7,8,9) else P['blue_light'])
            if status in ('contradictory','excluded'):
                c.point(x,y,'x' if status=='excluded' else 's',K,K,3)
    c.text(86.5,27.4,'Run','center',rotation=90)
    for j in (1,5,10,15,20):
        c.text(x0+(j-1)*3.27,6.9,str(j),'center',size=6)
    c.text(128,48.5,'Pass','center')
    c.key(91,54,'Unpaired','x',K)
    c.key(111,54,'Conflict','s',K)
    c.key(130,54,'Excluded runs','s',P['gold'],S['gold'])

    example=sorted(subset(d['12.observed'],block=3),key=lambda r:int(r['position']))
    assert len(example)==20
    a=c.axis(14,69,147,22,ylabel='Roughness (nm)',xlabel='Pass')
    a.axvspan(.5,5.5,color=P['blue_light'],zorder=0)
    a.axvline(5.5,color=G,ls='--',lw=.7)
    a.set(xlim=(.5,20.5),xticks=range(1,21))
    trace(a,floats(example,'position'),floats(example,'Ra',1000),'observed','Archived roughness')
    c.text(33,65.5,'Early vibration window','center',size=6.4)
    c.text(106,65.5,'Forecast targets','center',size=6.4)

    # Example anchored at the first eligible chronological forecast. The selected
    # band row represents each fold. Check membership against the archived scores.
    c.panel(1,104,'d','Three tests of transfer for run 16')
    c.key(78,104,'Training','o',WHITE,G)
    c.key(101,104,'Test','s',P['blue'],K)
    c.line([(117,104),(119,104)],G)
    c.text(120.5,104,'Later run, unused')
    order=sorted(CORE,key=lambda b:float(single(d['6.clock'],block_id=b)['global_rank']))
    speed={b:int(single(d['18.by_block'],block=b)['rpm']) for b in order}
    assert order[6]==16 and speed[16]==60
    c.text(1,110,'Run in acquisition order')
    c.text(1,114.3,'Workpiece speed (rpm)')
    for j,b in enumerate(order):
        x=39+10*j
        c.text(x,110,str(b),'center',bold=b==16)
        c.text(x,114.3,str(speed[b]),'center',size=6.2,color=G)
    c.line([(1,117.4),(163,117.4)],L,.45)
    for i,(split,label) in enumerate(SPLITS):
        rows=[r for r in subset(d['18.selection'],split=split)
              if r['band']==r['chosen_hz'] and '16' in r['test_blocks'].split()]
        fold=single(rows)
        train,test=[set(map(int,fold[k].split())) for k in ('training_blocks','test_blocks')]
        expected={b for b in order if speed[b]==speed[16]} if split=='rpm' else {16}
        assert test==expected and train==(set(order[:6]) if split=='forward' else set(order)-test)
        y=121.4+5.6*i
        c.text(1,y,label)
        for j,b in enumerate(order):
            x=39+10*j
            if b in train:
                c.point(x,y,'o',WHITE,G,4.7)
            elif b in test:
                c.point(x,y,'s',P['blue'],K,5.6)
            else:
                c.line([(x-1,y),(x+1,y)],G,.65)


SPLITS=[('block','Held run'),('rpm','Held speed'),('forward','Chronological')]


def fig2(c,d):
    c.panel(1,2.5,'a','Paired ridge errors with early timing')
    c.key(89,2.5,'Baseline','o')
    c.key(113,2.5,'With vibration','s',P['blue'])
    c.line([(139,2.5),(141,2.5)],G)
    c.text(142.5,2.5,'Training only',size=6.3)
    c.text(5,8,'rpm','center',bold=True)
    c.text(15.5,8,'Run','center',bold=True)
    c.line([(1,10.8),(163.5,10.8)],L,.45)
    rows=d['18.summary']
    saved_pairs=d['18.by_block']
    by_speed=subset(saved_pairs,split='rpm',design='base')
    groups=sorted((int(r['rpm']),int(r['block'])) for r in by_speed)
    assert sorted(b for _,b in groups)==CORE
    for i,(split,title) in enumerate(SPLITS):
        x0=24+i*48
        c.text(x0+20,8,title,'center',bold=True)
        x=c.rule(x0,69,40,(0,20),range(0,21,5))
        tested=[]
        for j,(rpm,b) in enumerate(groups):
            y=13.5+4.28*j
            if not i:
                if j==0 or groups[j-1][0]!=rpm:
                    if j:
                        c.line([(1,y-2.14),(163.5,y-2.14)],L,.35)
                    c.text(5,y,str(rpm),'center')
                c.text(15.5,y,str(b),'center',size=6.2)
            matches=subset(saved_pairs,split=split,block=b)
            if not matches:
                assert split=='forward' and 10<=b<=15
                c.line([(x0+19,y),(x0+21,y)],G)
                continue
            pair=[single(matches,design=k) for k in ('base','nested')]
            assert all(row['passes']=='15' and int(row['rpm'])==rpm for row in pair)
            assert pair[0]['fold']==pair[1]['fold']
            tested.append([float(row['mae_nm']) for row in pair])
            v0,v1=map(x,tested[-1])
            c.line([(v0,y-.84),(v1,y+.84)],G,.65)
            c.point(v0,y-.84,ms=3.6)
            c.point(v1,y+.84,'s',P['blue'],ms=3.6)
        summary=forecast(rows,split=split)
        assert len(tested)==int(summary['blocks']) and sum(b<a for a,b in tested)==int(summary['positive'])
        for k,field in enumerate(('reference','value')):
            assert math.isclose(sum(v[k] for v in tested)/len(tested),float(summary[field]),abs_tol=1e-9)
    c.text(92,75.8,'Mean absolute error (nm)','center')

    # Keep the numeric comparison on identical test IDs separate from the change
    # in the test population. Report the unweighted count of runs with lower MAE.
    c.text(1,80.7,'Ridge MAE (nm)',bold=True,size=7)
    c.text(1,89.8,'Timing',bold=True)
    c.text(15,89.8,'Test',bold=True)
    c.panel(37,80.7,'b','13-run cohort')
    c.panel(80,80.7,'c','16-run cohort')
    c.line([(36.8,83.2),(76,83.2)],G,.5)
    c.line([(79.8,83.2),(162,83.2)],G,.5)
    c.line([(1,92),(163.5,92)],L,.45)
    c.line([(1,107),(163.5,107)],L,.45)
    c.line([(1,122),(163.5,122)],L,.45)
    for i,title in enumerate(('Eligible test runs','Matched test runs','All eligible test runs')):
        left=36+43*i
        c.text(left+20.5,85.6,title,'center',bold=True)
        c.text(left+11,89.8,'Base','right',size=6.2)
        c.text(left+26.8,89.8,'+ vibration','right',size=6.2)
        c.text(left+39.5,89.8,'Wins','right',size=6.2)
        c.line([(left+.8,87.7),(left+40,87.7)],L,.4)
    for j,clock in enumerate(('earlyClock','index')):
        for k,(split,label) in enumerate(SPLITS):
            y=95+j*15+k*4.6
            if not k:
                c.text(1,y,'Early' if not j else 'None')
            c.text(15,y,label,size=6.2)
            matched=subset(d['27.cohort_decomposition'],clock=clock,split=split)
            base,aug=[single(matched,quantity='score',design=key,control='none') for key in ('base','nested')]
            gain=single(matched,quantity='gain',design='nested',control='base')
            retained=forecast(rows,scope='core',split=split,clock=clock)
            full=forecast(rows,scope='all',split=split,clock=clock)
            assert gain['n_U']==retained['blocks'] and gain['n_C']==gain['n_U']
            assert int(gain['targets_common'])==int(retained['targets'])
            assert set(gain['common_ids'].split())==set((retained['positive_ids']+' '+retained['negative_ids']).split())
            for ref,key in [(retained,'C')]+([] if split=='forward' else [(full,'all')]):
                for item,field in [(base,'reference'),(aug,'value'),(gain,'gain')]:
                    assert math.isclose(float(item[key]),float(ref[field]),abs_tol=1e-9)
            assert math.isclose(float(base['U'])-float(aug['U']),float(gain['U']),abs_tol=1e-9)
            common=dict(reference=base['U'],value=aug['U'],positive=gain['U_positive'],blocks=gain['n_U'])
            for i,r in enumerate((retained,common,full)):
                left=36+43*i
                c.text(left+11,y,f"{float(r['reference']):.3f}",'right')
                c.text(left+26.8,y,f"{float(r['value']):.3f}",'right')
                c.text(left+39.5,y,r['positive']+'/'+r['blocks'],'right')

    c.panel(1,127,'d','Change in forecast error across learners')
    c.text(163.5,127,'Lines show the range after omitting one scored run','right',size=6.2)
    for i,(split,title) in enumerate(SPLITS):
        x0=24+i*48
        c.text(x0+20,133,title,'center',bold=True)
        x=c.rule(x0,154,40,(-2.5,4),[-2,0,2,4])
        c.line([(x(0),135.8),(x(0),154)],L,.55,'--')
        for j,(learner,seed,name) in enumerate(MODELS):
            r=forecast(rows,learner=learner,seed=seed,split=split)
            y=139+5.6*j
            if i==0:
                c.text(1,y,name)
            lo,hi,val=[x(float(r[k])) for k in ('min_delete','max_delete','gain')]
            c.line([(lo,y),(hi,y)],G,.9)
            for end in (lo,hi):
                c.line([(end,y-.8),(end,y+.8)])
            c.point(val,y,'os^'[j],P['blue'])
    c.text(92,161,'MAE reduction with vibration (nm)','center')


def fig3(c,d,*,include_exchange=True):
    c.panel(1,2.5,'a','Roughness in held-out run 3')
    c.panel(85,2.5,'b','Run 3 after centring each series')
    c.panel(1,50,'c','MSE reduction with vibration')
    c.panel(85,50,'d','Centred trajectory error')
    if include_exchange:
        c.panel(1,90,'e','Proposed test of ring smoothing and wheel conditioning')
    a=c.axis(13.5,13,64,24,xlabel='Pass',ylabel='Roughness (nm)')
    b=c.axis(96.5,13,65.5,24,xlabel='Pass',ylabel='Centred roughness (nm)')
    for ax in a,b:
        ax.set(xticks=range(6,21,2),xlim=(5.6,20.4))
    b.axhline(0,lw=.5,c=L)
    for k,role,name in [('base','base','Baseline'),('nested','vibration','With vibration')]:
        rows=sorted(subset(d['18.predictions'],design=k),key=lambda r:int(r['position']))
        assert len(rows)==15
        if k=='base':
            trace(a,floats(rows,'position'),floats(rows,'measured_nm'),'observed','Measured')
        trace(a,floats(rows,'position'),floats(rows,'predicted_nm'),role,name)
    for k,role,name in [('ridge_nested','vibration','With vibration'),('ring','physical','Relaxation')]:
        rows=sorted(subset(d['20.trajectories'],method=k),key=lambda r:int(r['position']))
        assert len(rows)==15
        if k=='ridge_nested':
            trace(b,floats(rows,'position'),floats(rows,'observed_centred_nm'),'observed','Measured')
        trace(b,floats(rows,'position'),floats(rows,'predicted_centred_nm'),role,name)
    for ax in a,b:
        legend(ax,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.06))

    c.key(6,55.5,'Run mean','s',P['blue'])
    c.key(33,55.5,'Centred trajectory','o',P['gold'])
    x=c.rule(22,78,46,(-5,42),[0,10,20,30,40])
    c.line([(x(0),59),(x(0),78)],L,.5,'--')
    for i,(learner,seed,label) in enumerate(MODELS):
        y=62+i*6.15
        c.text(1,y,label)
        for j,(metric,col,mark) in enumerate([('mean_nm2','blue','s'),('within_nm2','gold','o')]):
            g=float(forecast(d['18.summary'],metric,learner,seed)['gain'])
            yy=y+2.4*j-1.2
            c.line([(x(0),yy),(x(g),yy)],S[col],1.2)
            c.point(x(g),yy,mark,P[col],ms=4)
            c.text(78.8,yy,f'{g:.3f}'.replace('-','−'),'right',size=5.8)
    c.text(45,84.5,'Baseline MSE minus augmented MSE (nm²)','center')
    c.key(91,55.5,'Held run','o')
    c.key(117,55.5,'Held speed','s',P['mint'])
    x=c.rule(108,78,52,(18,24),[18,20,22,24])
    methods=[('ring','Relaxation'),('turns','Turns'),('ridge_nested','Ridge'),
             ('forest_nested','Forest'),('lightgbm_nested','LightGBM')]
    for i,(method,label) in enumerate(methods):
        y=60.2+i*3.75
        c.text(85,y,label)
        a0,b0=[x(float(single(d['20.h1_scores'],method=method,split=v)['value'])) for v in ('block','rpm')]
        c.line([(a0,y-.57),(b0,y+.57)],G,.7)
        c.point(a0,y-.57,ms=3.8)
        c.point(b0,y+.57,'s',P['mint'],ms=3.8)
    c.text(134,84.5,'Centred MSE (nm²)','center')

    if not include_exchange:
        return

    # Oblique contact diagram. Ring thickness, abrasive rim and face details
    # are schematic. The wheel is drawn identically before and after exchange.
    from matplotlib.patches import Ellipse, Polygon
    y0, tilt, depth = 106.3, .72, 3.25

    def face(x,r,fill,edge,dy=0,lw=.55):
        return c.ax.add_patch(Ellipse((x,y0+dy),2*r,2*r*tilt,fc=fill,ec=edge,lw=lw))

    def arc(x,r,lo,hi,dy=0):
        angles=np.linspace(np.radians(lo),np.radians(hi),1 if lo==hi else 80)
        return list(zip(x+r*np.cos(angles),y0+dy+r*tilt*np.sin(angles)))

    def wall(x,r,lo,hi,fill,edge):
        outline=arc(x,r,lo,hi)+arc(x,r,hi,lo,depth)
        return c.ax.add_patch(Polygon(outline,fc=fill,ec=edge,lw=.5))

    def contact(rx,fresh):
        ring,wheel=7.75,14.5
        wx=rx+ring+wheel
        tint='pink' if fresh else 'blue'
        steel,edge=P[tint],S[tint] if fresh else G
        wall(rx,ring,0,180,steel,edge)
        face(rx,ring,P[tint+'_light'],edge)
        bore=face(rx,ring-1.25,WHITE,edge)
        wall(rx,ring-1.25,180,360,steel,edge).set_clip_path(bore)
        c.line(arc(rx,ring-.56,8,172),WHITE,.85)
        c.line(arc(rx,ring,85,144,1.25),WHITE,.65)
        c.text(rx,y0+1.4,'B' if fresh else 'A','center',size=6,bold=True)

        wall(wx,wheel,0,180,P['gold'],S['gold'])
        # Short hatch marks represent the abrasive layer, not individual grains.
        for angle in range(6,178,5):
            c.line([arc(wx,wheel,angle,angle,.48)[0],
                    arc(wx,wheel,angle+2,angle+2,depth-.5)[0]],S['gold'],.4)
        face(wx,wheel,P['gold_light'],S['gold'])
        face(wx,wheel-1.5,P['blue'],S['blue'])
        face(wx,wheel-2.5,P['blue_light'],S['blue'],lw=.45)
        face(wx,wheel-4,'none',S['blue'],lw=.45)
        face(wx,wheel-4.6,'none',WHITE,lw=.8)
        face(wx,5.4,P['blue'],S['blue'])
        face(wx,4.7,P['blue_light'],S['blue'],-.85)
        face(wx,2.6,WHITE,S['blue'],-.85)
        c.line(arc(wx,2.35,187,353,-.5),S['blue'],.75)
        c.line([(rx+ring,y0),(rx+ring,y0+depth)],K,1.05)
        c.text(rx,123.15,'Fresh ring' if fresh else 'Ground ring','center',bold=True)
        c.text(wx,123.15,'Same wheel' if fresh else 'CBN wheel','center',bold=True)

    contact(27,False)
    contact(107,True)
    c.text(84.5,102.5,'Replace the ring','center',bold=True)
    c.ax.annotate('',xy=(96,107.3),xytext=(73,107.3),
                  arrowprops=dict(arrowstyle='-|>',color=K,lw=.9,mutation_scale=8))
    c.text(84.5,112.1,'No wheel dressing','center')

    # Analytic identity exp(−N/N₀) = exp(−x/(π D N₀)). Dimensionless illustration.
    a=c.axis(13.5,128,142,24,xlabel='Total workpiece revolutions relative to the characteristic count',
             ylabel='Normalised state')
    a.set(xlim=(0,4),ylim=(0,1.08),xticks=range(5),yticks=[0,.5,1])
    a.axvline(2,lw=.65,c=L,ls=':')
    t=np.linspace(0,2,120)
    a.plot(t,np.exp(-t),color=K,lw=.94)
    a.plot(t+2,np.exp(-t-2),color=S['blue'],ls='--',lw=1.1)
    a.plot(t+2,np.exp(-t),color=S['pink'],lw=1.1)
    a.plot([2],[1],marker='^',ms=3.8,mfc=P['pink'],mec=S['pink'])
    c.line([(84.5,116),(84.5,128)],G,.65,':')
    a.annotate('Both histories',xy=(.57,np.exp(-.57)),xytext=(.95,.78),fontsize=6.5,
               va='center',arrowprops=dict(arrowstyle='-',color=K,lw=.65))
    a.annotate('Ring state resets',xy=(2.47,np.exp(-.47)),xytext=(2.87,.83),fontsize=6.5,
               va='center',arrowprops=dict(arrowstyle='-',color=S['pink'],lw=.8))
    a.annotate('Wheel state continues',xy=(2.12,np.exp(-2.12)),xytext=(2.26,.30),fontsize=6.5,
               va='center',arrowprops=dict(arrowstyle='-',color=S['blue'],lw=.8))


def fig6(c,d):
    c.panel(1,2.5,'a','Roughness prediction')
    c.panel(85,2.5,'b','Vibration prediction')
    c.panel(1,58,'c','Roughness error under run holdout')
    c.panel(85,58,'d','Vibration error under run holdout')
    labels=[('settings','Settings only'),('progress_no_elapsed','No elapsed time'),
            ('progress','With elapsed time'),('joint','Joint case')]
    # All three ridge references use the same stored joint predictions and pass IDs.
    rows=d['32.progression']
    assert len(rows)==6 and all((r['unit_Ra'],r['unit_V'])==('nm','ln_RMS') for r in rows)
    for split in ('block','rpm'):
        for outcome in ('Ra','V'):
            frozen={r['candidate_'+outcome] for r in subset(rows,split=split)}
            assert len(frozen)==1
            if split=='block':
                original=single(d['22.h3_scores'],outcome=outcome,metric='mae')
                replay=single(rows,split=split,reference='progress')
                for field,key in [('joint','candidate_'),('control','reference_')]:
                    assert math.isclose(float(original[field]),float(replay[key+outcome]),
                                        abs_tol=1e-12,rel_tol=0)
    for i,outcome in enumerate(('Ra','V')):
        x0=1+84*i
        c.key(x0+9,9,'Held run','o')
        c.key(x0+38,9,'Held speed','s',P['pink'])
        x=c.rule(x0+21,43,43,(7,10) if not i else (.25,.45),
                 [7,8,9,10] if not i else [.25,.30,.35,.40,.45])
        for j,(k,label) in enumerate(labels):
            y=15+j*7.7
            c.text(x0,y,label,size=6.2)
            ref,field=('progress','candidate_') if k=='joint' else (k,'reference_')
            vals=[float(single(rows,split=split,reference=ref)[field+outcome])
                  for split in ('block','rpm')]
            c.line([(x(vals[0]),y-1.3),(x(vals[1]),y+1.3)],G,.65)
            for m,(val,mark,col) in enumerate(zip(vals,['o','s'],[WHITE,P['pink']])):
                dy=y-1.3+2.6*m
                c.point(x(val),dy,mark,col,ms=4)
                c.text(x0+77,dy,f'{val:.4f}' if i else f'{val:.3f}','right',size=6)
        c.text(x0+42.5,50.5,'MAE (log RMS)' if i else 'MAE (nm)','center')
        c.key(x0+9,65,'Run mean','s',P['blue'])
        c.key(x0+38,65,'Centred trajectory','s',P['gold'])
        x=c.rule(x0+21,85,55,(0,.25) if i else (0,120),
                 [0,.05,.10,.15,.20,.25] if i else [0,30,60,90,120])
        for j,(k,label) in enumerate([('control','With elapsed time'),('joint','Joint case')]):
            y=71+j*8
            c.text(x0,y,label,size=6.2)
            m,t,total=[float(single(d['22.h3_scores'],outcome=outcome,metric=v)[k])
                       for v in ['mean_sq','centred_mse','mse']]
            assert math.isclose(m+t,total,rel_tol=1e-9)
            c.rect(x(0),y-2,x(m)-x(0),4,P['blue'],S['blue'])
            c.rect(x(m),y-2,x(total)-x(m),4,P['gold'],S['gold'])
        c.text(x0+48,92.5,'MSE (squared log RMS)' if i else 'MSE (nm²)','center')

    # One schematic slice for both paths. The drawing represents the selected
    # removed-area convention. No sampled profile, force or waveform is plotted.
    program = d['12.grit.cpp']
    assert all(s in program for s in ('z-=chip;', 'cut+=chip*dx;', 'cut2+=cut*cut;',
                                      'abs(first[k]-m)', 'cut2/50'))
    c.panel(1,100,'e','Limits of the two predictions from the same grain contacts')
    for x,label in [(18.5,'Grooves left by grains'), (61.5,'Profile about its mean'),
                    (101.5,'Area removed per grain'), (144,'Ring FEM')]:
        c.text(x,107,label,'center',bold=True)

    def arrow(start,end):
        c.ax.annotate('',end,start,arrowprops=dict(arrowstyle='-|>',color=K,lw=.8,
                                                  shrinkA=0,shrinkB=0))

    # Three illustrative cross-sections of a common tip, lifted clear of the
    # workpiece at left. The gold sections recur above the assumed impact pulses.
    x = np.linspace(0,33,661)
    cuts = [(5,4),(16.5,7),(28,3)]
    groove = np.maximum.reduce([np.zeros_like(x)]+[h-0.28*(x-u)**2 for u,h in cuts])
    top = 118
    c.ax.fill_between(x+2,top+groove,131,fc=P['blue_light'])
    c.ax.fill_between(x+2,top,top+groove,fc=P['gold'])
    c.ax.plot(x+2,top+groove,color=S['blue'],lw=.95)
    c.line([(2,top),(35,top)],G,.6,'--')
    for u,h in cuts:
        width = np.sqrt(h/.28)
        t = np.linspace(-width,width,91)
        tip = 116-.28*t**2
        c.ax.fill_between(2+u+t,116-h,tip,fc=P['neutral_light'],ec=G,lw=.65)
        c.line([(2+u-width,116-h),(2+u,114.6),(2+u+width,116-h)],G,.5)
    c.text(18.5,128.4,'Workpiece','center',size=6.2)
    arrow((37,121),(43,121))

    # Absolute deviations are shown above and below the segment mean line.
    mean = sum(4*h*np.sqrt(h/.28)/3 for _,h in cuts)/33
    profile = 114+2*groove
    level = 114+2*mean
    c.ax.fill_between(x+45,level,profile,fc=P['blue_light'])
    c.ax.vlines(x[::15]+45,level,profile[::15],colors=S['blue'],lw=.55)
    c.ax.plot(x+45,profile,color=K,lw=.85)
    c.line([(45,level),(78,level)],G,.72,'--')
    c.line([(45,129.5),(45,130.7),(78,130.7),(78,129.5)],G,.55)
    c.text(61.5,134,'0.8 mm segment','center',size=6.2)
    c.text(18.5,134,'Retain stock without advance','center',size=6.2)

    # Event areas weight the assumed triangular pulses. The ring is rotated
    # so that the wheel input is on the left and the eight supports face right.
    c.ax.fill_between(x+85,111,111+groove,fc=P['gold'])
    c.ax.plot(x+85,111+groove,color=S['gold'],lw=.9)
    c.line([(85,111),(118,111)],G,.6,'--')
    for u,h in cuts:
        arrow((85+u,119.3),(85+u,122))
        pulse = [(85+u-3,131),(85+u,131-7*(h/7)**1.5),(85+u+3,131)]
        c.ax.fill(*zip(*pulse),fc=P['mint_light'],ec=S['mint'],lw=.85)
    c.line([(85,131),(118,131)],G,.55)
    c.text(101.5,134,'Assumed impact pulses','center',size=6.2)
    arrow((120,122),(134.8,122))
    for radius,fill in [(8.8,P['blue_light']),(7.3,WHITE)]:
        c.ax.add_patch(Circle((144,122),radius,fc=fill,ec=S['blue'],lw=.75))
    for phi in (103,118,144,160,-103,-118,-144,-160):
        a = np.deg2rad(phi)
        def point(radius):
            return (144-radius*np.cos(a),122+radius*np.sin(a))
        arrow(point(11.9),point(9.1))
        c.point(*point(12.6),fill=P['mint'],ms=3.6)
    c.text(144,122,'Ring','center',size=6.2)
    c.text(144,139,'Support reactions','center',size=6.2)
    c.text(101.5,139,'Sum of squared areas','center',size=6.2)
    c.text(40,139,'Mean absolute height deviation from the dashed line','center')
    c.text(40,144,'Average over segments and sites','center')
    c.text(124,144,'Weight impact power by the FEM gain at 5–10 kHz','center')
    # Check the selected joint cases before applying the no-advance bound.
    # Reuse the reported indentation bound (eq:nc-bound and Fig. nc5c), without
    # running a contact model or recomputing a response from the reaction table.
    checks = d['29.identity_checks']
    run_checks = subset(checks,split='block')
    assert sorted(int(r['block']) for r in run_checks) == CORE
    assert {r['fold'] for r in subset(checks,split='rpm')} == {'20.0','40.0','60.0','80.0'}
    assert {r['selected_case'] for r in checks} == {'FE_0_0_cut2','FE_0_200_cut2'}
    assert 'profile(5*c.n,.003)' in program and 'min(z,cap)' in program
    forces = d['7.forces']
    assert len(forces) == 4 and single(forces,key='c64')['minimum'] == '24.74873641296045'
    assert all(float(r['minimum']) >= 24.7487 for r in forces)
    surface = single(d['29.physical_alignment'],outcome='Ra')
    assert (surface['blocks'],surface['pairs'],surface['unit']) == ('13','259','nm')
    rp,ro = float(surface['predicted_rms']),float(surface['observed_rms'])
    rms = single(d['29.physical_alignment'],outcome='V')
    zero, = d['29.calibration_strata']
    assert (rms['blocks'],rms['pairs'],rms['unit']) == ('13','259','ln_RMS')
    assert (zero['blocks'],zero['block_ids']) == ('3','10 12 15')
    assert {r['block'] for r in run_checks if float(r['betaV']) == 0} == set(zero['block_ids'].split())
    predicted,observed = float(rms['predicted_rms']),float(rms['observed_rms'])
    for centre,label in [(40,'Calibrated roughness'), (124,'Calibrated log RMS vibration')]:
        arrow((centre,146.5),(centre,149.5))
        c.text(centre,152,label,'center',bold=True,size=7)
    c.text(40,156.5,'The indentation limit never constrained removal','center')
    c.text(124,156.5,f"Zero calibration slope in {zero['blocks']} of {rms['blocks']} run folds",'center')

    # The two outcomes use distinct physical units and zero baselines.
    # Both report equally weighted means of within-run RMS after centring.
    for x0,limit,items in [
            (2,7,[('Predicted RMS (nm)',rp,f'{rp:.3f}'),
                  ('Measured RMS (nm)',ro,f'{ro:.3f}')]),
            (86,.18,[('Predicted centred RMS',predicted,f'{predicted:.5f}'),
                      ('Measured centred RMS',observed,f'{observed:.5f}')])]:
        origin = x0+26
        c.line([(origin,159.7),(origin,168)],G,.55)
        for y,(name,value,number),colour in zip([161.5,166.2],items,['blue','neutral_light']):
            c.text(x0,y,name,size=6.2)
            c.rect(origin,y-1.1,36*value/limit,2.2,P[colour],G)
            c.text(x0+76,y,number,'right')


def fig7(c,d):
    c.panel(1,2.5,'a','Chronological test, run 1')
    c.panel(85,2.5,'b','Run holdout, run 11')
    c.panel(1,70,'c','All seven chronological test runs')
    c.panel(85,70,'d','All thirteen held-out runs')
    key=['uniform','base','nested']
    colors=[P['mint'],WHITE,P['blue']]
    names=['Uniform','Baseline','Vibration']
    shapes=['^','o','s']
    for i,(split,block) in enumerate([('forward',1),('block',11)]):
        rows=subset(d['24.inspection_schedule'],split=split,block=block)
        x0=84*i
        a=c.axis(x0+13,13,64,25,ylabel='Roughness (nm)')
        a.set(xlim=(5.5,20.5),xticks=[])
        for j,design in enumerate(key):
            r=sorted(subset(rows,design=design,learner='ridge' if j else 'none',clock='earlyClock' if j else 'none',rule='uniform' if not j else 'first'),
                     key=lambda row:int(row['position']))
            assert len(r)==15 and len(subset(r,selected=1))==3
            passes=floats(r,'position')
            if j==0:
                a.axhline(float(r[0]['threshold_nm']),ls=':',c=G,lw=.8)
                trace(a,passes,floats(r,'measured_nm'),'observed','Measured')
            else:
                trace(a,passes,floats(r,'predicted_nm'),['','base','vibration'][j],names[j])
            if j==0:
                for rec in r:
                    if rec['high']=='1':
                        x=x0+13+64*(float(rec['position'])-5.5)/15
                        c.rect(x-1.56,40,3.12,14,P['gold_light'],S['gold'],.4)
            y=42.5+4.4*j
            c.text(x0+11.8,y,names[j],'right',size=5.8)
            c.line([(x0+13,y),(x0+77,y)],L,.42)
            for rec in subset(r,selected=1):
                x=x0+13+64*(float(rec['position'])-5.5)/15
                c.point(x,y,shapes[j],colors[j])
        legend(a,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.04))
        for j in range(6,21):
            x=x0+13+64*(j-5.5)/15
            c.text(x,56.5,str(j),'center',size=5.8)
        c.text(x0+45,60.3,'Pass','center')
        c.line([(x0+14,65),(x0+19,65)],G,.8,':')
        c.text(x0+20.5,65,'Training 90th percentile',size=6.1)
        c.key(x0+49,65,'Above threshold','s',P['gold_light'],S['gold'])
        for j,design in enumerate(key):
            s=single(d['24.inspection_summary'],split=split,design=design,
                     learner='ridge' if j else 'none',clock='earlyClock' if j else 'none',rule='uniform' if not j else 'first')
            missed,total=int(s['misses']),int(s['high_passes'])
            y=80.5+5.4*j
            c.text(x0+1,y,names[j],size=6.1)
            for k in range(total):
                c.point(x0+18+k*1.96,y,'s',K if k<missed else WHITE,K,3.4)
            c.text(x0+78,y,f'{missed} of {total}','right')
        c.text(x0+17,75.5,'High passes',size=6.3,bold=True)
        c.text(x0+78,75.5,'Missed / high','right',size=6.3,bold=True)
        c.key(x0+37,75.5,'Miss','s',K)
        c.key(x0+48,75.5,'Hit','s')


# Figure modules share the loaded canvas and evidence readers when run as a script.
sys.modules.setdefault('render', sys.modules[__name__])
import fem_main
import grain_main

FIGURES={
    1:(136,fig1,[saved('25.linkage','25.setup'),saved('12.observed',block=3),saved('6.clock',index=1),
                 saved('18.selection',scope='core',clock='earlyClock'),
                 saved('18.by_block',scope='core',split='block',clock='earlyClock',learner='ridge',design='base')],
       'Nominal apparatus and 320 records. Run 3 roughness in nm. Archived folds testing run 16 in acquisition order.'),
    2:(164,fig2,[saved('18.by_block',scope='core',clock='earlyClock',learner='ridge',seed='fixed'),
                 saved('18.summary',design='nested',control='base'),
                 saved('27.cohort_decomposition',learner='ridge',seed='fixed',metric='mae_nm')],
       'Pass 5, positions 6–20. Full cohort in c, matched and all eligible tests. Omission ranges without refitting.'),
    3:(164,fig3,[saved('18.predictions',scope='core',split='block',block=3,learner='ridge',clock='earlyClock'),
                 saved('18.summary',design='nested',clock='earlyClock',control='base',scope='core',split='block'),
                 saved('20.trajectories',scope='core',split='block',block=3),
                 saved('20.h1_scores',scope='core',reference='zero',metric='centred_mse_nm2')],
       'Run 3 and 13 retained runs. Centred scoring of positions 6–20. Schematic replacement of '
       'ground ring A by fresh ring B at N/N₀ = 2 with the same undressed CBN wheel. Fixed diameter, '
       'unit incoming state. Curves are analytical predictions only. No documented ring exchange.'),
    4:fem_main.spec(sys.modules[__name__]),
    5:grain_main.spec(sys.modules[__name__]),
    6:(170,fig6,[saved('32.progression',scope='core',candidate='joint',metric='mae',blocks=13,pairs=259),
                 saved('22.h3_scores',scope='core',split='block',reference='progress'),
                 saved('7.forces',mesh='w6h1',shape='mixed',preload='1.0',stiffness=10000,n=64),
                 saved('29.identity_checks',scope='core',outcome='V',model='joint'),
                 saved('29.physical_alignment',scope='core',split='block',model='joint'),
                 saved('29.calibration_strata',scope='core',split='block',outcome='V',metric='mae',
                       reference='progress',candidate='joint',stratum='zero',omitted=''),
                 saved('12.grit.cpp')],
       '13 retained runs, 259 pairs. Panels a,b use EVD-032 settings only, progression without '
       'and with elapsed time at the target recording, and the same frozen joint contact case. '
       'Panels c,d retain the original EVD-022 run comparison with elapsed time. '
       'Log denotes natural logarithm. '
       'Panel e is a schematic of the retained surface and removed-area case in Methods. '
       'EVD-012 binds the profile update, segment deviation and sum of squared areas. '
       'Pulses and ring support reactions illustrate assumptions, with no measurement or force scale. '
       'The selected no-advance histories use the stock and indentation limits reported in eq:nc-bound '
       'and panel c of fig:nc5. EVD-029 gives the run-holdout zero slopes and the average across '
       '13 runs of centred roughness and log vibration RMS, with separate centring for predictions and measurements.'),
    7:(96,fig7,[saved('24.inspection_schedule',scope='core',percentile=90,budget='late3'),
                saved('24.inspection_summary',scope='core',percentile=90,budget='late3',omitted_block='')],
       'Training 90th percentile. Three checks at positions 6–20. Chronological primary and held-run sensitivity.')
}


class ArticleFigure(FigureRenderer):
    def draw(self,fig,data):
        FIGURES[int(self.spec.stem[3:])][1](Canvas(fig,self.spec.height_mm),data)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('figures',type=int,nargs='*')
    args=p.parse_args()
    revision=subprocess.check_output(['git','-C',str(MYVIS),'rev-parse','HEAD'],text=True).strip()
    if revision!=REV:
        raise ValueError('MyVis revision mismatch')
    for n in args.figures or FIGURES:
        h,_,inputs,notes=FIGURES[n]
        spec=FigureSpec(f'fig{n}',W,h)
        receipt=ArticleFigure(spec,Frozen(inputs,notes)).render(args.out)
        receipt['outputs']['pdf']['path']=spec.stem+'.pdf'
        (args.out/(spec.stem+'.json')).write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n',
                                                   encoding='utf8',newline='\n')
        print(spec.stem,receipt['validation']['compliant'])


if __name__=='__main__':
    main()
