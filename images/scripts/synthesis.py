"""Panels accompanying the pass-5, grain, vibration and joint model figures.

Run with python -B images/scripts/synthesis.py FRESH_EXTERNAL_DIRECTORY.
Retain vector artwork at 164.6 mm. MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
No simulation or model fitting. Inputs and display specifications are pinned below.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

from matplotlib.image import imread
import pymupdf as pdf
from prediction_plates import Sheet
from render import (ROOT, RUNS, VENDOR, REV, WIDTH, RECIPE, FigureRenderer,
                    FigureSpec, IFigureEvidence, BLUE, GOLD, WHITE, GREY,
                    LINE, STROKE, PALETTE, check, digest, write, dot)

STORE = RUNS / "P2_synthesis_v1"
EARLY = "P2_mssp_20261213T010500Z"
STATE = "P2_state_20261212T235052Z"
CARRIER = "P2_carrier_20261213T002233Z"
OLD = "P2_displays_v1"
STUDY = "P2_study_v1"
SPECS = {
    'early': (OLD, 51, {EARLY: ['nested_scores']},
              'Compare later MAE (nm) by clock, same test runs within each split. Lower is better.'),
    'f21': (STUDY, 69, {STATE: ['state_summary', 'micro_scores']},
            'Run-held changes (nm), state and grain pilots on primary runs, assumed duration in seconds.'),
    'f22': (STUDY, 62, {CARRIER: ['timing','scores']},
            'Measured median coherence and simulated held errors for six runs with sufficient turns.'),
    'mechanics': (OLD, 62, {}, 'Two scales of contact. All geometry is illustrative.'),
}
IMAGE = 'renders/two_scales.png'


class Inputs(IFigureEvidence):
    def __init__(self,tag,build=None):
        self.tag=tag
        base,_,inputs,self.message=SPECS[tag]
        self.original=RUNS/base/'images'/('p2_'+tag+'.pdf')
        self.pins={}
        lock=json.loads((ROOT/'evidence/runs.lock.json').read_bytes())['runs']
        self.build=build
        for ref in ([base] if build is None else []) + list(inputs):
            run=RUNS/ref
            check(run/'manifest.json',lock[ref])
            manifest=json.loads((run/'manifest.json').read_bytes())['files']
            for name in (['images/'+self.original.name] if ref==base else [k+'.csv' for k in inputs[ref]]):
                self.pins[run/name]=manifest[name]
        if build is not None:
            self.original=build/('plots' if base==OLD else 'mechanics')/'images'/self.original.name
            self.pins[self.original]=digest(self.original)
            if tag=='mechanics':
                scene=build/'scales'/'two_scales.png'
                self.pins[scene]=digest(scene)
        elif tag=='mechanics':
            self.pins[STORE/IMAGE]='87fc87ae604a8d1547eb38691593eed9547f01959658e244267cc6911e74f89a'

    def verify(self):
        for p,h in self.pins.items():
            check(p,h)

    def load(self):
        data={}
        for p in self.pins:
            if p.suffix=='.csv':
                with p.open(encoding='utf-8-sig', newline='') as f:
                    data[p.stem]=list(csv.DictReader(f))
            elif p.suffix=='.png':
                data['scene']=imread(p)
        return data

    def provenance(self):
        return {'sources':{p.relative_to(ROOT if p.is_relative_to(ROOT) else self.build).as_posix():h
                           for p,h in self.pins.items()},
                'profile':REV, 'message':self.message}


def row(rows,**kw):
    found,=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    return found


class Panels(FigureRenderer):
    def draw(self,fig,d):
        c=Sheet(fig,self.spec.height_mm)
        getattr(self,self.evidence.tag)(c,d)

    def early(self,c,d):
        for j,(split,title) in enumerate([('block','Withheld run (13 runs)'),('forward','Chronological forecast (7 runs)')]):
            x=83*j
            c.head(x+1,'cd'[j],title)
            ax=c.axis(x+23,12,55,29)
            clocks=['index','earlyClock','time','allClock']
            for i,t in enumerate(clocks):
                r=row(d['nested_scores'],scope='core',split=split,clock=t)
                vals=[float(r[k]) for k in ['base','nested','stylus']]
                ax.plot([min(vals),max(vals)],[3-i]*2,color=LINE,lw=1)
                for k,(symbol,col) in enumerate([('o',WHITE),('s',BLUE),('^',GOLD)]):
                    dot(ax,vals[k],3-i+(1-k)*.156,symbol,col,4.6)
            ax.set(yticks=[3,2,1,0],yticklabels=['No clock','By pass 5','Later time','Both'],ylim=(-.45,3.45),
                   xlim=(3.9,9.4),xticks=[4,5,6,7,8,9],xlabel='Later-pass MAE (nm)')
        for x,t,m,col in [(33,'Progression','o',WHITE),(68,'Add vibration','s',BLUE),(106,'Add stylus','^',GOLD)]:
            c.key(x,43.5,t,m,col)

    def f21(self,c,d):
        c.head(1,'d','Which history follows the change in finish?')
        c.head(85,'e','What does the next pass inherit?')
        a=c.axis(14,16,62,40)
        for k,(name,mark,col,title) in enumerate([('heat_load','D',WHITE,'Thermal state'),('turns','o',BLUE,'Turns'),('ring','^',GOLD,'Relaxation')]):
            vals=[1000*float(row(d['state_summary'],scope='core',test='block',duration=t)[name]) for t in [8,10,12]]
            a.plot([8,10,12],vals,marker=mark,ms=4.6,lw=.95,ls=(':','--','-')[k],
                   color=GREY if k==0 else STROKE[['blue','gold'][k-1]],mfc=col,mec=GREY,mew=.6)
            c.key([6,36,53][k],59.9,title,mark,col)
        a.set(xlim=(7.65,12.35),xticks=[8,10,12],ylim=(4.37,5.03),yticks=[4.4,4.6,4.8,5],
              ylabel='Change MAE (nm)',xlabel='Assumed grinding time (s)')
        c.line([(87,54),(164,54)],GREY,.42)
        c.note(87,57.8,'Profile history',6.6,bold=True)
        for x,t in [(139,'Run'),(157,'Speed')]:
            c.note(x,57.8,t,6.6,'right',True)
        for i,(name,title) in enumerate([('retain','Retain profile'),('reset','Reset stock'),('infeed','Full advance')]):
            y=49-7.4*i
            c.note(87,y,title,6.6)
            for x,split in [(139,'block'),(157,'rpm')]:
                r=row(d['micro_scores'],scope='core',test=split,fraction='1.0',seconds='10',
                      density='2',forcing='mixed',boundary=name)
                c.note(x,y,f"{1000*float(r['mae']):.3f}",6.6,'right',i==0)
        c.line([(87,30),(164,30)],GREY,.45)
        c.note(87,26,'MAE in roughness change (nm), 10 s per pass',6.3)
        c.note(87,18,'Removal law in the joint model',6.7,bold=True)
        c.note(87,10,r'$c = h^2/(h+h_0)$',7)
        c.note(121,10,r'$z^{+}=z-c$',7)
        c.note(87,4,'h  interference      c  removal      z  height',6.2)

    def f22(self,c,d):
        c.head(1,'d','Measured coherence across the fixture axes')
        c.head(84,'e','Can shared impacts explain the response?')
        a=c.axis(11,13,64,35)
        for i,pair in enumerate(['XY','XZ','YZ']):
            vals=[float(row(d['timing'],scope='core',band=str(k),pair=pair)['coh2048']) for k in [0,1]]
            a.plot(vals,[2-i]*2,color=LINE,lw=1.1)
            for v,m,col in zip(vals,['o','s'],[BLUE,GOLD]):
                dot(a,v,2-i,m,col)
        a.set(xlim=(0,1),ylim=(-.55,2.55),xticks=[0,.25,.5,.75,1],yticks=[2,1,0],
              yticklabels=['XY','XZ','YZ'],xlabel='Median magnitude-squared coherence')
        c.key(12,53,'5–7.5 kHz','o',BLUE)
        c.key(45,53,'7.5–10 kHz','s',GOLD)
        c.note(85,52.5,'Predictor',6.7,bold=True)
        for x,t in [(141,'Run'),(162,'Speed')]:
            c.note(x,52.5,t,6.7,'right',True)
        c.line([(85,49),(163,49)],GREY,.6)
        for i,(name,title) in enumerate([('mean','Training mean'),('(0.0, 0.6, 8.0)','Independent'),('(0.5, 0.6, 8.0)','Half shared'),('(1.0, 0.6, 8.0)','All shared'),('selected','Training-selected')]):
            y=44-7*i
            c.note(85,y,title,6.6)
            for x,split in [(141,'block_id'),(162,'rpm')]:
                r=row(d['scores'],scope='core',split=split,model=name)
                c.note(x,y,f"{float(r['mae']):.3f}",6.6,'right',i==0)
        c.line([(85,12),(163,12)],GREY,.6)
        c.note(85,7,'MAE across 12 dimensionless features',6.3)

    def mechanics(self,c,d):
        c.head(1,'c','From wheel contact to the fixture')
        c.head(85,'d','From an abrasive encounter to a groove')
        a=c.axes(1,13,162.6,162.6/3.9)
        a.set_axis_off()
        a.imshow(d['scene'],interpolation='none',aspect='equal')
        for x,title in [(42,'Transmission through the supports'),(124,'Update of the surface profile')]:
            c.note(x,10,title,6.5,'center',True)
        c.note(42,4,'Impulse areas   →   band power   →   log RMS',6.9,'center')
        c.note(124,4,'Interference   →   removal   →   roughness',6.9,'center')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--build',type=Path,help='Fresh parent panels and Blender render from make_figures.py')
    args=parser.parse_args()
    out=args.out.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        raise ValueError('Use a new external folder for the rendered set')
    if subprocess.check_output(['git','-C',VENDOR,'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('Unexpected MyVis revision')
    for folder in ['images','renders','receipts','extensions']:
        (out/folder).mkdir(parents=True)
    shutil.copyfile(args.build/'scales/two_scales.png' if args.build else STORE/IMAGE,out/IMAGE)
    for tag,(_,height,*_) in SPECS.items():
        evidence=Inputs(tag,args.build)
        name='p2_'+tag
        result=Panels(FigureSpec(name,WIDTH,height),evidence).render(out/'extensions')
        result['outputs']['pdf']['path']='extensions/'+name+'.pdf'
        write(out/'receipts'/(name+'.json'),result)
        # Native PDF concatenation on one page at printed dimensions. No rasterisation.
        with pdf.open(evidence.original) as a, pdf.open(out/'extensions'/(name+'.pdf')) as b, pdf.open() as doc:
            r,t=a[0].rect,b[0].rect
            assert abs(r.width-t.width)<.05
            gap=2.5*72/25.4
            page=doc.new_page(width=r.width,height=r.height+gap+t.height)
            page.show_pdf_page(r,a,0)
            page.show_pdf_page(pdf.Rect(0,r.height+gap,t.width,r.height+gap+t.height),b,0)
            doc.save(out/'images'/(name+'.pdf'),garbage=4,deflate=True)
    recipe=[Path(__file__).with_name(s+'.py') for s in ['synthesis','two_scales','prediction_plates','render']]
    recipe.extend([RECIPE, ROOT/'images/blender'/('Grinding_contact.blend' if args.build else 'Two_scales.blend')])
    write(out/'manifest.json',{'schema':'autocam-sealed-publication-v1',
           'purpose':'Extended quantitative plates with retained parent vector panels and Blender schematic',
           'source_revision':'29070dcd3199b5cbcc60839c62fca51bfb13a90b','myvis_revision':REV,
           'recipe_sha256':{p.relative_to(ROOT).as_posix():digest(p) for p in recipe},
           'files':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}})


if __name__=='__main__':
    main()
