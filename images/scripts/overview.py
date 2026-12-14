"""Render Figure 1 from a Blender schematic and frozen P2 display values.

MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880, 164.6 x 170 mm.
Use a new destination in external scratch. See images/README.md for replay.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.image import imread
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from render import (ROOT, VENDOR, REV, WIDTH, RUNS, LOW, LOCK, PALETTE, STROKE,
                    BLUE, GOLD, GREY, LINE, INK, WHITE, Canvas, FigureRenderer,
                    FigureSpec, PublicationPlotter, Frozen, check, digest, write)

MECH = 'P2_mechanics_20261212T230418Z'
MECH_MANIFEST = '32dc5fbed17ca3935b9a4990cf33949362adc57dd2c39264e320fda1d752e952'
HERE = Path(__file__).resolve().parent
HEIGHT = 170
B, G = STROKE['blue'], STROKE['gold']
PALE, CREAM = PALETTE['blue_light'], PALETTE['gold_light']
# The darkest step adds neutral ink to the shared stroke for print contrast.
DEEP = tuple(.48 * np.array(to_rgb(B)))
RAMP = LinearSegmentedColormap.from_list('vibration', [PALE, BLUE, B, DEEP])


class Archive(Frozen):
    def __init__(self, scene):
        super().__init__({
            'inputs': ['polar', 'plot_pairs', 'error_components', 'simulation'],
            'passes': MECH + '/passes.csv',
            'schematic': 'renders/contact.png',
            'schematic_sha256': digest(scene),
            'map': 'Block numbers and pass order clockwise. Ra in nm. XYZ RMS logarithmic, recorded units.',
            'turns': 'Relative dB clipped to [-12,12] for display. Nominal phase, zero at right.',
            'frequency': 'Retained 1–3 kHz shape and detail pairs, each speed separately identified.',
            'prediction': 'Held-block MSE components in nm² on 195 later passes.',
            'shared_contact': 'Core block MAE on 259 pairs. Only Ra converted from µm to nm.'
        })
        self.scene = scene
        pin = RUNS / MECH / 'manifest.json'
        check(pin, MECH_MANIFEST)
        self.inputs[pin.parent/'passes.csv'] = json.loads(pin.read_bytes())['files']['passes.csv']

    def verify(self):
        super().verify()
        check(self.scene, self.spec['schematic_sha256'])

    def load(self):
        d = super().load()
        keys = [f'{i}-{j:02d}' for i in range(1, 17) for j in range(1, 21)]
        if [r['pass_key'] for r in d['passes']] != keys:
            raise ValueError('Unexpected archive sequence')
        if [r['pass_key'] for r in d['passes'] if not r['measured_ra_um']] != ['1-01']:
            raise ValueError('Unexpected pairing')
        if len(d['polar']) != 1728 or len(d['plot_pairs']) != 214:
            raise ValueError('Incomplete maps or spectral pairs')
        return d


class Plate(Canvas):
    """One millimetre-coordinate drawing layer with editable vector labels."""
    def __init__(self, fig):
        super().__init__(fig, HEIGHT)
        self.ax = self.axes(0, 0, WIDTH, HEIGHT)
        self.ax.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
        self.ax.set_axis_off()

    def note(self, x, y, s, size=6, align='left', bold=False, color=INK, **kw):
        self.ax.text(x, y, s, ha=align, va='center', fontsize=size, color=color,
                     weight='bold' if bold else 'normal', zorder=10, **kw)

    def heading(self, x, y, letter, title):
        PublicationPlotter.add_panel_label(self.ax, letter, x=x/WIDTH, y=y/HEIGHT,
                                           ha='left', va='center', transform=self.fig.transFigure)
        self.note(x+4.5, y, title, 7, bold=True)

    def line(self, coords, color=GREY, lw=.6, **kw):
        self.ax.plot(*zip(*coords), color=color, lw=lw, solid_capstyle='round', **kw)

    def rect(self, x, y, w, h, fill, edge='none', lw=.5, **kw):
        self.ax.add_patch(Rectangle((x,y), w, h, fc=fill, ec=edge, lw=lw, **kw))

    def poly(self, coords, fill, edge=GREY, lw=.55):
        self.ax.add_patch(Polygon(coords, fc=fill, ec=edge, lw=lw, joinstyle='round'))

    def arc(self, x, y, r, w, start, stop, color, edge='none', lw=0):
        self.ax.add_patch(Wedge((x,y), r, start, stop, width=w, fc=color, ec=edge, lw=lw))

    def scale(self, x, y, w, h, ticks):
        for i in range(96):
            self.rect(x+w*i/96, y, w/96+.03, h, RAMP(i/95))
        for p, label in ticks:
            self.line([(x+w*p, y), (x+w*p, y-.6)], B, .45)
            self.note(x+w*p, y-2.1, label, 5.6, 'center')

    def arrow(self, x, y, x2, y2, dashed=False):
        self.ax.annotate('', (x2,y2), (x,y), arrowprops=dict(
            arrowstyle='-|>', color=GREY, lw=.7, linestyle='--' if dashed else '-',
            mutation_scale=6, shrinkA=0, shrinkB=0))


def instruments(c):
    # Conceptual stylus and transducer symbols. The profile is schematic.
    c.poly([(68,152),(83,152),(83,155),(81.6,154.5),(80,155.2),(79,154.7),
            (78,155.1),(76.6,154.7),(75.5,154),(74.4,155.35),(72.4,154.8),
            (71,155.4),(69.5,154.6),(68,155.1)], PALE, B)
    c.poly([(74.1,157.6),(75.5,154.1),(76.9,157.6)], GOLD, G)
    c.poly([(74.1,157.6),(76.9,157.6),(81,161.4),(78.1,161.4)], BLUE, B)
    c.line([(69.1,159.6),(75,159.6)])
    c.arrow(75,159.6,69,159.6)
    c.note(86,159.5,'Stylus',6.7,bold=True)
    c.note(86,155.9,'Five sites per pass')
    c.note(86,152.4,'Roughness (nm)',color=GREY)
    # A sensor on the fixture, with a hypothetical transmission path.
    c.poly([(68,134.5),(80,134.5),(83,136.7),(71,136.7)],PALE,B)
    c.poly([(68,134.5),(80,134.5),(80,133),(68,133)],BLUE,B)
    c.poly([(80,133),(83,135.2),(83,136.7),(80,134.5)],B,B)
    c.rect(72,135.3,5.4,5.4,BLUE,B)
    c.poly([(72,140.7),(77.4,140.7),(79,142),(73.6,142)],PALE,B)
    c.poly([(77.4,135.3),(79,136.6),(79,142),(77.4,140.7)],B,B)
    c.ax.add_patch(Circle((74.7,138),1,fc=WHITE,ec=B,lw=.5))
    c.line([(79,139.7),(80,139.7),(81,140.2),(82,142.5),(83,143)],GREY,.9)
    c.note(86,142.5,'Accelerometer',6.7,bold=True)
    c.note(86,138.9,'5–10 kHz RMS')
    c.note(86,135.4,'Recorded units',color=GREY)


def top(c, scene, passes):
    c.heading(1,167.4,'a','Grinding a bearing outer ring')
    c.heading(66.5,167.4,'b','Surface finish and fixture vibration across block 3')
    c.ax.imshow(imread(scene), extent=(1,61,127.3,164.8), aspect='auto',
                interpolation='none', zorder=1)
    instruments(c)
    # Projected wheel/ring tangency in the 1600 × 1000 orthographic view.
    origin = (1+955*.0375, 164.8-344*.0375)
    c.line([origin,(47,147),(59.8,147)],WHITE,1.95)
    c.line([origin,(47,147),(59.8,147)],GREY,.67)
    c.ax.add_patch(Circle(origin,1.48,fc='none',ec=WHITE,lw=1.6,zorder=3))
    c.ax.add_patch(Circle(origin,1.48,fc='none',ec=INK,lw=.65,zorder=4))
    c.arrow(59.8,147,66.5,155)
    c.arrow(59.8,147,66.5,136,True)
    c.note(24.2,149.4,'Steel ring',6.3,'center',True)
    c.note(24.2,145.9,'214 mm OD',6,'center')
    c.line([(48.8,142.55),(45.3,136.9),(42.5,136.9)],GREY,.55)
    c.note(40,133.9,'CBN wheel',6.3,bold=True)
    c.note(40,130.4,'400 mm OD',6)
    c.note(1.1,136.5,'Fixture',6.3,bold=True)
    c.line([(5,138.8),(5,142.6),(10,146)],GREY,.5)
    c.ax.add_patch(Circle((10,146),.42,fc=WHITE,ec=GREY,lw=.4,zorder=3))
    rr = [r for r in passes if r['block_id']=='3']
    x = np.arange(1,21)
    for j, (y, lo, hi) in enumerate([(151.5,70,110),(134.3,0,.3)]):
        a = c.axes(115,y,42,10.8)
        a.axvspan(.5,5.5,fc=CREAM,ec='none')
        a.set(xlim=(.5,20.5), ylim=(lo,hi), yticks=[lo,(lo+hi)/2,hi])
        a.tick_params(axis='both',pad=1.7,length=1.8)
        if j==0:
            a.set_xticks([])
            a.plot(x,[1000*float(r['measured_ra_um']) for r in rr],color=DEEP,
                   marker='o',mfc=BLUE,mec=DEEP,mew=.45,ms=2.6,lw=.8)
        else:
            a.set_xticks([1,5,10,15,20])
            for key, marker, tone, face in zip('XYZ','os^',[GREY,B,G],[WHITE,BLUE,GOLD]):
                v = [float(r[key+'rms']) for r in rr]
                a.plot(x, v, marker=marker, mfc=face, mec=tone, color=tone, ms=2.35,
                       mew=.45, lw=.68)
                yy = {'X':136.2,'Y':140.2,'Z':144.2}[key]
                c.line([(157,134.3+v[-1]*36),(159.3,yy)],tone,.5)
                c.note(160,yy,key,6,bold=True)
    c.note(136,127.8,'Pass number',6,'center')
    c.rect(86,128.1,3,1.9,CREAM,G,.45)
    c.note(90.5,129,'Early passes')


def atlas(c, passes):
    c.heading(1,124,'c','The grinding campaign in archive order')
    cx, cy = 47.8, 78.2
    # The band with block IDs is innermost. Each block has a 1.6 degree gutter.
    at = lambda r, a: (cx+r*np.cos(np.deg2rad(a)),cy+r*np.sin(np.deg2rad(a)))
    for n in range(16):
        start, stop = 89.2-n*22.5, 68.3-n*22.5
        first = passes[n*20]
        disputed = n+1 in (7,8,9)
        c.arc(cx,cy,18.7,4.1,stop,start,GOLD if disputed else PALE)
        c.note(*at(16.6,(start+stop)/2),str(n+1),6.1,'center',True)
        c.arc(cx,cy,19.9,.9,stop,start,PALE)
        c.arc(cx,cy,19.9,.9,start-(start-stop)/4,start,CREAM,G,.26)
        for i,row in enumerate(passes[n*20:(n+1)*20]):
            da = (start-stop)/20
            angle = start-i*da
            for j,k in enumerate('XYZ'):
                v = float(row[k+'rms'])
                if not .005 <= v <= .4:
                    raise ValueError('RMS outside the shared colour scale')
                tone = RAMP(np.log(v/.005)/np.log(80))
                c.arc(cx,cy,24.25+j*4.15,3.96,angle-da,angle,tone,tone,.07)
            if row['measured_ra_um']:
                ra = 1000*float(row['measured_ra_um'])
                h = ra*10/400
                c.arc(cx,cy,33.1+h,h,angle-da+.12,angle-.12,G if disputed else DEEP)
            else:
                c.note(*at(34.9,angle-da/2),'×',6.5,'center',True)
        c.arc(cx,cy,33,.29,stop,start,G if disputed else B)
        if n%4==0:
            c.arc(cx,cy,43.4,.52,start-87.4,start-0.5,BLUE)
            c.note(*at(46.7,start-44.2),f"{float(first['wheel']):g} m/s",6.3,'center',True)
    # Inner key gives the same logarithmic scale to all three recorded channels.
    c.note(cx,cy+8.55,'320 passes',7,'center',True)
    c.note(cx,cy+4.85,'16 blocks of 20',6.2,'center')
    c.note(cx,cy+.45,'X  →  Y  →  Z',6.3,'center',True)
    c.note(cx,cy-3,'Inner to outer',5.8,'center',color=GREY)
    c.scale(cx-8.4,cy-6.55,16.8,1.65,[(0,'0.005'),(np.log(10)/np.log(80),'0.05'),(1,'0.4')])
    # Physical length key for the outer bars. No implicit angular measurement.
    c.note(1,117.4,'Roughness (nm)',6.3,bold=True)
    c.rect(1.7,103.1,1.1,10,DEEP)
    for nm in (0,200,400):
        y = 103.1+nm/40
        c.line([(3.4,y),(4.5,y)],GREY,.42)
        c.note(5.3,y,str(nm),5.7)
    c.note(94.9,116.7,'Wheel speed',6.3,'right',True)
    c.note(94.9,113.2,'Outer arc',5.8,'right',color=GREY)
    c.note(94.9,108.8,'Passes',6.3,'right',True)
    c.note(94.9,105.3,'1–20',6,'right',color=GREY)
    c.arrow(86,105.3,89.7,105.3)
    c.note(cx,cy+38.9,'1-01 unpaired',5.9,'center',color=GREY)
    c.rect(1,41.1,3.1,2.1,GOLD,G)
    c.note(5.5,41.9,'Blocks 7–9',6.1,bold=True)
    c.note(1,38.2,'Pairing disputed',6.1)
    c.note(94.9,41.9,'5–10 kHz RMS',6.1,'right',True)
    c.note(94.9,38.2,'Log colour scale',6.1,'right')


def turns(c, rows):
    c.heading(99,124,'d','Vibration over successive turns')
    for j,key in enumerate('XYZ'):
        xx = 119.3+17.6*j
        c.note(xx,118.4,key,6.3,'center',True)
        for pk, yy, turns in [('3-01',108.9,8), ('4-01',91.5,10)]:
            seq = [r for r in rows if r['pass_key']==pk and r['axis']==key]
            if len(seq)!=32*turns:
                raise ValueError('Unexpected turn count')
            if j==0:
                c.note(99.5,yy+1.7,pk,6.3,bold=True)
                c.note(99.5,yy-1.8,f"{float(seq[0]['workpiece_rpm']):g} rpm",5.8)
            step = 6.6/turns
            for r in seq:
                color = RAMP((float(r['relative_db'])+12)/24)
                c.arc(xx,yy,1.25+step*int(r['turn']),step,
                      float(r['start_deg']),float(r['end_deg']),color,color,.15)
            for i in range(1,turns):
                c.ax.add_patch(Circle((xx,yy),1.25+i*step,fc='none',ec=WHITE,lw=.18))
            c.line([(xx+1.25,yy),(xx+7.85,yy)],INK,.6)
            c.ax.add_patch(Circle((xx,yy),7.85,fc='none',ec=LINE,lw=.35))
    c.note(99.5,80.7,'Relative RMS (dB)',6)
    c.scale(122.5,80,37.4,1.7,[(0,'−12'),(.25,'−6'),(.5,'0'),(.75,'6'),(1,'12')])


def frequency(c, rows):
    c.heading(99,73.4,'e','Spectral similarity at 1–3 kHz')
    symbols = [('shape','Shape','o',BLUE,DEEP), ('detail','Detail','^',GOLD,G)]
    for i,(_,label,m,face,edge) in enumerate(symbols):
        x = 142.2+11.2*i
        c.ax.plot(x,73.4,marker=m,mfc=face,mec=edge,ms=3.8,mew=.5)
        c.note(x+1.8,73.4,label,5.8)
    c.note(133.4,36.9,'Speed-scaled correlation',6,'center')
    c.note(100.3,54.6,'Fixed correlation',6,'center',rotation=90)
    for i, (speed, name) in enumerate([('wheel','Wheel'),('rpm','Workpiece')]):
        xx = 107.7+30.75*i
        a = c.axes(xx,42.7,23.5,23.5)
        a.set(xlim=(-1,1),ylim=(-1,1),xticks=[-1,0,1],yticks=[-1,0,1])
        a.tick_params(pad=2.3,length=2.2)
        a.plot([-1,1],[-1,1],ls='--',color=LINE,lw=.65)
        for kind,_,m,face,edge in symbols:
            seq = [r for r in rows if r['kind']==kind and r['speed']==speed]
            a.plot([float(r['scaled']) for r in seq],[float(r['fixed']) for r in seq],
                   ls='none', marker=m,mfc=face,mec=edge,ms=2.55,mew=.39,alpha=.85)
        c.note(xx+11.75,69,f'{name} ({len(seq)} pairs)',6,'center')


def errors(c, rows):
    c.heading(1,31.5,'f','Roughness prediction on 195 later passes')
    c.rect(1.2,25.9,3.5,2.1,BLUE,B)
    c.note(6,26.95,'Squared block mean error',6.1)
    c.rect(35,25.9,3.5,2.1,CREAM,G)
    c.note(39.9,26.95,'Centred pass error',6.1)
    c.note(93.5,27,'MAE (nm)',6,'right',True)
    start = 27
    for j,(key,name) in enumerate([('base','Progression'),('high','+ Early 5–10 kHz'),('nested','+ Early selected band')]):
        r = next(row for row in rows if row['split']=='block' and row['model']==key)
        yy = 21.7-5.7*j
        c.note(1,yy,name,6)
        x = start
        for k, fill, edge in [('bias2',BLUE,B),('within',CREAM,G)]:
            v = float(r[k])
            c.rect(x,yy-1.95,.655*v,3.9,fill,edge,.45)
            c.note(x+.655*v/2,yy,f'{v:.2f}',5.9,'center')
            x += .655*v
        c.note(93.5,yy,f"{float(r['mae']):.3f}",6.3,'right',True)
    c.line([(start,7.2),(start+.655*82,7.2)],GREY)
    for v in (0,20,40,60,80):
        x = start+.655*v
        c.line([(x,6.4),(x,7.2)],GREY,.45)
        c.note(x,5,str(v),5.6,'center')
    c.note(53,1.7,'Mean squared error (nm²)',6.1,'center')


def contact(c, rows):
    c.heading(99,31.5,'g','Shared contacts over 259 paired passes')
    for i,(name,fill,edge) in enumerate([('Progression',BLUE,B),('Shared contacts',GOLD,G)]):
        x = 99.6+25*i
        c.rect(x,25.9,3.5,2.1,fill,edge)
        c.note(x+4.8,27,name,6.1)
    for j,(k, label, vmax) in enumerate([('Roughness (nm)', 'Ra', 10), ('Log vibration RMS', 'V', .4)]):
        x=100+33.5*j
        c.note(x+14.5,21.9,k,6.4,'center',True)
        for i,(model,fill,edge) in enumerate([('progress',BLUE,B),('joint',GOLD,G)]):
            row = next(r for r in rows if r['outcome']==label and r['model']==model and
                       r['scope']=='core' and r['split']=='block')
            val = float(row['mean'])*(1000 if label=='Ra' else 1)
            y = 17.1-5.4*i
            w = 29*val/vmax
            c.rect(x,y-1.95,w,3.9,fill,edge,.45)
            c.note(x+w/2,y,f'{val:.3f}',6.1,'center')
        c.line([(x,8),(x+29,8)],GREY)
        for f in (0,.5,1):
            xx = x+29*f
            c.line([(xx,8),(xx,7.2)],GREY,.45)
            c.note(xx,5.8,f'{vmax*f:g}',5.6,'center')
    c.note(131,1.7,'Mean absolute error',6.1,'center')


class Overview(FigureRenderer):
    def draw(self, fig, data):
        sheet = Plate(fig)
        top(sheet, self.evidence.scene, data['passes'])
        atlas(sheet, data['passes'])
        turns(sheet, data['polar'])
        frequency(sheet, data['plot_pairs'])
        errors(sheet, data['error_components'])
        contact(sheet, data['simulation'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--scene', required=True, type=Path)
    args = parser.parse_args()
    out = args.destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error('Use a new external staging directory')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'], text=True).strip()!=REV:
        raise ValueError('Unexpected MyVis revision')
    if subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain','--untracked-files=no']):
        raise ValueError('Modified MyVis checkout')
    (out/'renders').mkdir(parents=True)
    (out/'receipts').mkdir()
    scene = out/'renders/contact.png'
    shutil.copyfile(args.scene, scene)
    receipt = Overview(FigureSpec('p2_overview', WIDTH, HEIGHT), Archive(scene)).render(out/'images')
    receipt['outputs']['pdf']['path'] = 'images/p2_overview.pdf'
    write(out/'receipts/overview.json', receipt)
    write(out/'manifest.json', {
        'schema':'autocam-sealed-publication-v1',
        'purpose':'Figure 1. Blender schematic and retained P2 observations. Display only.',
        'source_revision':'45e94c8e62abc003683e086fff203e3a63588d28',
        'myvis_revision':REV, 'source_manifests':{MECH:MECH_MANIFEST, LOW:LOCK[LOW]},
        'recipe_sha256':{n:digest(HERE/n) for n in
                         ('overview.py','overview_scene.py','render.py','visual_specs.json')},
        'files':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}
    })


if __name__ == '__main__':
    main()
