"""Article pipeline and 16:9 overview, using only sealed imagery and saved results.

From the project root use python -B images/nc/pipeline.py <new external directory>.
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880. All dimensions in mm.
No model is fitted, solved or rerun. The two Blender renders illustrate geometry.
The separate landscape graphic retains a sampled FEM solution and polar maps.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.image import imread
from matplotlib.patches import Circle, Wedge, Polygon
import numpy as np

from render import (Canvas, FigureRenderer, FigureSpec, IFigureEvidence,
                    ROOT, MYVIS, REV, W, P, S, K, G, L, WHITE,
                    SOURCE, subset, single, floats, forecast)

COMMIT = '15eace03d8fa5a2d356b4b5e52b7f6cc13c3926c'
ILLUSTRATIONS = {
    'apparatus': ('P2_displays_v1', 'images/setup/grinding_zone_wide.png'),
    'contact': ('P2_overview_v1', 'renders/contact.png'),
    'grain': ('P2_study_v1', 'renders/f21.png'),
}
TABLES = {
    '5.passes': ('evidence/runs/P2_mechanics_20261212T230418Z/passes.csv', {}),
    '15.polar': ('evidence/neutral/polar.csv', dict(pass_key='3-01')),
    '7.field': (SOURCE['files']['7.field']['path'], {}),
    '12.changes': (SOURCE['files']['12.changes']['path'],
                   dict(scope='core', advance='0.02', outcome='Ra')),
    '18.summary': (SOURCE['files']['18.summary']['path'],
                   dict(learner='ridge', seed='fixed', design='nested', control='base', metric='mae_nm')),
    '19.summary': (SOURCE['files']['19.summary']['path'],
                   dict(cohort='core', split='block', scenario='reference', control='flat')),
    '24.inspection_schedule': (SOURCE['files']['24.inspection_schedule']['path'],
                               dict(scope='core', split='forward', percentile='90', budget='late3',
                                    learner='ridge', seed='fixed', clock='earlyClock', rule='first')),
}
BLUE = tuple(.57*np.array(to_rgb(S['blue'])))
RAMP = LinearSegmentedColormap.from_list('RMS', [P['blue_light'], P['blue'], S['blue'], BLUE])
HEIGHT = {'pipeline': 170, 'landscape': W * 9/16}


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


class Archive(IFigureEvidence):
    """Bind the actual CSV, field and raster bytes to an immutable source tree."""
    def __init__(self, stem):
        self.stem = stem
        self.sources = {k: dict(evidence=f'EVD-{int(k.split(".")[0]):03}', path=p, filters=f)
                        for k, (p, f) in TABLES.items()
                        if k not in ({'15.polar','7.field'} if stem == 'pipeline' else {'5.passes'})}
        for key, (folder, asset) in ILLUSTRATIONS.items():
            base = 'evidence/runs/' + folder + '/'
            self.sources[key] = dict(path=base+asset, filters={}, manifest=base+'manifest.json')
            self.sources[key+'.manifest'] = dict(path=base+'manifest.json', filters={})
        tree = subprocess.check_output(['git', 'ls-tree', '-r', COMMIT, '--',
                                        *(v['path'] for v in self.sources.values())],
                                       cwd=ROOT, text=True)
        pins = {line.split('\t')[1]: line.split()[2] for line in tree.splitlines()}
        for info in self.sources.values():
            p = info['path']
            info.update(blob=pins[p], sha256=digest(p))

    def verify(self):
        for info in self.sources.values():
            p = info['path']
            raw = (ROOT/p).read_bytes()
            blob = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
            if blob != info['blob'] or digest(p) != info['sha256']:
                raise ValueError('Unexpected source ' + p)
        for key, (_, asset) in ILLUSTRATIONS.items():
            item = self.sources[key]
            manifest = json.loads((ROOT/item['manifest']).read_bytes())
            if manifest['files'][asset] != item['sha256']:
                raise ValueError('Unexpected illustration ' + key)

    def load(self):
        data = {}
        for k, v in self.sources.items():
            path = ROOT / v['path']
            if path.suffix == '.csv':
                with path.open(encoding='utf-8-sig', newline='') as f:
                    data[k] = subset(csv.DictReader(f), **v['filters'])
                if not data[k]:
                    raise ValueError('Empty row selection '+k)
            elif path.suffix == '.npz':
                with np.load(path, allow_pickle=False) as z:
                    data[k] = {name: z[name] for name in ('x','y','ux','uy','angle')}
            elif path.suffix == '.png':
                data[k] = dict(path=v['path'], sha256=v['sha256'])
        if '5.passes' in data:
            rows = data['5.passes']
            assert [r['pass_key'] for r in rows] == [
                f'{b}-{p:02d}' for b in range(1,17) for p in range(1,21)]
            assert [r['pass_key'] for r in rows if not r['measured_ra_um']] == ['1-01']
        return data

    def provenance(self):
        files = ('images/nc/pipeline.py', 'images/nc/render.py', 'images/nc/sources.json')
        visual = ('Run 3 pass 1 nominal turns, 32 sectors per turn. Field c84, ×600 in-plane '
                  'deformation, arrows show load locations. ' if self.stem == 'landscape' else
                  'Stylus and wheel icons are schematic. Run 3 traces. Campaign in archive order '
                  'with 320 three-axis recordings and 319 roughness means. ')
        return dict(myvis_revision=REV, commit=COMMIT, sources=self.sources,
                    recipe_sha256={p:digest(p) for p in files},
                    notes=visual+'Original work zone photograph and two Blender illustrations. '
                          '5–10 kHz RMS in recorded units. '
                          'Ridge MAE for forecasts of passes 6–20. Primary population excludes 7–9. '
                          'Separate 1–3 kHz transmission comparison in 13 run holdouts. '
                          'Early minus late median roughness change at 2% advance, µm × 1000. '
                          'Early-clock ridge inspection schedules in seven later runs, 3 per run, '
                          'first exceedance with the training 90th percentile. Exchange is proposed.')


def picture(c, d, name, x, y, width):
    image = imread(ROOT / d[name]['path'])
    h = width * image.shape[0]/image.shape[1]
    c.ax.imshow(image, extent=(x, x+width, y+h, y), interpolation='none', aspect='auto', zorder=0)


def arc(c, x, y, r, w, a, b, color, border='none', lw=.14):
    # The canvas uses top-down distances. Preserve ordinary polar angles in the data.
    c.ax.add_patch(Wedge((x,y), r, -b, -a, width=w, fc=color, ec=border, lw=lw))


def gradient(c, x, y, width):
    c.ax.imshow(np.linspace(0,1,256)[None,:], extent=(x,x+width,y+.9,y-.9),
                interpolation='bilinear', aspect='auto', cmap=RAMP, vmin=0, vmax=1)


def arrow(c, origin, tip, colour=G):
    c.ax.annotate('',tip,origin,
                  arrowprops=dict(arrowstyle='-|>',color=colour,lw=.75,mutation_scale=7,
                                  shrinkA=0,shrinkB=0))


def decisions(c):
    # Context only. These icons contain no measured profile or dressing trial.
    c.panel(1,4,'a','')
    outline = [(6,10),(8,9),(9,9.6),(10,8.8),(11,10),(12,9.4),(13,9.8),
               (14,9.2),(15,10.3),(16,9.1),(18,10),(20,8.9),(22,9.9)]
    c.ax.add_patch(Polygon(outline+[(22,12.5),(6,12.5)],fc=P['blue_light'],ec='none'))
    c.line(outline, BLUE, .8)
    c.ax.add_patch(Polygon([(8,2),(14,6.2),(14,9.2),(12.2,7.1),(6.8,3.8)],
                           fc=P['gold'],ec=K,lw=.65))
    arrow(c,(15,4),(21,4))
    c.text(25,4,'When should we inspect the ring?',size=7,bold=True)
    c.text(25,9.6,'A forecast could help select a pass for inspection.')
    for r,colour in [(5.4,P['gold']),(4.35,P['blue_light']),(1.5,WHITE)]:
        c.ax.add_patch(Circle((90,7),r,fc=colour,ec=BLUE,lw=.64))
    c.ax.add_patch(Polygon([(95.5,7),(98.2,5.2),(101.5,5.2),(101.5,8.8),(98.2,8.8)],
                           fc=P['neutral_light'],ec=K,lw=.65))
    c.line([(98.2,5.2),(98.2,8.8)],G)
    c.text(105,4,'Should we dress the wheel?',size=7,bold=True)
    c.text(105,9.6,'Which surface retains the history of cutting?')
    c.line([(1,14),(163.5,14)],L,.55)


def apparatus(c, d):
    c.panel(1,18,'b','External plunge grinding')
    c.text(54,18,'Fixture vibration during cutting',bold=True,size=7)
    c.text(119,18,'Surface after grain contact',bold=True,size=7)
    picture(c,d,'apparatus',1,21.5,49.5)
    picture(c,d,'contact',54,21.5,53)
    picture(c,d,'grain',117,21,46)
    for x,y,label,tx,ty in [(67.8,22,'Sensor',58.7,26.5),
                            (75,38,'Ring',82.3,44.7),
                            (93.7,53.3,'CBN wheel',97.4,44.5),
                            (124,25,'Grain',136,32),
                            (155,53,'Groove',134.2,43)]:
        c.text(x,y,label,'center',size=6.4)
        c.line([(x,y+1.5*np.sign(ty-y)),(tx,ty)],K,.55)
        c.point(tx,ty,ms=2.2)
    # Enlarged grain contact at the common tangent, visible in the apparatus schematic.
    c.ax.add_patch(Circle((85.6,33.1),2.3,fc='none',ec=K,lw=.8))
    c.line([(87.9,33.1),(112,33.1),(117,36.5)],K,.6,'--')


def traces(c, rows):
    c.panel(85,60,'d','Measurements before and after pass 5 in run 3')
    c.text(104,65.2,'Early passes','center',size=6.4)
    c.text(135,65.2,'Future passes','center',size=6.4)
    for n, channels in enumerate([['measured_ra_um'],list('XYZ')]):
        a = c.axis(96.5,68+15.3*n,61.5,12.5)
        a.set(xlim=(.5,20.5),xticks=[] if not n else [1,5,10,15,20],
              yticks=([75,90,105],[0,.15,.3])[n],ylim=((70,110),(0,.30))[n])
        a.axvspan(.5,5.5,color=P['gold_light'],lw=0)
        a.axvline(5.5,ls='--',color=G,lw=.6)
        c.text(86.8,74.2+15.3*n,('Rₐ (nm)','RMS')[n],'center',size=6.2,rotation=90)
        for j, channel in enumerate(channels):
            values = floats(rows,channel+'rms' if n else channel,1 if n else 1000)
            tone,symbol,fill = [(K,'o',K),(BLUE,'s',WHITE),(S['gold'],'^',P['gold'])][j]
            a.plot(range(1,21),values,color=tone,marker=symbol,lw=.72,
                   mec=tone,mfc=fill,mew=.52,ms=2.8)
            if n:
                y = [93.2,89.4,85.4][j]
                c.line([(156.46,95.8-values[-1]*12.5/.30),(160,y)],tone,.6)
                c.text(161,y,channel,bold=True,size=6.1)
    c.text(127,102,'Pass number','center',size=6.2)


def campaign(c, rows):
    """Clockwise archive order, preserving all 960 amplitudes and 319 roughness means."""
    c.panel(1, 60, 'c', 'Sixteen runs of 20 passes in archive order')
    cx, cy = 40.5, 99
    def at(r, angle):
        a = np.deg2rad(angle)
        return cx+r*np.cos(a), cy-r*np.sin(a)
    for n in range(16):
        start, stop = 89.2-n*22.5, 68.3-n*22.5
        disputed = 7 <= n+1 <= 9
        arc(c,cx,cy,15.7,3.7,stop,start,P['gold'] if disputed else P['blue_light'])
        c.text(*at(13.85,(start+stop)/2),str(n+1),'center',size=6,bold=True)
        arc(c,cx,cy,16.85,.9,start-(start-stop)/4,start,P['gold_light'],K,.35)
        for i,r in enumerate(rows[n*20:n*20+20]):
            step = (start-stop)/20
            a = start-i*step
            for j,k in enumerate('XYZ'):
                v = float(r[k+'rms'])
                assert .005 <= v <= .4
                tone = RAMP(np.log(v/.005)/np.log(80))
                arc(c,cx,cy,20.45+3.36*j,3.17,a-step,a,tone,tone,.07)
            if r['measured_ra_um']:
                length = float(r['measured_ra_um'])*20
                arc(c,cx,cy,27.65+length,length,a-step+.10,a-.10,G if disputed else BLUE)
            else:
                c.text(*at(29.1,a-step/2),'×','center',bold=True)
        arc(c,cx,cy,27.6,.31,stop,start,K)
        if n%4==0:
            arc(c,cx,cy,35.95,.45,start-87.4,start-.5,P['blue'])
            v = float(rows[20*n]['wheel'])
            assert set(floats(rows[20*n:20*(n+4)],'wheel')) == {v}
            c.text(*at(38.7,start-44.2),f'{v:g} m/s','center',bold=True,size=6.1)
    c.text(cx,cy-6.2,'X   Y   Z','center',bold=True,size=7)
    c.text(cx,cy-2.6,'Inner to outer','center',size=6.1)
    gradient(c,cx-8,cy+1.2,16)
    for v,label in [(.005,'0.005'),(.05,'0.05'),(.4,'0.4')]:
        px = cx-8+16*np.log(v/.005)/np.log(80)
        c.line([(px,cy+2.1),(px,cy+2.95)],G,.45)
        c.text(px,cy+4.7,label,'center',size=5.7)
    c.text(1,65.1,'Rₐ (nm)',bold=True,size=6.2)
    c.rect(1.5,68,1.2,8,BLUE)
    for value in (0,200,400):
        y = 76-value/50
        c.line([(3.3,y),(4.2,y)],K,.5)
        c.text(5,y,str(value),size=5.8)
    c.text(80,65.1,'Wheel speed','right',bold=True,size=6.2)
    c.text(80,68.8,'Outer arc','right',size=6.1)
    c.rect(1,129.3,3,2.2,P['gold'],G)
    c.text(5.1,130.5,'Runs 7–9',bold=True,size=6.2)
    c.text(1,134.4,'Disputed pairing',size=6.2)
    c.text(80,130.5,'5–10 kHz RMS','right',bold=True,size=6.2)
    c.text(80,134.4,'Log colour scale','right',size=6.2)


def polar(c, rows, x, y, radius, gap):
    for j, axis in enumerate('XYZ'):
        cx = x+gap*j
        c.text(cx,y-radius-2.6,axis,'center',bold=True)
        items = subset(rows, axis=axis)
        assert len(items) == 8*32 and {(int(r['turn']),int(r['bin'])) for r in items} == {
            (i,jj) for i in range(1,9) for jj in range(32)}
        step = (radius-1.2)/8
        for r in items:
            tone = RAMP(np.clip((float(r['relative_db'])+12)/24,0,1))
            arc(c,cx,y,1.2+step*int(r['turn']),step,float(r['start_deg']),
                float(r['end_deg']),tone,tone,.14)
        for i in range(1,8):
            c.ax.add_patch(Circle((cx,y),1.2+i*step,fc='none',ec=WHITE,lw=.18))
        c.line([(cx+1.2,y),(cx+radius,y)],K,.6)
        c.ax.add_patch(Circle((cx,y),radius,fc='none',ec=G,lw=.36))


def prediction(c,d):
    c.panel(85,107,'e','Can early vibration improve the forecast?')
    c.text(85,113,'Settings, progression and timing',size=6.2)
    c.text(85,119.3,'Add vibration from passes 1–5',size=6.2)
    c.line([(118,113),(120,113),(120,119.3),(118,119.3)],G,.64)
    arrow(c,(120,116),(124,116))
    c.text(132,114,'Fit on other','center',bold=True,size=6.2)
    c.text(132,118,'runs','center',bold=True,size=6.2)
    arrow(c,(140,116),(145,116))
    c.text(155,114,'Forecast Rₐ','center',bold=True,size=6.2)
    c.text(155,118,'passes 6–20','center',size=6.2)
    c.text(85,125.5,'Withhold one run or one workpiece speed, or forecast later runs.')
    s = d['18.summary']
    assert (float(forecast(s)['gain'])>0 and float(forecast(s,split='rpm')['gain'])>0
            and float(forecast(s,scope='all')['gain'])<0)
    c.text(85,130.1,'Vibration reduced ridge error in run and speed tests across 13 runs.')
    c.text(85,134.7,'The run result reversed when all 16 runs were included.')


def field(c, data, cx, cy, radius):
    """Plot saved samples without reconstructing the original FEM connectivity."""
    x,y,ux,uy,angles = (data[k] for k in ('x','y','ux','uy','angle'))
    assert x.shape == y.shape == ux.shape == uy.shape == (13,721)
    scale = radius/118
    xx,yy = cx+scale*(x+600*ux),cy-scale*(y+600*uy)
    # Uniform fill: shape alone encodes displacement of the sampled annulus.
    for a,b,color in [(xx[-1],yy[-1],P['blue']), (xx[0],yy[0],WHITE)]:
        c.ax.fill(a,b,fc=color,ec=BLUE,lw=.5)
    c.line(list(zip(cx+scale*x[-1],cy-scale*y[-1])),G,.45,'--')
    for phi in angles:
        j = round(np.rad2deg(phi)*2) % 720
        centre = np.array([xx[-1,j], yy[-1,j]])
        normal = np.array([np.cos(phi),-np.sin(phi)])
        c.ax.annotate('', centre+.3*normal, centre+(4 if j == 0 else 2.2)*normal,
                      arrowprops=dict(arrowstyle='-|>', lw=.55, mutation_scale=4.5,
                                      color=K, shrinkA=0, shrinkB=0))
    c.text(cx,cy-1.5,'FEM','center',bold=True)
    c.text(cx,cy+2,'×600','center',size=6)


def checks(rows):
    a, b = [subset(rows,design=k) for k in ('base','nested')]
    for cohort in (a,b):
        assert len(cohort)==105 and len(set(r['block'] for r in cohort))==7
        assert len(subset(cohort,selected=1))==21
        assert {int(r['position']) for r in subset(cohort,selected=1)}=={8,13,18}
    positions = [{r['pass_key'] for r in subset(cohort,selected=1)} for cohort in (a,b)]
    assert positions[0]==positions[1]
    return len(positions[0])


def physical(c,d):
    # Two independent comparisons concern different observables.
    c.line([(1,138.2),(163.5,138.2)],L,.55)
    c.panel(1,142.5,'f','Which measured patterns do the physical models reproduce?')
    s, = d['19.summary']
    r = single(d['12.changes'],first=2)
    assert float(s['structural_db'])>float(s['control_db'])
    assert float(r['observed'])<float(r['predicted'])<0
    for y,name,test,result in [
            (148.3,'Vibration spectrum','Can ring dynamics explain the peaks?',
             'Flat transmission gave smaller errors than the ring FEM.'),
            (154.1,'Surface finish','Do grain contacts sustain smoothing?',
             'The model missed much of the decline after pass 1.')]:
        c.text(1,y,name,bold=True)
        arrow(c,(27,y),(33,y))
        c.text(36,y,test)
        arrow(c,(83,y),(89,y))
        c.text(92,y,result)
    n = checks(d['24.inspection_schedule'])
    c.line([(1,157.5),(163.5,157.5)],L,.55)
    c.text(1,161.8,'Inspection',bold=True,size=7)
    c.text(1,166.4,f'With or without vibration, the rule scheduled the same {n} checks.')
    c.text(85,161.8,'Wheel dressing',bold=True,size=7)
    c.text(85,166.4,'To separate ring and wheel history, test a new ring on the same wheel.')


class Pipeline(FigureRenderer):
    def draw(self, fig, d):
        c = Canvas(fig,HEIGHT['pipeline'])
        decisions(c)
        apparatus(c,d)
        traces(c,d['5.passes'][40:60])
        campaign(c,d['5.passes'])
        prediction(c,d)
        physical(c,d)


class Landscape(FigureRenderer):
    """Standalone reading order, with the article's scales and primary comparisons."""
    def draw(self, fig, d):
        c = Canvas(fig,HEIGHT['landscape'])
        c.text(1,3,'What can vibration reveal about surface formation in grinding?',bold=True,size=7)
        c.line([(1,6.6),(163.6,6.6)],G,.65)
        c.text(1,11,'Measure a bearing ring',bold=True,size=7)
        c.text(57,11,'Forecast later roughness',bold=True,size=7)
        c.text(112,11,'Test physical explanations',bold=True,size=7)
        picture(c,d,'apparatus',1,15,47.8)
        picture(c,d,'contact',1,49,47.8)
        c.text(19,65,'Ring','center',size=6.3)
        c.line([(21.8,65.5),(27,69.8)],K,.55)
        c.text(37,77.2,'CBN wheel','center',size=6.3)
        c.line([(37,75.7),(41,70)],K,.55)
        c.text(1,84,'Fixture vibration during cutting',size=6.4)
        c.text(1,88,'Stylus roughness after each pass',size=6.4)
        c.text(57,16,'5–10 kHz, eight turns in run 3, pass 1',size=6.2)
        polar(c,d['15.polar'],64,28.8,7.2,17)
        c.text(57,39.4,'dB',size=6)
        gradient(c,68,39.4,30)
        for x,v in [(64,'−12'),(83,'0'),(102,'12')]:
            c.text(x,39.4 if v!='0' else 42.5,v,'center',size=6)
        c.text(57,48,'Forecast passes 6–20 from passes 1–5',bold=True)
        c.text(57,53,'Ridge error before and after adding vibration',size=6.2)
        for i,(label,scope) in enumerate([('13 runs','core'),('All 16','all')]):
            r=forecast(d['18.summary'],scope=scope)
            c.text(57,58+i*5,label)
            c.text(105,58+i*5,f"{float(r['reference']):.2f} → {float(r['value']):.2f} nm",'right',bold=True)
        c.text(57,68,'Mean absolute error, one run held out',size=6.2)
        c.text(57,72.5,'Three runs have disputed pairings.',size=6.2)
        n = checks(d['24.inspection_schedule'])
        c.text(57,80,f'Same {n} checks with or without vibration',bold=True)
        c.text(57,84,'Seven later runs, three checks per run',size=6.2)
        c.text(57,88,'Training threshold at the 90th percentile',size=6.2)
        field(c,d['7.field'],123.1,27.3,9.5)
        s, = d['19.summary']
        c.text(136.3,19,'Spectrum, 1–3 kHz',bold=True,size=6.1)
        c.text(136.3,24,'Mean absolute error',size=6.1)
        c.text(136.3,29,f"Ring  {float(s['structural_db']):.2f} dB",size=6.2)
        c.text(136.3,34,f"Flat   {float(s['control_db']):.2f} dB",size=6.2)
        picture(c,d,'grain',111,42,23.7)
        r=single(d['12.changes'],first=2)
        c.text(136.3,43,'Roughness drop',bold=True,size=6.1)
        c.text(136.3,48,'After pass 1',size=6.1)
        c.text(136.3,53,f"Data  {float(r['observed'])*-1000:.2f} nm",size=6.2)
        c.text(136.3,58,f"Grain  {float(r['predicted'])*-1000:.2f} nm",size=6.2)
        c.text(112,64,'13 runs, median decrease in roughness',size=6.2)
        c.text(112,68,'Passes 2–5 versus 16–20, 2% advance',size=6.2)
        c.text(112,76,'Ring smoothing or wheel conditioning?',bold=True,size=6.3)
        c.text(112,80,'Both can give the same exponential decay.',size=6.2)
        c.text(112,84,'A proposed test replaces only the ring',size=6.2)
        c.text(112,88,'to separate their predictions.',size=6.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    out = parser.parse_args().destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error('Use a new external staging directory')
    git = ['git','-C',str(MYVIS)]
    if (subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()!=REV or
            subprocess.check_output(git+['status','--porcelain','--untracked-files=no'])):
        raise ValueError('Unexpected MyVis checkout')
    for name, renderer in [('pipeline',Pipeline),('landscape',Landscape)]:
        receipt = renderer(FigureSpec(name,W,HEIGHT[name]),Archive(name)).render(out)
        receipt['outputs']['pdf']['path'] = name+'.pdf'
        (out/(name+'.json')).write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',
                                       encoding='utf-8',newline='\n')
        print(name,receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
