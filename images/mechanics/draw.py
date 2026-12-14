"""Illustrated equation examples and held-out tests. No modelling or fitting.

Run python -B images/mechanics/draw.py FRESH_DIRECTORY. Copy the approved
PDFs and receipts into images/mechanics. Keep input hashes in sources.json.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.image import imread
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILE = '17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880'
sys.path.insert(0, str(ROOT / 'vendor/myvis'))
from src.abstract.figure_interface import IFigureEvidence
from src.visualization.figure_contract import FigureRenderer, FigureSpec
from src.visualization.plot_engine import NATURE_TOKENS as T, PublicationPlotter

P, S = T['palette'], T['palette_strokes']
K, G, L = T['text_color'], T['muted_color'], T['keyline_color']
B, A = S['blue'], S['gold']
W = 164.6
SOURCES = json.loads((HERE / 'sources.json').read_bytes())
PLATES = {
    'contact': (89, 'ring grain field.npz loads.npz transients.npz forces.csv response.csv'),
    'history': (57, 'trajectories.csv h1_scores.csv'),
    'transmission': (53, 'spectral_differences.csv summary.csv'),
    'inheritance': (65, 'sections.npy h3_scores.csv'),
}


def path(name):
    return ROOT / SOURCES[name]['path']


def rows(name, **where):
    with path(name).open(encoding='utf8', newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in where.items())]


def one(name, **where):
    item, = rows(name, **where)
    return item


def series(records, key):
    return np.array([float(r[key]) for r in records])


class Evidence(IFigureEvidence):
    def __init__(self, stem):
        self.stem = stem
        self.names = PLATES[stem][1].split()

    def provenance(self):
        return {'revision': PROFILE, 'inputs': {k: SOURCES[k] for k in self.names}}

    def verify(self):
        for name in self.names:
            if sha256(path(name).read_bytes()).hexdigest() != SOURCES[name]['sha256']:
                raise ValueError('Input changed: ' + name)

    def load(self):
        if self.stem == 'contact':
            with np.load(path('field.npz')) as u, np.load(path('loads.npz')) as forces:
                static = forces['c84'][:, 0]
                assert np.allclose(u['load'], forces['c84'][0]) and len(static) == 64
                # Outermost sampled radius. Expand the elastic displacement only.
                rim = np.stack([u[k][-1] for k in ('x', 'y')])
                disp = np.stack([u[k][-1] for k in ('ux', 'uy')])
                inner = np.stack([u[k][0] for k in ('x', 'y')])
                inner_disp = np.stack([u[k][0] for k in ('ux', 'uy')])
            assert np.allclose(np.hypot(*rim), 106.98)
            with np.load(path('transients.npz')) as t:
                mixed, round_ring = t['r9'][-512:, 1, 0], t['r0'][-128:, 1, 0]
            assert np.isclose(static.max(), float(one('forces.csv', key='c84')['maximum']))
            r = one('response.csv', key='r9', depth='30')
            assert r['rpm'] == '80' and r['n'] == '512'
            return dict(rim=rim, disp=disp, inner=inner, inner_disp=inner_disp, static=static, mixed=mixed, round=round_ring,
                        amplitude=[float(r[k]) for k in ('static', 'dynamic')])
        if self.stem == 'history':
            records = rows('trajectories.csv', scope='core', split='block', block='3')
            data = {}
            for method in ('ring', 'ridge_nested'):
                r = sorted([row for row in records if row['method'] == method],
                           key=lambda item: int(item['position']))
                assert [int(v['position']) for v in r] == list(range(6, 21))
                obs = series(r, 'observed_centred_nm')
                assert np.allclose(data.setdefault('obs', obs), obs)
                data[method] = series(r, 'predicted_centred_nm')
            primary = rows('h1_scores.csv', scope='core', reference='zero')
            data['scores'] = [[float(next(r['value'] for r in primary if
                                    r['method'] == method and r['split'] == split))
                               for split in ('block', 'rpm')] for method in
                              ('ring', 'turns', 'ridge_nested', 'forest_nested', 'lightgbm_nested')]
            return data
        if self.stem == 'transmission':
            r = rows('spectral_differences.csv', scenario='reference', cohort='core',
                     split='block', block='3')
            assert np.array_equal(series(r, 'hz'), np.arange(1000, 3001))
            scores = []
            for split in ('block', 'rpm'):
                vals = [one('summary.csv', cohort='core', scenario='reference', split=split,
                            candidate='structural', control=c) for c in ('flat', 'zero')]
                scores.append([float(vals[0]['candidate_db'])] + [float(v['control_db']) for v in vals])
            return dict(curves=[series(r, k + '_delta_db') for k in ('measured', 'structural', 'flat')],
                        scores=np.array(scores).T)
        profiles = np.load(path('sections.npy'))[:, :2, :400] * 1000
        assert profiles.shape == (3, 2, 400)
        vals = []
        for outcome in ('Ra', 'V'):
            for metric in ('mean_sq', 'centred_mse'):
                r = one('h3_scores.csv', scope='core', split='block', reference='progress',
                        outcome=outcome, metric=metric)
                assert r['pairs'] == '259'
                vals.append([float(r['control']), float(r['joint'])])
        return dict(profiles=profiles, scores=vals)


class Plate(FigureRenderer):
    def draw(self, fig, data):
        fig.set_layout_engine('none')
        self.f = fig
        self.h = self.spec.height_mm
        getattr(self, self.spec.stem)(data)

    def ax(self, x, y, w, h):
        return self.f.add_axes([x/W, y/self.h, w/W, h/self.h])

    def text(self, x, y, label, ha='left', size=7, **kw):
        self.f.text(x/W, y/self.h, label, ha=ha, va='center', fontsize=size, **kw)

    def head(self, ax, x, y, letter, title):
        PublicationPlotter.add_panel_label(ax, letter, x=x/W, y=y/self.h,
            transform=self.f.transFigure, ha='left', va='center')
        self.text(x+5, y, title, weight='bold')

    def art(self, name, y, letter, title):
        a = self.ax(.5, y, 44, 33)
        a.set_axis_off()
        a.imshow(imread(path(name)), interpolation='none')
        self.head(a, .5, y+36.5, letter, title)

    def contact(self, d):
        self.art('ring', 49, 'c', 'External wheel contact')
        a = self.ax(51, 50, 42, 32)
        a.set_axis_off()
        a.set_aspect('equal')
        self.head(a, 50, 85.5, 'd', 'Elastic response at 0°')
        a.plot(*d['rim'], ls='--', lw=.7, color=G)
        x, y = d['rim'] + 600*d['disp']
        a.fill(x, y, color=P['blue'], zorder=-2)
        inset = d['inner']+600*d['inner_disp']
        a.fill(*inset, color=T['background_color'], zorder=-1)
        a.plot(*inset, color=B, lw=.55)
        a.plot(x, y, lw=1, color=B)
        a.set(xlim=(-125, 145), ylim=(-122, 122))
        a.annotate('', (x[0], 0), (144, 0), arrowprops=dict(arrowstyle='-|>', lw=.7, color=K))
        a.text(0, 19, 'Ring section', ha='center', va='center', fontsize=6)
        a.text(0, -10, 'Displacement ×600', ha='center', va='center', fontsize=6)
        self.text(71, 48, 'Dashed line   Outer radius at rest', 'center', size=6)
        a = self.ax(107, 56.5, 54.5, 21.5)
        self.head(a, 97, 85.5, 'e', 'Tool force during one turn')
        lines = []
        for key, col, name, ls in [('mixed', B, 'Transient', '-'), ('round', G, 'Round', '--')]:
            v = d[key]
            lines.append(a.plot(np.arange(1, len(v)+1)*360/len(v), v, lw=.9, ls=ls,
                                color=col, label=name)[0])
        lines.insert(1, a.plot(np.arange(0, 360, 22.5), d['static'][::4], ls='none', marker='o',
                              ms=3.2, mfc=P['gold'], mec=G, mew=.5, label='Static')[0])
        a.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylabel='Force (N)',
              xlabel='Rotation (°)', ylim=(37.8, 40.6), yticks=[38, 39, 40])
        a.legend(handles=lines, loc='lower center', bbox_to_anchor=(.49, 1.025), ncol=3,
                 frameon=False, handlelength=1.45, columnspacing=1, handletextpad=.45, borderaxespad=0)
        self.art('grain', 3.5, 'f', 'One abrasive edge')
        a = self.ax(50, 4, 57, 31)
        a.set_axis_off()
        self.head(a, 50, 40, 'g', 'Section across the groove')
        a.set(xlim=(-1.58, 1.58), ylim=(-1.32, .49))
        x = np.linspace(-1, 1, 201)
        h = 1-x*x
        c = h*h/(h+.63)
        a.fill_between(x, -c, 0, color=P['blue'])
        a.fill_between(x, -h, -c, color=P['gold'])
        a.plot([-1.54, 1.54], [0, 0], color=K, lw=.75)
        a.plot(x, -h, color=G, ls='--', lw=.8)
        a.plot(x, -c, color=B, lw=.9)
        a.text(-1.53, .14, 'Incoming surface   z', fontsize=6.5)
        a.text(0, -.26, 'Cut', fontsize=6, ha='center')
        a.text(0, -.82, 'Recovery', fontsize=6, ha='center')
        for x0, y0, y1, name, align in [(-1.13, 0, -1, 'h', 'right'), (1.13, 0, -c[100], 'c', 'left'),
                                        (1.13, -c[100], -1, 'd', 'left')]:
            a.annotate('', (x0, y0), (x0, y1), arrowprops=dict(arrowstyle='<->', shrinkA=0,
                       shrinkB=0, lw=.55, color=K, mutation_scale=5))
            a.text(x0 + (.09 if align == 'left' else -.09), (y0+y1)/2, name, ha=align,
                   va='center', fontsize=7, style='italic')
        a.plot([0, 1.16], [-c[100]]*2, ls=':', color=G, lw=.55)
        a.plot([-1.16, 1.16], [-1]*2, ls=':', color=G, lw=.55)
        a.text(0, -1.26, 'Dashed line   Tip at full penetration', ha='center', fontsize=6)
        b = self.ax(112, 4, 51, 32)
        b.set_axis_off()
        self.head(b, 111, 40, 'h', 'Two effects of the same cut')
        for y0, lead, formula, tail, hue in [(33, 'Surface left behind', 'z    = z − c',
                'Retain this profile for the next pass.', 'blue'),
                (16.3, 'Impulse from removed area', 'A = ∫ c dy',
                'The support response filters the pulse.', 'gold')]:
            self.text(112, y0, lead, size=6.7, weight='bold')
            if hue == 'blue':
                self.text(112, y0-5, 'z', size=7)
                self.text(113.55, y0-4.25, '+', size=5.6)
                self.text(115.85, y0-5, '= z − c', size=7)
            else:
                self.text(112, y0-5, formula, size=7)
            self.text(112, y0-10, tail, size=6.25)

    def comparison(self, data, labels, unit, title):
        a = self.ax(114, 12, 48, self.h-27)
        self.head(a, 85, self.h-3, 'd', title)
        yy = np.arange(len(labels))[::-1]
        for y, pair in zip(yy, data):
            a.plot(pair, [y+.1, y-.1], lw=.75, color=L)
        for k, (lab, mark, hue, offset) in enumerate([('Held run', 'o', 'blue', .10),
                                                      ('Held speed', 's', 'gold', -.10)]):
            a.plot(np.array(data)[:, k], yy+offset, marker=mark, ls='none', ms=4.5, mec=G,
                   mew=.55, mfc=P[hue], label=lab)
        a.set_yticks(yy, labels)
        a.set_ylim(-.48, yy[0]+.48)
        a.set_xlabel(unit)
        a.legend(frameon=False, loc='lower center', bbox_to_anchor=(.42, 1.01),
                 ncol=2, columnspacing=.9, handletextpad=.15, borderaxespad=0)
        a.tick_params(axis='y', length=0)
        a.spines['left'].set_visible(False)
        return a

    def history(self, d):
        a = self.ax(12.5, 12, 65.5, self.h-27)
        self.head(a, .4, self.h-3, 'c', 'Smoothing in held-out run 3')
        for key, name, col, mark, line in [('obs', 'Measured', K, 'o', '-'),
              ('ring', 'Relaxation', B, 's', '-'), ('ridge_nested', 'Ridge', A, '^', '--')]:
            a.plot(range(6, 21), d[key], lw=.8, color=col, marker=mark,
                   markersize=2.8, markeredgewidth=.3, label=name, ls=line)
        a.set(xlim=(5.7, 20.3), xticks=[6, 8, 10, 12, 14, 16, 18, 20],
              xlabel='Pass number', ylabel='Centred roughness (nm)')
        a.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.50, 1.01),
                 columnspacing=1, handlelength=1.6, handletextpad=.4, borderaxespad=0)
        a = self.comparison(d['scores'], ['Relaxation','Turns','Ridge','Forest','LightGBM'],
                            'Centred MSE (nm²)', 'Trajectory errors across 13 runs')
        a.set(xlim=(18.2, 24), xticks=[19, 20, 21, 22, 23, 24])

    def transmission(self, d):
        a = self.ax(12.5, 12, 65.5, self.h-27)
        self.head(a, .4, self.h-3, 'c', 'Spectral change in held-out run 3')
        for k, (label, col, line) in enumerate([('Ring', B, '-'), ('Flat', A, '--'), ('Measured', K, '-')]):
            a.plot(np.arange(1000, 3001)/1000, d['curves'][(k+1)%3], color=col,
                   label=label, lw=.8 if k<2 else .65, ls=line)
        a.set(xlim=(1, 3), xticks=[1, 1.5, 2, 2.5, 3],
              xlabel='Frequency (kHz)', ylabel='Difference (dB)')
        a.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.50, 1.01),
                 columnspacing=1, handlelength=1.6, handletextpad=.4, borderaxespad=0)
        a = self.comparison(d['scores'], ['Ring', 'Flat', 'Zero change'],
                            'Mean absolute error (dB)', 'Errors in spectral change across 13 runs')
        a.set(xlim=(.75, 3.01), xticks=[1, 1.5, 2, 2.5, 3])

    def inheritance(self, d):
        for j, (title, lab, col) in enumerate([('Retain the profile', 'c', B), ('Reset the stock', 'd', A)]):
            for i, step in enumerate([1, 5, 20]):
                a = self.ax(9.5+51*j, 42-16*i, 39, 10.7)
                if i == 0:
                    self.head(a, .4+51*j, 62, lab, title)
                a.plot((np.arange(400)+.5)*.002, d['profiles'][i, j], color=col, lw=.6)
                a.set(xlim=(0, .8), ylim=(-.05, 3.24), yticks=[0, 3])
                a.text(.5, 1.03, 'Pass '+str(step), ha='center', va='bottom',
                       transform=a.transAxes, fontsize=6)
                if i == 2:
                    a.set(xticks=[0, .4, .8], xlabel='Position (mm)')
                else:
                    a.set_xticks([])
                    a.spines['bottom'].set_visible(False)
        self.text(1.6, 32, 'Profile height (µm)', 'center', size=6.2, rotation=90)
        self.head(a, 104, 61.5, 'e', 'Joint test on 259 passes')
        self.text(104.5, 54, 'Mean squared error', weight='bold', size=6.5)
        for x, text in [(145.5, 'Progression'), (163.6, 'Joint')]:
            self.text(x, 48, text, 'right', size=6.25)
        for y in [51.5, 45, 26, 6.5]:
            self.f.add_artist(Line2D([104.5/W, 163.6/W], [y/self.h]*2, lw=.5, color=L,
                                     transform=self.f.transFigure))
        for i, label in enumerate(['Roughness (nm²)', 'Log RMS (squared)']):
            self.text(104.5, 41.8-19*i, label, size=6.25, weight='bold')
            for j, name in enumerate(['Run mean', 'Centred']):
                y = 36.5-19*i-6*j
                self.text(104.5, y, name, size=6.25)
                for x, v in zip([145.5, 163.6], d['scores'][2*i+j]):
                    self.text(x, y, format(v, '.5f' if i else '.3f'), 'right', size=6.5)


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for stem, (height, _) in PLATES.items():
        plate = Plate(FigureSpec(stem, W, height), Evidence(stem))
        receipt = plate.render(out)
        receipt['outputs']['pdf']['path'] = stem+'.pdf'
        (out/(stem+'.json')).write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+'\n',
                                         encoding='utf8', newline='\n')
        print(stem, receipt['validation']['compliant'], flush=True)
