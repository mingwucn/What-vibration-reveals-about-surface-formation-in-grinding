"""Compose P2 displays from checked, frozen observations. No inference or raw data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Wedge

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'vendor/myvis'
sys.path.insert(0, str(VENDOR))
from src.abstract.figure_interface import IFigureEvidence
from src.visualization.figure_contract import FigureRenderer, FigureSpec
from src.visualization.plot_engine import PublicationPlotter, NATURE_TOKENS as T

RECIPE = Path(__file__).with_name('visual_specs.json')
SPEC = json.loads(RECIPE.read_text(encoding='utf8'))
REV = SPEC['profile'].split('@')[1]
NEUTRAL = ROOT / 'evidence/neutral'
RUNS = ROOT / 'evidence/runs'
STATE = 'P2_state_20261212T235052Z'
LOW = 'P2_lowband_20261213T012500Z'
LOCK = {
    STATE: '4e320b18702aebeaaae5b8410681b8b610d8b2d1b3f1a4277d0dfef8c165d59a',
    LOW: 'bd13737240eda21e723aa10e3e490aef99bc6eb92217eb59f1221ce23f27871e',
    'legacy-publication': '1b74a4a7526d6855b46f7fb3875dcee592cd4f4165f2a7607ae89af5ddee5a24'
}
PALETTE, STROKE = T['palette'], T['palette_strokes']
INK, GREY, LINE, WHITE = (T[k + '_color'] for k in ('text', 'muted', 'keyline', 'background'))
BLUE, GOLD = PALETTE['blue'], PALETTE['gold']
WIDTH = SPEC['width_mm']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Unexpected content in {path}')


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf8', newline='\n')


def manifest(folder):
    path = folder / 'manifest.json'
    check(path, LOCK[folder.name])
    return json.loads(path.read_text(encoding='utf8'))['files']


class Frozen(IFigureEvidence):
    def __init__(self, spec):
        self.spec = spec
        sums = NEUTRAL / 'SHA256SUMS'
        check(sums, '07d94a02249efcbdbc6d5e639c26d77e736c0a7c25496b8ad5c003fe9722293a')
        hashes = {name: sha for sha, name in (s.split() for s in sums.read_text().splitlines())}
        self.inputs = {}
        for key in spec['inputs']:
            name = key if '.' in key else key + '.csv'
            folder = NEUTRAL
            if key in ('contact.py', 'ports.py', 'orders'):
                folder = RUNS / STATE
            elif key == 'plot_pairs':
                folder = RUNS / LOW
            sha = (hashes if folder == NEUTRAL else manifest(folder))[name]
            self.inputs[folder / name] = sha

    def verify(self):
        for path, sha in self.inputs.items():
            check(path, sha)

    def load(self):
        values = {}
        for path in self.inputs:
            if path.suffix == '.csv':
                with path.open(encoding='utf-8-sig', newline='') as f:
                    values[path.stem] = list(csv.DictReader(f))
        return values

    def provenance(self):
        return dict(self.spec, files={p.relative_to(ROOT).as_posix(): h for p, h in self.inputs.items()})


class Canvas:
    """Millimetre coordinates measured from the lower left of the final figure."""
    def __init__(self, fig, height):
        self.fig, self.h = fig, height
        fig.set_layout_engine('none')

    def axes(self, x, y, w, h):
        return self.fig.add_axes([x / WIDTH, y / self.h, w / WIDTH, h / self.h])

    def text(self, x, y, s, align='left', **style):
        self.fig.text(x / WIDTH, y / self.h, s, ha=align, va='center',
                      fontsize=T['body_pt'], **style)

    def panel(self, ax, letter, x, title):
        PublicationPlotter.add_panel_label(ax, letter, x=x / WIDTH, y=1 - 3 / self.h,
                                           ha='left', va='center', transform=self.fig.transFigure)
        self.text(x + 5, self.h - 3, title, weight='bold')


def key(ax, symbols, cols, y):
    handles = [ax.plot([], [], marker=m, mec=GREY, mew=.7, mfc=c, ms=5,
                       ls='none', label=label)[0] for label, m, c in symbols]
    ax.legend(handles=handles, loc='center', bbox_to_anchor=(.5, y),
              bbox_transform=ax.figure.transFigure, frameon=False, borderpad=0,
              handletextpad=.15, ncol=cols, columnspacing=2, fontsize=T['body_pt'])


def dot(ax, x, y, marker, fill, size=5):
    ax.plot(x, y, ls='none', marker=marker, mfc=fill, mec=GREY, mew=.65, ms=size)


class Early(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, self.spec.height_mm)
        a, b = c.axes(13, 14, 64, 55), c.axes(96, 14, 66, 55)
        c.panel(a, 'a', 1, 'Error on passes 6–20')
        c.panel(b, 'b', 82, 'Components of squared error')
        rows = data['block_errors']
        base, early = [{r['block']: float(r['mae']) for r in rows if r['model'] == m}
                       for m in ('base', 'nested')]
        for i, block in enumerate(base):
            x, y = base[block], early[block]
            a.plot([x, y], [i-.17, i+.17], lw=1, color=LINE)
            dot(a, x, i-.17, 'o', WHITE, 5.2)
            dot(a, y, i+.17, 's', BLUE, 4)
        a.set(yticks=range(len(base)), yticklabels=list(base), ylim=(12.7, -.7), xlim=(0, 16),
              xticks=range(0, 17, 4), ylabel='Held-out block', xlabel='Mean absolute error (nm)')
        for j, model in enumerate(('base', 'nested')):
            row = next(r for r in data['error_components'] if r['split']=='block' and r['model']==model)
            for i, field in enumerate(('bias2', 'within')):
                y = float(row[field])
                x = i + (j - .5) * .33
                b.bar(x, y, width=.30, color=(WHITE, BLUE)[j], edgecolor=GREY, linewidth=.65)
                b.text(x, y + 1.8, f'{y:.2f}', va='bottom', ha='center', fontsize=7)
        b.set(xticks=[0, 1], xticklabels=['Squared mean error', 'Centred pass error'],
              yticks=[0, 20, 40, 60], ylim=(0, 70), xlim=(-.55, 1.55),
              ylabel='Mean squared error (nm²)')
        key(a, [('Progression only', 'o', WHITE), ('Progression + early vibration (nested selection)', 's', BLUE)], 2, .045)


class Contact(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, self.spec.height_mm)
        a, b = c.axes(1, 10, 71, 49), c.axes(89, 15, 73, 42)
        c.panel(a, 'a', 1, 'Static ring model')
        c.panel(b, 'b', 72, 'Twice-per-turn component')
        a.set(xlim=(-1.95, 2.05), ylim=(-1.38, 1.38), aspect='equal')
        a.set_axis_off()
        a.add_patch(Wedge((0, 0), 1, 0, 360, width=6/107, ec=STROKE['blue'], fc=BLUE, lw=.7))
        # The 0-degree port is on the tool side. The eight radial springs are schematic.
        for ang in (103, 118, 144, 160, -103, -118, -144, -160):
            t = np.deg2rad(ang)
            u = np.array([np.cos(t), np.sin(t)])
            v = np.array([-u[1], u[0]])
            path = np.outer([1, 1.06, 1.09, 1.14, 1.19, 1.24, 1.27, 1.32], u)
            path += np.outer([0, 0, .045, -.045, .045, -.045, 0, 0], v)
            a.plot(*path.T, color=GREY, lw=.7)
            a.plot(*np.array([1.32*u - .07*v, 1.32*u + .07*v]).T, color=GREY, lw=1)
        a.add_patch(Circle((1.5, 0), .5, fc=PALETTE['gold_light'], ec=STROKE['gold'], lw=.8))
        a.text(1.5, 0, 'Tool', ha='center', va='center', fontsize=7)
        a.text(0, 0, 'Ring', ha='center', va='center', fontsize=7)
        a.annotate('Supports', (-1.17, .42), (-1.92, .85), fontsize=7,
                   arrowprops=dict(arrowstyle='-', lw=.6, color=GREY))
        t = np.linspace(0, 2*np.pi, 401)
        r = 1 + .047*(np.cos(t) + 2*np.cos(2*t))
        a.plot(r*np.cos(t), r*np.sin(t), color=GREY, lw=.85, ls='--')
        a.annotate('Runout', (.68, -.68), (1.11, -1.01), fontsize=7,
                   arrowprops=dict(arrowstyle='-', lw=.6, color=GREY))
        c.text(36, 7, 'Imposed radial deviation enlarged for clarity', 'center')
        rows = data['orders']
        symbols = [('Tool force', 'D', WHITE), ('X', 'o', BLUE), ('Y', '^', GOLD), ('Z', 's', GREY)]
        for i, (k, (_, m, col)) in enumerate(zip(('a2','Xsecond','Ysecond','Zsecond'), symbols)):
            dot(b, np.arange(6) + (i - 1.5)*.13, [float(row[k]) for row in rows], m, col, 4.7)
        b.set(xticks=range(6), xticklabels=[r['block_id'] for r in rows], xlim=(-.55, 5.55),
              ylabel='Amplitude / mean', xlabel='Block', ylim=(-.04, 1),
              yticks=[0, .25, .5, .75, 1])
        handles = [b.plot([], [], marker=m, mfc=col, mec=GREY, mew=.6, ms=4.7, ls='none', label=s)[0]
                   for s, m, col in symbols]
        b.legend(handles=handles, loc='center', bbox_to_anchor=(.756, .055), ncol=4,
                 bbox_transform=fig.transFigure, frameon=False, handletextpad=0, fontsize=7)


class Frequency(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, self.spec.height_mm)
        symbols = [('Spectral shape', 'o', BLUE), ('Local detail', '^', WHITE)]
        for i, (speed, title) in enumerate((('wheel','Wheel speed'),('rpm','Workpiece speed'))):
            a = c.axes(16 + 82*i, 17, 53, 53)
            rows = [r for r in data['plot_pairs'] if r['speed']==speed]
            c.panel(a, 'ab'[i], 1 + i*82, f'{title} ({len(rows)//2} pairs)')
            a.plot([-1,1], [-1,1], ls='--', color=GREY, lw=.75, zorder=1)
            for kind, (_, m, col) in zip(('shape','detail'), symbols):
                points = [(float(r['scaled']), float(r['fixed'])) for r in rows if r['kind']==kind]
                a.scatter(*zip(*points), marker=m, s=16, c=col, linewidths=.5, edgecolors=GREY, zorder=2)
            ticks = [-1,-.5,0,.5,1]
            a.set(xlim=(-1,1), ylim=(-1,1), xticks=ticks, yticks=ticks,
                  xlabel='Speed-scaled correlation', ylabel='Fixed-frequency correlation')
        key(a, symbols, 2, .045)


class Mechanics(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, self.spec.height_mm)
        symbols = [('Progression', 'o', WHITE), ('Shared grain contacts', 'D', GOLD)]
        for i, outcome in enumerate(('Ra', 'V')):
            a = c.axes(17 + 82*i, 17, 53, 29)
            c.panel(a, 'ab'[i], 1 + 82*i, ('Surface roughness', 'Vibration')[i])
            for j, split in enumerate(('block', 'rpm')):
                for k, model in enumerate(('progress', 'joint')):
                    row = next(r for r in data['simulation'] if r['scope']=='core'
                               and r['split']==split and r['outcome']==outcome and r['model']==model)
                    x, lo, hi = [float(row[f]) * (1 if i else 1000) for f in ('mean','min_deleted','max_deleted')]
                    y = 1 - j + (.16 if k==0 else -.16)
                    a.hlines(y, lo, hi, color=GREY, lw=.8)
                    a.vlines([lo, hi], y-.055, y+.055, color=GREY, lw=.8)
                    dot(a, x, y, *symbols[k][1:])
                    a.text(1.05, y, f'{x:.3f}', transform=a.get_yaxis_transform(), ha='left', va='center', fontsize=7)
            a.set(ylim=(-.44,1.44), yticks=[0,1], yticklabels=['Speed','Block'],
                  xlim=((6.5,10.2),(.24,.46))[i], xticks=([7,8,9,10],[.25,.3,.35,.4,.45])[i],
                  xlabel=('Mean absolute error (nm)','Mean absolute error (log RMS)')[i])
        key(a, symbols, 2, .06)

class Turns(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, self.spec.height_mm)
        ramp = LinearSegmentedColormap.from_list('rms', [WHITE, BLUE, GREY])
        rows = data['angular_controls']
        symbols = [('Nominal speed', 'o', BLUE), ('Random rotations', 's', WHITE), ('Speed +5%', '^', GOLD)]
        for i, axis in enumerate('XYZ'):
            x = 30 + i*43
            c.text(x + 17, 129.6, f'{axis} axis', 'center', weight='bold')
            for j, (pk, n, speed, depth) in enumerate([('3-01',8,60,40),('4-01',10,80,50)]):
                y = 92 - j*38
                a = c.axes(x, y, 34, 34)
                a.set_aspect('equal')
                a.set(xlim=(-1.03,1.03), ylim=(-1.03,1.03))
                a.set_axis_off()
                if i==0:
                    PublicationPlotter.add_panel_label(a, 'ab'[j], x=1/WIDTH, y=(y+31)/133,
                                                       transform=fig.transFigure, ha='left', va='center')
                    c.text(6, y+31, f'Pass {pk}', weight='bold')
                    c.text(6, y+23, f'{speed} rpm')
                    c.text(6, y+18, f'{depth} µm depth')
                    c.text(6, y+13, f'{n} turns')
                cells = [r for r in data['polar'] if r['pass_key']==pk and r['axis']==axis]
                if len(cells) != n*32:
                    raise ValueError('Incomplete map')
                for row in cells:
                    r = .18 + .08 * int(row['turn'])
                    color = ramp((float(row['relative_db']) + 12) / 24)
                    a.add_patch(Wedge((0,0), r, float(row['start_deg']), float(row['end_deg']),
                                      width=.08, fc=color, ec=color, lw=.13))
                for k in range(1,n):
                    a.add_patch(Circle((0,0), .18 + k*.08, fill=False, ec=WHITE, lw=.20))
                a.plot([.18,.18+n*.08], [0,0], color=INK, lw=.6)
                a.add_patch(Circle((0,0), .18+n*.08, fill=False, ec=LINE, lw=.45))
                a.add_patch(Circle((0,0), .18, fill=False, ec=LINE, lw=.35))
            b = c.axes(x, 16, 34, 25)
            if i==0:
                PublicationPlotter.add_panel_label(b, 'c', x=1/WIDTH, y=47/133,
                                                   transform=fig.transFigure, ha='left', va='center')
                c.text(6, 47, 'Split-half profile correlations', weight='bold')
                b.set_ylabel('Correlation')
            b.axhline(0, color=LINE, lw=.6)
            for col, (_, m, fill) in zip(('corr', 'shift', 'detune'), symbols):
                dot(b, range(6), [float(r[axis + col]) for r in rows], m, fill, 4.5)
            b.set(xlim=(-.45, 5.45), xticks=range(6), xticklabels=[r['block_id'] for r in rows],
                  xlabel='Block', ylim=(-1,1), yticks=[-1,0,1])
        bar = c.axes(155, 69, 2.5, 41)
        bar.pcolormesh([0,1], np.linspace(-12,12,129), np.arange(128)[:,None], cmap=ramp, shading='flat', edgecolors='face', linewidth=.3)
        bar.set(xticks=[], yticks=[-12,-6,0,6,12])
        bar.yaxis.tick_right()
        for edge in bar.spines.values():
            edge.set_visible(True)
            edge.set_color(LINE)
        c.text(156.3, 115, 'dB', 'center')
        key(b, symbols, 3, .033)


def photos(lean, dest):
    folder = lean / 'evidence/runs/legacy-publication'
    files = manifest(folder)
    out = dest / 'images/setup'
    out.mkdir(parents=True)
    for name in ['cell_overview_wide', 'grinding_zone_wide', 'ring_workpiece_compact']:
        rel = 'images/experimental_setup/redesign_crops/' + name + '.png'
        check(folder / rel, files[rel])
        shutil.copyfile(folder / rel, out / (name+'.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new directory outside the project')
    parser.add_argument('--lean', type=Path, default=ROOT.parent/'Paper_Grinding_Fusion_Lean')
    parser.add_argument('--plots-only', action='store_true',
                        help='Leave the pinned setup photographs to the LaTeX staging step')
    args = parser.parse_args()
    out = args.destination.resolve()
    if out.is_relative_to(ROOT) or out.is_relative_to(args.lean.resolve()):
        parser.error('Use a fresh external staging directory')
    if subprocess.check_output(['git','-C',str(VENDOR),'rev-parse','HEAD'], text=True).strip() != REV:
        raise ValueError('Unexpected MyVis revision')
    if subprocess.check_output(['git','-C',str(VENDOR),'status','--porcelain','--untracked-files=no']):
        raise ValueError('MyVis files differ from the recorded revision')
    out.mkdir(parents=True)
    (out/'receipts').mkdir()
    plots = dict(early=Early, frequency=Frequency, mechanics=Mechanics, contact=Contact, turns=Turns)
    for name, renderer in plots.items():
        print('Rendering', name, flush=True)
        spec = SPEC['plots'][name]
        presentation = FigureSpec('p2_' + name, WIDTH, spec['height_mm'])
        receipt = renderer(presentation, Frozen(spec)).render(out / 'images')
        receipt['outputs']['pdf']['path'] = f'images/p2_{name}.pdf'
        write(out/'receipts'/f'{name}.json', receipt)
    if not args.plots_only:
        photos(args.lean, out)
    write(out/'manifest.json', {
        'schema':'autocam-sealed-publication-v1',
        'purpose':'P2 local publication displays, no model execution',
        'source_revision':'45e94c8e62abc003683e086fff203e3a63588d28',
        'myvis_revision':REV, 'source_manifests':LOCK,
        'photos':None if args.plots_only else 'Paper_Grinding_Fusion_Lean legacy-publication/images/experimental_setup/redesign_crops, unchanged',
        'recipe_sha256':{p.name:digest(p) for p in (Path(__file__), RECIPE)},
        'files':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}
    })


if __name__ == '__main__':
    main()
