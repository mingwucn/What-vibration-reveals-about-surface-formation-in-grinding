"""Joint contact calculation, for the Methods section, at 164.6 × 166 mm.

python -B images/nc/physical_methods.py <new external staging directory>
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.

a,b: imposed boundary conditions and archived FEM support reactions.
c,d: effective impact area, a recorded simulation and an algebraic example.
e,f: distinct sampling, calibration and measurement paths.
Drawings are illustrative geometry. No solver or fit runs here.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from matplotlib.patches import Polygon, Circle

from render import (Canvas, FigureRenderer, FigureSpec, IFigureEvidence, ROOT,
                    MYVIS, REV, W, P, S, K, G, L, WHITE, single, subset, floats)

HEIGHT = 166
COMMIT = 'fa9a5114b3b6845fa5ee85f8094492a2d88d5003'
STATE = 'evidence/runs/P2_state_20261212T235052Z/'
JOINT = 'evidence/runs/P2_bridge_20261213T005500Z/'
GRAIN = dict(block=3, seed=42, n=4000, density=2, h0='0.0002', mode=0)
FILES = {
    '12.grain': JOINT + 'grain.csv',
    '7.loads': STATE + 'loads.npz',
    '7.field': STATE + 'field.npz',
    '7.forces': STATE + 'forces.csv',
    '7.contact': STATE + 'contact.py',
    '12.grit': JOINT + 'grit.cpp',
    '12.transfer': JOINT + 'transfer.py',
    '12.observation': JOINT + 'evaluate.py',
    'area_sketch': 'images/mechanics/coupling.pdf',
}


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


class Archive(IFigureEvidence):
    def verify(self):
        tree = subprocess.check_output(['git', 'ls-tree', '-r', COMMIT, '--', *FILES.values()],
                                       cwd=ROOT, text=True)
        pins = {s.split('\t')[1]: s.split()[2] for s in tree.splitlines()}
        self.sources = {}
        for key, path in FILES.items():
            raw = (ROOT / path).read_bytes()
            blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
            if blob != pins[path]:
                raise ValueError('Changed physical methods source ' + path)
            item = dict(path=path, blob=blob, sha256=sha(path), commit=COMMIT)
            if '.' in key:
                item['evidence'] = f'EVD-{int(key.split(".")[0]):03d}'
            self.sources[key] = item
        self.sources['7.forces']['filters'] = dict(key='c84')
        self.sources['7.field']['filters'] = dict(fields=['angle', 'load'])
        self.sources['7.loads']['filters'] = dict(key='c84', orientation_index=8)
        self.sources['12.grain']['filters'] = GRAIN

    def load(self):
        with (ROOT / FILES['7.forces']).open(encoding='utf-8-sig', newline='') as f:
            case = single(csv.DictReader(f), key='c84', mesh='w6h1', depth='30',
                          shape='mixed', n='64', preload='1.0', stiffness='10000')
        with np.load(ROOT / FILES['7.field'], allow_pickle=False) as field:
            np.testing.assert_allclose(np.rad2deg(field['angle']),
                                       [0, 103, 118, 144, 160, -103, -118, -144, -160])
            with np.load(ROOT / FILES['7.loads'], allow_pickle=False) as z:
                forces = z['c84']
            assert forces.shape == (64, 9)
            np.testing.assert_allclose(field['load'], forces[0], atol=1e-9)
            np.testing.assert_allclose(forces[:, 0].max(), float(case['maximum']), atol=1e-9)
        with (ROOT / FILES['12.grain']).open(encoding='utf-8-sig', newline='') as f:
            rows = sorted(subset(csv.DictReader(f), **GRAIN), key=lambda r: int(r['position']))
        np.testing.assert_array_equal(floats(rows, 'position'), np.arange(1, 21))
        # Convert summed encounter areas from mm² to µm² for each pass.
        return dict(forces=forces[8], removed=floats(rows, 'removed', 1e6),
                    recovered=floats(rows, 'recovered', 1e6))

    def provenance(self):
        return dict(myvis_revision=REV, commit=COMMIT, sources=self.sources,
                    recipe_sha256={f'images/nc/{p}': sha(f'images/nc/{p}')
                                   for p in ('physical_methods.py', 'render.py', 'sources.json')},
                    notes='c84 mixed runout, 30 µm approach, 45° orientation (8 of 0–63), '
                          '1 mm mesh limit. Stored support and wheel loads in N. Grain run 3, '
                          'seed 42, retained stock, partial recovery, 1 µm spacing. Per-pass '
                          'removed and recovered areas summed over five sites in µm². '
                          'Boundary, equal-area and sensor diagrams are schematic. '
                          'No measured profile, fitted output or new simulation is displayed.')


def arrow(c, start, end, *, both=False, col=K):
    c.ax.annotate('', end, start, arrowprops=dict(arrowstyle='<->' if both else '-|>',
                  lw=.7, mutation_scale=6.5, color=col, shrinkA=0, shrinkB=0))


def boundary(c):
    c.panel(1, 2.7, 'a', 'Elastic boundary at one of eight supports')
    c.text(1, 8, 'Local section through the modelled ring and fixture')
    c.rect(10, 17, 29, 11.6, P['blue_light'], S['blue'])
    c.text(24.5, 22.8, 'Ring wall', 'center', bold=True)
    for x in (10, 39):
        c.line([(x, 12), (x, 16.4)], G, .5)
    arrow(c, (19, 14), (10, 14))
    arrow(c, (30, 14), (39, 14))
    c.text(24.5, 14, '15 mm', 'center')
    arrow(c, (6.5, 17), (6.5, 28.6), both=True)
    c.text(3.2, 22.8, '6 mm', 'center', rotation=90)
    c.ax.add_patch(Circle((24.5, 33.1), 4.5, facecolor=P['gold_light'], ec=S['gold'], lw=.9))
    c.point(24.5, 33.1, fill=P['gold'], edge=S['gold'], ms=4)
    spring = [(24.5, 37.6), (24.5, 39)] + [(24.5+(-1)**i*2, 39.5+i) for i in range(7)]
    c.line(spring+[(24.5, 46), (24.5, 48.5)], K, .76)
    c.line([(11, 48.5), (38, 48.5)], K, .9)
    for x in np.arange(12, 39, 2.8):
        c.line([(x, 48.5), (x-2.5, 51)], G, .55)
    arrow(c, (34.5, 39), (34.5, 30.1))
    c.text(42, 18.7, 'Plane stress', bold=True)
    c.text(42, 23.1, '201 GPa, Poisson ratio 0.27')
    c.text(42, 31.5, 'Radial contact', bold=True)
    c.text(42, 36, '1 µm preload displacement')
    c.text(42, 43, 'Support stiffness', bold=True)
    c.text(42, 47.5, '10 kN/mm per support')


def reactions(c, data):
    c.panel(85, 2.7, 'b', 'Finite-element model of support reactions')
    c.text(85, 8, '30 µm approach, mixed runout, ring orientation 45°')
    c.key(103, 14, 'Positive angle', 'o', P['blue'], K)
    c.key(132, 14, 'Negative angle', 's', P['gold'], K)
    c.text(86.8, 29.5, 'Support pair', 'center', rotation=90)
    scale = c.rule(101, 42, 60, (0, 20), [0, 5, 10, 15, 20])
    for j, angle in enumerate([103, 118, 144, 160]):
        y = 19.5+j*6.4
        c.text(99, y, f'±{angle}°', 'right')
        c.line([(101, y), (161, y)], L, .45)
        c.point(scale(data['forces'][j+1]), y-.83, 'o', P['blue'], K, ms=4.2)
        c.point(scale(data['forces'][j+5]), y+.83, 's', P['gold'], K, ms=4.2)
    c.text(131, 49.5, 'Radial reaction (N)', 'center')


def encounters(c, data):
    c.panel(1, 57, 'c', 'Summed grain areas on a retained surface')
    c.text(1, 62.6, 'Simulated run 3, partial recovery, no stock advance')
    ax = c.axis(14, 69, 64, 28, xlabel='Pass', ylabel='Area per pass (µm²)')
    ax.set_yscale('log')
    for key, title, mark, shade, ls in [('removed', 'Removed', 'o', 'blue', '-'),
                                        ('recovered', 'Recovered', 's', 'gold', '--')]:
        v = data[key]
        assert np.all((v >= 10) & (v <= 100000))
        ax.plot(np.arange(1, 21), v, ls=ls, marker=mark, lw=.9, mfc=P[shade],
                mec=K, mew=.42, color=S[shade], ms=3, label=title)
    ax.set(xlim=(.6, 20.4), ylim=(10, 100000), xticks=[1, 5, 10, 15, 20])
    ax.set_yticks([10, 100, 1e3, 1e4, 1e5], ['10', '10²', '10³', '10⁴', '10⁵'])
    ax.minorticks_off()
    ax.legend(loc='upper right', fontsize=6.5, frameon=False, borderaxespad=.1)


def excitation(c):
    c.panel(85, 57, 'd', 'Why power depends on individual encounters')
    c.text(85, 62.6, 'Independent impacts with the same total area')
    for i, (x, title, sum_label) in enumerate(((85, 'One impact', 'A²'), (125, 'Two impacts', 'A²/2'))):
        c.text(x+17.5, 69, title, 'center', bold=True)
        c.line([(x, 73), (x+35, 73)], G, .6)
        for j in range(i+1):
            centre = x+17.5 if not i else x+8.5+18*j
            s = np.linspace(-1, 1, 71)
            xx = centre + (14 if not i else 7)*s
            c.ax.fill_between(xx, 73, 73+7.5*(1-s**2), fc=P['gold'], ec=S['gold'], lw=.65)
            c.text(centre, 76, 'A' if not i else 'A/2', 'center')
        c.text(x+17.5, 84.5, 'Sum of squares  ' + sum_label, 'center')
    c.text(85, 92, 'Area moment per site and second', bold=True)
    c.text(85, 96.6, 'Use the removed area alone or add the recovered area.')
    c.text(85, 101.2, 'Sum the squares over five sites and divide by 5 × 10 s.')


def measurements(c):
    c.panel(1, 112, 'e', 'Stylus measurement after grinding')
    c.panel(85, 112, 'f', 'Fixture acceleration during grinding')
    # Illustrations of the two observation paths. No apparatus dimensions implied.
    c.rect(2, 135, 33, 7, P['blue_light'], S['blue'])
    c.ax.add_patch(Polygon([(3, 119), (19, 119), (19, 127), (3, 127)],
                          fc=P['neutral_light'], ec=G, lw=.7))
    c.line([(19, 123), (29, 123), (29, 130)], K, 1.3)
    c.ax.add_patch(Polygon([(27, 130), (31, 130), (29, 135)], fc=P['gold'], ec=S['gold']))
    c.text(11, 123, 'Stylus', 'center')
    arrow(c, (3, 131.8), (25, 131.8), both=True)
    c.text(14, 138.5, '4 mm trace', 'center')
    c.text(39, 120, 'Across the grinding marks', bold=True)
    c.text(39, 125, 'Five random positions per pass')
    c.text(39, 133, 'Measured outcome', bold=True)
    c.text(39, 138, 'Mean stylus roughness')
    c.rect(86, 135, 29, 7, P['blue_light'], S['blue'])
    c.text(100.5, 138.5, 'Fixture', 'center')
    c.rect(92, 123, 16, 12, P['gold_light'], S['gold'])
    c.line([(100, 123), (100, 120), (87, 120)], G, .98)
    for dx, dy in [(0, -6), (6, 0), (-4.5, 3.6)]:
        arrow(c, (99, 130.6), (99+dx, 130.6+dy))
    c.text(119, 120, 'Three recorded axes', bold=True)
    c.text(119, 125, 'Central 8 s, 5–10 kHz')
    c.text(119, 133, 'Measured outcome', bold=True)
    c.text(119, 138, 'Log vector RMS vibration')
    for x in (1, 85):
        c.line([(x, 146), (x+77, 146)], L, .55)
    c.text(1, 150, 'Surface calculation', bold=True)
    c.text(1, 155, 'Average height deviations over five equally spaced sites.')
    c.text(1, 160, 'Calibrate roughness using training runs.')
    c.text(85, 150, 'Structural calculation', bold=True)
    c.text(85, 155, 'Weight the area moment by pulse and support gains.')
    c.text(85, 160, 'Calibrate log amplitude using training runs.')


class PhysicalMethods(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, HEIGHT)
        boundary(c)
        reactions(c, data)
        encounters(c, data)
        excitation(c)
        measurements(c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    out = parser.parse_args().destination.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        parser.error('Use a new external staging directory')
    git = ['git', '-C', str(MYVIS)]
    if (subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != REV or
            subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=no'])):
        raise ValueError('Unexpected MyVis checkout')
    name = 'physical_methods'
    receipt = PhysicalMethods(FigureSpec(name, W, HEIGHT), Archive()).render(out)
    receipt['outputs']['pdf']['path'] = name + '.pdf'
    (out / (name + '.json')).write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n',
                                       encoding='utf8', newline='\n')
    print(name, receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
