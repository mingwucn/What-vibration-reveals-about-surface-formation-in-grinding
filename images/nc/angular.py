"""Render panels d–e below the unchanged 164.6 × 133 mm p2_turns.pdf.

Run python -B images/nc/angular.py <new external directory>.
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880. Display only.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from render import (Canvas, FigureRenderer, FigureSpec, IFigureEvidence, ROOT, MYVIS,
                    REV, W, P, G, L, WHITE, single, subset)

HEIGHT = 43
COMMIT = 'fa9a5114b3b6845fa5ee85f8094492a2d88d5003'
RUNS = (3, 4, 6, 10, 13, 16)
SOURCES = {
    '8.cross_summary': dict(
        evidence='EVD-008',
        path='evidence/runs/P2_dynamic_20261213T001213Z/cross_summary.csv',
        blob='7bffe7ea8be2199ec179f97cb4f7df583048ce6c',
        sha256='b35ab860eb2d960af4ae35e3d5fbc8e073038d35664d3e8c72e2b9220ee5d172',
        filters=dict(scope='core', split='block_id')),
    '7.orders': dict(
        evidence='EVD-007',
        path='evidence/runs/P2_state_20261212T235052Z/orders.csv',
        blob='98a0104858af5fe0fd3a281b046eeaf7039471e1',
        sha256='3911bbec0b5a7d4b11d6bd2006f4165da6facffe35481a60abba48ee6f5be131',
        filters={})
}


class Archive(IFigureEvidence):
    def verify(self):
        for source in SOURCES.values():
            raw = (ROOT / source['path']).read_bytes()
            blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
            if blob != source['blob'] or hashlib.sha256(raw).hexdigest() != source['sha256']:
                raise ValueError('Changed angular evidence ' + source['path'])

    def load(self):
        data = {}
        for key, source in SOURCES.items():
            with (ROOT / source['path']).open(encoding='utf-8-sig', newline='') as f:
                data[key] = subset(csv.DictReader(f), **source['filters'])
        if sorted(row['axis'] for row in data['8.cross_summary']) != ['X', 'Z']:
            raise ValueError('Unexpected held-run comparison')
        if tuple(int(row['block_id']) for row in data['7.orders']) != RUNS:
            raise ValueError('Unexpected force comparison')
        return data

    def provenance(self):
        return dict(myvis_revision=REV, commit=COMMIT, sources=SOURCES,
                    recipe_sha256={'images/nc/angular.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                    notes='Six primary runs at 60 or 80 rpm, 120 passes. Panel d displays observed '
                          'circular mean phases relative to Y and held-run complex errors for '
                          'simultaneous Y versus the best of 19 nonzero pass offsets. Panel e '
                          'compares relative second harmonics of calculated tool force under '
                          'mixed runout and measured 5–10 kHz envelopes, shown as run medians. '
                          'The force and envelope are distinct observables.')


def cross_axis(c, rows):
    c.panel(1, 2.7, 'd', 'Second harmonic predicted from Y')
    c.key(17.5, 8, 'Same pass', 'o', P['blue'], G)
    c.key(45, 8, 'Best of 19 shifts', 's', WHITE, G)
    scale = c.rule(17.5, 33.2, 60, (0, 1.4), [0, .2, .4, .6, .8, 1, 1.2, 1.4])
    for axis, y in [('X', 17.2), ('Z', 28.3)]:
        row = single(rows, axis=axis)
        c.text(1, y-1.7, f'{axis} from Y', bold=True)
        c.text(1, y+1.8, f"{float(row['phase_deg']):.2f}°".replace('-', '−'), color=G)
        same = float(row['relative_error'])
        shifted = float(row['best_shifted'])
        c.line([(scale(same), y), (scale(shifted), y)], L, .8)
        for value, shape, fill in [(same, 'o', P['blue']), (shifted, 's', WHITE)]:
            c.point(scale(value), y, shape, fill, G, ms=4.8)
            c.text(scale(value), y-3.1, f'{value:.4f}', 'center', size=6.2)
    c.text(47.5, 40.1, 'Relative complex error', 'center')


def amplitudes(c, rows):
    c.panel(84, 2.7, 'e', 'Twice-per-turn amplitudes')
    a = c.axis(98, 12, 64.5, 21.2, xlabel='Run', ylabel='Amplitude / mean')
    marks = [('a2', 'Calculated tool force', 'D', WHITE, 98),
             ('Xsecond', 'X', 'o', P['blue'], 127),
             ('Ysecond', 'Y', '^', P['gold'], 139.5),
             ('Zsecond', 'Z', 's', G, 152)]
    for i, (key, label, marker, fill, x) in enumerate(marks):
        c.key(x, 8, label, marker, fill, G)
        a.plot([j + (i-1.5)*.15 for j in range(len(rows))],
               [float(r[key]) for r in rows], marker=marker, ls='none', mfc=fill, mec=G,
               mew=.65, ms=4.3)
    a.set(xticks=range(len(rows)), xticklabels=[r['block_id'] for r in rows],
          xlim=(-.55, 5.55), ylim=(-.06, 1), yticks=[0, .25, .5, .75, 1],
          yticklabels=['0', '0.25', '0.5', '0.75', '1'])
    a.xaxis.labelpad = 6.5


class Angular(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, HEIGHT)
        cross_axis(c, data['8.cross_summary'])
        amplitudes(c, data['7.orders'])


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
    receipt = Angular(FigureSpec('angular', W, HEIGHT), Archive()).render(out)
    receipt['outputs']['pdf']['path'] = 'angular.pdf'
    (out / 'angular.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n',
                                      encoding='utf8', newline='\n')
    print('angular', receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
