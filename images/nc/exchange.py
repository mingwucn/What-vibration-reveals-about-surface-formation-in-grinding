"""Draw the analytical exchange test in an external staging directory.

python -B images/nc/exchange.py <new external directory>
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
No fitting, signal processing or simulated observations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from matplotlib.patches import Ellipse, Polygon

from render import (Canvas, FigureRenderer, FigureSpec, IFigureEvidence, ROOT, MYVIS,
                    REV, W, P, S, K, G, L, WHITE)


HEIGHT = 147
COMMIT = '15eace03d8fa5a2d356b4b5e52b7f6cc13c3926c'
EXCHANGE = 2.0  # N* / N0, inherited from the original analytical illustration
SOURCES = {
    '12.replay': dict(
        evidence='EVD-012',
        path='evidence/runs/P2_bridge_20261213T005500Z/replay.md',
        blob='01f9d281d60d18a763e9574c100e1518efda5dde',
        sha256='7e8965c8273eb0b01c74fcd362037674a11aa138bd2586d203784ec0d05c9c93',
        filters={}, role='Nominal diameters only. Ring 214 mm, wheel 400 mm.')
}
DERIVATION = {
    'identity': dict(
        path='main/nc/Supplementary.tex',
        blob='03210be35fe1efa9d2ce79eeb9dc4381b696d8c9',
        sha256='603822c43bc905b9ff0a45f0376aba00c07f12e2e9bdb5bc7e6857c88bc847a1',
        role='An observation that distinguishes two exponential histories'),
    'illustration': dict(
        path='images/nc/render.py',
        blob='7637c5ac1f4dde35e4829fddbaeff8a779675220',
        sha256='cdb0354ab7b39e4a4cef39f7c836f0b7be09fbca7debdf1badcdd337352ebc9b',
        role='Original panel 3e, unit starting state and exchange at N*/N0 = 2')
}


def check(raw, entry):
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if blob != entry['blob'] or hashlib.sha256(raw).hexdigest() != entry['sha256']:
        raise ValueError('Unexpected source revision ' + entry['path'])


class Archive(IFigureEvidence):
    def verify(self):
        for entry in SOURCES.values():
            check((ROOT / entry['path']).read_bytes(), entry)
        for entry in DERIVATION.values():
            raw = subprocess.check_output(['git', '-C', str(ROOT), 'show',
                                           COMMIT + ':' + entry['path']])
            check(raw, entry)

    def load(self):
        raw = (ROOT / SOURCES['12.replay']['path']).read_text(encoding='utf8')
        if 'Wheel circumference π times 400 mm. Workpiece diameter 214 mm.' not in raw:
            raise ValueError('Check contact geometry')
        return dict(ring=214, wheel=400, exchange=EXCHANGE)

    def provenance(self):
        return dict(myvis_revision=REV, commit=COMMIT, sources=SOURCES,
                    derivation=dict(commit=COMMIT, files=DERIVATION),
                    recipe_sha256={'images/nc/' + name: hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ['exchange.py', 'render.py']},
                    notes='Analytical illustration, no measured or fitted values. '
                          'For fixed diameter, x/x0 = N/N0. For exchange at N* = 2N0, '
                          's_ring = exp(-m/N0), s_wheel = exp(-(N*+m)/N0). '
                          'The abscissa counts turns in contact across rings A and B. '
                          'Open circles and 0+ denote post-exchange limits as m approaches '
                          'zero from above. Compare finish only after cutting, at matched '
                          'm > 0. The fraction of the limiting gap remaining is exp(-m/N0). '
                          'Contact detail and bore are schematic.')


def contact(c, cx, cy, data, fresh):
    """Orthographic projection with the nominal outside diameter ratio."""
    wheel = 17.8
    ring = wheel * data['ring'] / data['wheel']
    rx = cx - ring - wheel
    depth, tilt = 4.1, .70

    def arc(x, r, a, b, h=0):
        t = np.radians(np.linspace(a, b, 90 if a != b else 1))
        return list(zip(x+r*np.cos(t), cy+h+tilt*r*np.sin(t)))

    def face(x, r, fill, edge, h=0, lw=.55):
        return c.ax.add_patch(Ellipse((x, cy+h), 2*r, 2*r*tilt, fc=fill, ec=edge, lw=lw))

    def side(x, r, start, end, fill, edge):
        outline = arc(x, r, start, end) + arc(x, r, end, start, depth)
        return c.ax.add_patch(Polygon(outline, fc=fill, ec=edge, lw=.55))

    side(cx, wheel, 0, 180, P['gold'], S['gold'])
    for a in range(5, 178, 4):
        c.line([arc(cx, wheel, a, a, .55)[0],
                arc(cx, wheel, a+2, a+2, depth-.55)[0]], S['gold'], .42)
    face(cx, wheel, P['gold_light'], S['gold'])
    face(cx, wheel-1.8, P['blue'], G)
    face(cx, wheel-2.8, P['blue_light'], S['blue'])
    face(cx, wheel-4.8, 'none', S['blue'])
    face(cx, wheel-5.4, 'none', WHITE, lw=.8)
    face(cx, 7.0, P['blue'], S['blue'])
    face(cx, 6.6, P['blue_light'], G, -1.35)
    face(cx, 3.5, WHITE, S['blue'], -1.35)
    c.line(arc(cx, 3.2, 188, 352, -1.02), S['blue'], .94)
    for angle in range(0, 360, 60):
        x, y = arc(cx, 5.1, angle, angle, -1.35)[0]
        c.ax.add_patch(Ellipse((x, y), 1.1, .77, fc=S['blue'], ec=G, lw=.45))
    edge, tint = (S['pink'], P['pink']) if fresh else (G, L)
    side(rx, ring, 0, 180, tint, edge)
    face(rx, ring, P['pink_light'] if fresh else P['neutral_light'], edge)
    bore = face(rx, ring-1.65, WHITE, edge)
    side(rx, ring-1.65, 180, 360, tint, edge).set_clip_path(bore)
    c.line(arc(rx, ring-.65, 10, 170), WHITE, .8)
    c.line(arc(rx, ring, 85, 146, 1.5), WHITE, .73)
    c.line([(rx+ring, cy), (rx+ring, cy+depth)], K, .96)
    c.text(rx, cy+1.5, 'B' if fresh else 'A', 'center', bold=True, size=7)
    c.text(rx, 42, 'Fresh ring B' if fresh else 'Ground ring A', 'center', bold=True)
    c.text(cx, 42, 'Same wheel' if fresh else 'CBN wheel', 'center', bold=True)
    c.text(rx, 45.7, '214 mm', 'center', color=G)
    c.text(cx, 45.7, 'Undressed' if fresh else '400 mm', 'center', color=G)


def apparatus(c, data):
    c.panel(1, 2.7, 'a', 'Proposed exchange of the workpiece during cylindrical grinding')
    contact(c, 43, 21.7, data, False)
    contact(c, 141.5, 21.7, data, True)
    c.text(82.8, 16.8, 'Replace A with B', 'center', bold=True)
    c.ax.annotate('', xy=(101.5, 21), xytext=(64.1, 21),
                  arrowprops=dict(arrowstyle='-|>', color=K, lw=.85, mutation_scale=8))
    c.text(82.8, 25.3, 'Match initial profiles', 'center')
    c.text(82.8, 29.3, 'Keep settings fixed', 'center')


def predictions(c, data):
    c.panel(1, 52, 'b', 'Predicted surface finish under two histories')
    s = data['exchange']
    a = c.axis(14, 60, 147, 36,
               xlabel='Total turns of rings A and B in contact / characteristic turn count',
               ylabel='Normalised state, s')
    a.set(xlim=(0, 4), ylim=(0, 1.06), xticks=np.arange(0, 4.1, .5),
          xticklabels=['0', '0.5', '1', '1.5', '2', '2.5', '3', '3.5', '4'],
          yticks=[0, .25, .5, .75, 1], yticklabels=['0', '0.25', '0.5', '0.75', '1'])
    t = np.linspace(0, s, 180)
    a.plot(t, np.exp(-t), color=K, lw=1.06)
    a.fill_between(t+s, np.exp(-t-s), np.exp(-t), color=P['blue_light'], lw=0)
    a.plot([s, s], [np.exp(-s), 1], color=G, lw=.7, ls=':')
    a.plot(t+s, np.exp(-t), color=S['pink'], lw=1.25)
    a.plot(t+s, np.exp(-s-t), color=S['blue'], lw=1.25, ls='--')
    a.plot([s, s], [1, np.exp(-s)], ls='none', marker='o', mfc=WHITE,
           mec=G, mew=.75, ms=4.3, zorder=5)
    a.text(s, 1.09, 'Exchange', ha='center', va='bottom', size=6.5, weight='bold')
    a.text(.65, .84, 'Uninterrupted grinding', size=6.5, weight='bold')
    a.text(.65, .71, 'Surface travel is proportional to ring turns', size=6.5)
    a.plot([.6, .51], [.69, np.exp(-.51)], color=G, lw=.55)
    a.text(2.70, .89, 'Ring smoothing', size=6.5, weight='bold')
    a.text(2.70, .76, 'The incoming surface resets the state', size=6.5)
    a.plot([2.64, 2.45], [.74, np.exp(-.45)], color=G, lw=.55)
    a.text(2.11, .36, 'Wheel conditioning', size=6.5, weight='bold')
    a.text(2.11, .23, 'Travel continues to accumulate', size=6.5)
    a.plot([2.06, 2.15], [.21, np.exp(-2.15)], color=G, lw=.55)


def timing(c):
    c.panel(1, 111, 'c', 'When to measure the replacement ring')
    c.text(5.4, 117.8, 'Divide the turns of ring B in contact by the')
    c.text(5.4, 121.8, 'characteristic count to obtain u. The gap falls')
    c.text(5.4, 125.8, 'as exp(−u). Open circles mark the model limits')
    c.text(5.4, 129.8, 'as u approaches zero from above (0+).')
    c.text(5.4, 136.2, 'Measure finish after the first short cut.')
    c.text(5.4, 140.2, 'Compare predictions at the same u > 0.', bold=True)
    scale = c.rule(92, 137, 67, (0, 1), [0, .25, .5, .75, 1])
    c.text(125.5, 143.6, 'Fraction of the limiting gap remaining', 'center')
    c.text(81, 112, 'Relative turns, u', 'center', bold=True)
    for i, turns in enumerate([0, .5, 1, 1.5, 2]):
        y = 116.3+i*4.45
        c.text(81, y, '0+' if i == 0 else f'{turns:g}', 'center')
        c.rect(92, y-1.08, scale(np.exp(-turns))-92, 2.16, P['blue'], S['blue'])


class Exchange(FigureRenderer):
    def draw(self, fig, data):
        c = Canvas(fig, HEIGHT)
        apparatus(c, data)
        predictions(c, data)
        timing(c)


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
    receipt = Exchange(FigureSpec('exchange', W, HEIGHT), Archive()).render(out)
    receipt['outputs']['pdf']['path'] = 'exchange.pdf'
    (out / 'exchange.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n',
                                       encoding='utf8', newline='\n')
    print('exchange', receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
