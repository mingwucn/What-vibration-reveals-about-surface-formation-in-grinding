"""Grain-contact illustration and archived profiles for the main article.

No trajectory, force or material-removal model is run here. Panels a and b
are geometrical sketches only. The profile and response panels read archived
outputs from separate pilot and joint calculations.
"""
import numpy as np
from matplotlib.patches import Polygon


def spec(r):
    return (169, fig5, [
        r.saved('7.sections', '12.grit.cpp'),
        r.saved('7.forces', mesh='w6h1', shape='mixed', preload='1.0', stiffness=10000, n=64),
        r.saved('12.grain', block=3, seed=42, n=4000, density=2, h0='0.0002'),
        r.saved('12.changes', '12.change_blocks', scope='core', advance='0.02', outcome='Ra')],
        'a,b: schematic sections. c: minimum indentation from archived loads and '
        'the prescribed contact law. d: EVD-007 pilot run 3 site 1 seed 42, first '
        '400 sample centres of 2000, mm times 1000. e: EVD-012 run 3, 4000 samples '
        'and partial recovery. f,g: 13 runs at 2% advance, early minus late in nm.')


def sketch(c):
    from render import G, K, P, S
    ax = c.ax
    c.panel(1, 2.7, 'a', 'Abrasive grain trajectory')
    c.panel(49, 2.7, 'b', 'Interference and recovery')
    c.text(1, 8, 'Along the cut', color=G)
    c.text(49, 8, 'Across the cut', color=G)
    # Longitudinal view in a frame attached to the workpiece. The path is
    # parabolic in the local longitudinal offset. The scale is illustrative.
    c.rect(1, 29, 44, 14, P['blue_light'])
    c.line([(1, 29), (45, 29)], S['blue'], .9)
    x = np.linspace(2, 44, 180)
    ax.plot(x, 36-(x-23)**2/24, color=K, ls='--', lw=.8, zorder=4)
    grain = [(11, 16), (17, 10), (29, 11), (34, 18), (28, 30), (23, 36), (16, 27)]
    ax.add_patch(Polygon(grain, fc=P['neutral_light'], ec=G, lw=.8))
    ax.add_patch(Polygon([(11, 16), (22, 19), (23, 36), (16, 27)], fc=P['blue'], ec=G, lw=.45))
    ax.add_patch(Polygon([(22, 19), (34, 18), (28, 30), (23, 36)], fc=P['mint_light'], ec=G, lw=.45))
    c.line([(17, 10), (22, 19), (29, 11)], G, .5)
    ax.annotate('', (43, 13), (34, 13), arrowprops=dict(arrowstyle='-|>', color=K, lw=.8))
    c.text(38.5, 10, 'Motion', 'center', size=6.2)
    c.text(1.5, 32, 'Surface', size=6.1)
    c.point(23, 36, fill=K, ms=3.1)
    c.text(23, 40.1, 'Workpiece', 'center')
    c.text(23, 47, 'Dashed line shows the tip path', 'center', size=6.2)
    # Transverse view at one encounter. The loaded tip lies below the surface
    # left after recovery. Displacements are exaggerated for legibility.
    x = np.linspace(49, 98, 451)
    tip = 39-((x-74)/3.65)**2
    top = 23
    depth = np.maximum(tip-top, 0)
    final = top+depth**2/(depth+6)
    ax.fill_between(x, final, 43, fc=P['blue_light'])
    ax.fill_between(x, top, final, fc=P['gold'])
    ax.fill_between(x, final, top+depth, fc=P['pink'])
    ax.fill_between(x, 11, np.minimum(tip, top), where=tip>=11, fc=P['neutral_light'])
    c.line([(49, top), (98, top)], G, .7, '--')
    ax.plot(x[tip>=11], tip[tip>=11], color=K, lw=.85)
    ax.plot(x, final, color=S['blue'], lw=1.1)
    c.text(74, 16, 'Grain tip', 'center', bold=True)
    c.line([(87, 23), (98, 16)], G, .55)
    c.text(99, 16, 'Incoming height')
    c.line([(78, 28), (92, 28), (98, 25)], G, .55)
    c.text(99, 25, 'Removed')
    c.line([(74, 37), (91, 37), (98, 33)], G, .55)
    c.text(99, 33, 'Recovered')
    c.line([(66, 30), (58, 39)], S['blue'], .6)
    c.text(56, 41.2, 'Final profile', 'center', size=6.2)
    ax.annotate('', (74, 39), (74, top), arrowprops=dict(arrowstyle='<->', color=K, lw=.7,
                                                        shrinkA=0, shrinkB=0))
    c.text(71.4, 29, 'h', 'center', size=7, style='italic')
    c.text(84, 47, 'Interference h = removed + recovered thickness', 'center', size=6.2)


def indentation(c, d):
    from render import G, P, S, floats
    c.panel(122, 2.7, 'c', 'Indentation bound')
    c.text(122, 8, 'No stock advance', color=G)
    assert 'profile(5*c.n,.003)' in d['12.grit.cpp']
    forces = d['7.forces']
    assert len(forces) == 4
    cap = 1000*(min(floats(forces, 'minimum'))/1e5)**(2/3)
    assert round(cap, 3) == 3.942
    px = c.rule(123, 39, 35, (0, 4.5), [0, 1, 2, 3, 4])
    for y, label, value, col in [(20, 'Maximum stock', 3, 'blue'), (32, 'Minimum indentation', cap, 'pink')]:
        c.text(123, y-4.5, label)
        c.rect(123, y-1.8, px(value)-123, 3.6, P[col], S[col])
        c.text(px(value)+1.3, y, f'{value:.3f}' if value>3 else '3')
    c.text(140.5, 47, 'Height (µm)', 'center')


def profiles(c, d):
    from render import G, S
    c.panel(1, 54, 'd', 'Simulated profiles in run 3, full removal')
    raw = np.asarray(d['7.sections'])
    assert raw.shape == (3, 3, 2000)
    # The two histories share the same initial stock. Each sample is at the
    # centre of a 2 µm cell. Show the first 0.8 mm of site 1 on the same scale.
    profiles = raw[:, :2, :400]*1000
    assert np.isfinite(profiles).all() and profiles.min() >= -1e-7 and profiles.max() <= 3.0001
    assert np.allclose(profiles[0, 0], profiles[0, 1])
    c.text(2, 82, 'Profile height (µm)', 'center', rotation=90)
    for j, (name, col) in enumerate([('Retained profile', S['blue']), ('Reset before each pass', G)]):
        x0 = 10+47*j
        c.text(x0+15.5, 60, name, 'center', bold=True)
        for i, step in enumerate([1, 5, 20]):
            a = c.axis(x0, 64+13*i, 31, 10.3)
            a.plot((np.arange(400)+.5)*.002, profiles[i, j], color=col, lw=.65)
            a.set(xlim=(0, .8), ylim=(-.05, 3.12), yticks=[0, 3])
            if i == 2:
                a.set_xticks([0, .4, .8], ['0', '0.4', '0.8'])
            else:
                a.set_xticks([])
                a.spines['bottom'].set_visible(False)
            if not j:
                c.text(47.6, 69+13*i, f'Pass {step}', 'center', size=6.2)
    c.text(49, 109, 'Transverse position (mm)', 'center')


def trajectory(c, d):
    from render import floats, G, legend, S, subset
    c.panel(94, 54, 'e', 'Run 3 with partial recovery')
    a = c.axis(106, 66, 56, 34.3, xlabel='Pass', ylabel='Simulated roughness (µm)')
    for mode, name, col, ls in [(0, 'Retain', S['blue'], '-'), (1, 'Reset', G, '--'),
                                 (2, '2% advance', S['pink'], '-.')]:
        rows = sorted(subset(d['12.grain'], mode=mode), key=lambda r: int(r['position']))
        assert [int(r['position']) for r in rows] == list(range(1, 21))
        a.plot(floats(rows, 'position'), floats(rows, 'ra'), label=name, color=col, ls=ls, lw=1)
    a.set(xlim=(1, 20), xticks=[1, 5, 10, 15, 20])
    legend(a, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.08))


def changes(c, d):
    from render import CORE, G, K, L, P, WHITE, single
    c.panel(1, 116, 'f', 'Median at 2% advance')
    c.panel(53, 116, 'g', 'Decrease by run at 2% advance')
    c.key(116, 116, 'Measured', 'o')
    c.key(140, 116, 'Simulated', 's', P['pink'])
    x = c.rule(3, 157, 39, (0, 16), [0, 4, 8, 12, 16])
    for i, first in enumerate([1, 2]):
        r = single(d['12.changes'], first=first)
        c.text(3, 123+16*i, f'Early mean, passes {first}–5')
        for j, (what, mark, fill) in enumerate([('observed', 'o', WHITE), ('predicted', 's', P['pink'])]):
            n = -1000*float(r[what])
            y = 128+i*16+j*5
            c.line([(3, y), (x(n), y)], L, 1)
            c.point(x(n), y, mark, fill)
            c.text(x(n)+2, y, f'{n:.2f}', size=6.3)
    c.text(22.5, 165.7, 'Decrease (nm)', 'center')
    axes = []
    c.text(54, 142, 'Decrease (nm)', 'center', rotation=90)
    for i, first in enumerate([1, 2]):
        a = c.axis(63+53*i, 128, 46.5, 29, xlabel='Run')
        c.text(86+53*i, 123, f'Early mean, passes {first}–5', 'center')
        for j, block in enumerate(CORE):
            r = single(d['12.change_blocks'], first=first, block=block)
            u, v = [-1000*float(r[k]) for k in ('measured', 'simulated')]
            a.plot([j-.12, j+.12], [u, v], color=G, lw=.6)
            for xx, yy, mark, fill in [(j-.12, u, 'o', WHITE), (j+.12, v, 's', P['pink'])]:
                a.plot(xx, yy, marker=mark, ms=3.6, mew=.58, mfc=fill, mec=K)
        a.set_xticks(range(len(CORE)), CORE)
        a.axhline(0, color=L, lw=.55, ls='--')
        axes.append(a)
    bounds = (min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes))
    for a in axes:
        a.set_ylim(*bounds)


def fig5(c, d):
    sketch(c)
    indentation(c, d)
    profiles(c, d)
    trajectory(c, d)
    changes(c, d)
