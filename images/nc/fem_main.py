"""Figure 4. Read retained EVD-007 field samples and compare the two spectral paths."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize


def spec(r):
    return (169, fig4, [
        r.saved('7.field'), r.saved('7.forces', key='c84'),
        r.saved('5.frequency', order=2),
        r.saved('19.spectra', scenario='reference', block=3),
        r.saved('21.spectral_differences', scenario='reference', cohort='core', split='block', block=3),
        r.saved('19.summary', '21.summary', scenario='reference', cohort='core', split='block')],
        'Static c84 field, 30 µm approach, 0° rotation, 600× displacement, sampled grid, '
        'no native connectivity. Independent dynamic comparison at 1–3 kHz with equal-run '
        'MAEs over 13 retained runs. Conversion of support power to sensor output is assumed.')


def ring_field(c, d):
    """Draw the archived polar grid with its saved in-plane deformations, not an FE mesh."""
    from render import G, K, P, S, W, single

    field = d['7.field']
    x0, y0, ux, uy, angles, loads = (field[k] for k in ('x', 'y', 'ux', 'uy', 'angle', 'load'))
    case = single(d['7.forces'], key='c84', mesh='w6h1', depth='30', shape='mixed',
                  n='64', preload='1.0', stiffness='10000')
    radii = np.hypot(x0, y0)
    np.testing.assert_allclose(np.rad2deg(angles), [0, 103, 118, 144, 160, -103, -118, -144, -160])
    np.testing.assert_allclose(radii, np.broadcast_to(np.linspace(101.02, 106.98, 13)[:, None], (13, 721)))
    np.testing.assert_allclose(x0 + 1j*y0, radii * np.exp(1j*np.linspace(0, 2*np.pi, 721)), atol=1e-10)
    np.testing.assert_allclose(loads[0], float(case['maximum']), atol=1e-9)
    np.testing.assert_allclose([ux[:, 0], uy[:, 0]], [ux[:, -1], uy[:, -1]], atol=1e-10)
    assert ux.shape == uy.shape == x0.shape and np.isfinite([ux, uy]).all()
    magnitude = 1000*np.hypot(ux, uy)
    radial = 1000*(x0*ux + y0*uy)/radii
    scale = Normalize(4, 21)
    assert magnitude.min() >= scale.vmin and magnitude.max() <= scale.vmax
    cmap = LinearSegmentedColormap.from_list('displacement',
              [P['gold_light'], P['gold'], P['mint'], P['blue'], S['blue'], K])

    ax = c.fig.add_axes([.5/W, 1-72/c.h, 81/W, 66/c.h])
    ax.set(xlim=(-151, 168), ylim=(-130, 130), aspect='equal')
    ax.set_axis_off()
    x, y = x0 + 600*ux, y0 + 600*uy
    ax.pcolormesh(x, y, magnitude, shading='gouraud', cmap=cmap, norm=scale, rasterized=True)
    for j in (0, -1):
        ax.plot(x[j], y[j], color=G, lw=.35)
    ax.plot(x0[-1], y0[-1], color=G, lw=.58, dashes=(3, 2))
    # The arrows locate the wheel and eight supports. Their lengths encode no force scale.
    for i, phi in enumerate(angles):
        j = round(np.rad2deg(phi)*2) % 720
        pt = np.array([x[-1, j], y[-1, j]])
        normal = np.array([np.cos(phi), np.sin(phi)])
        ax.annotate('', pt + 2*normal, pt + (30 if i == 0 else 17)*normal,
                    arrowprops=dict(arrowstyle='-|>', lw=.86, mutation_scale=7, color=K,
                                    shrinkA=0, shrinkB=0))
    ax.text(131, 12, 'Wheel', ha='center', fontsize=6.5, weight='bold')
    ax.text(131, -15, f'{loads[0]:.2f} N', ha='center', fontsize=6.5)
    ax.text(-133, 6, 'Eight', ha='center', fontsize=6.3)
    ax.text(-133, -6, 'supports', ha='center', fontsize=6.3)
    ax.text(0, 55, '90°', ha='center', fontsize=6.3)
    ax.text(0, 40, f'{radial[-1, 180]:.2f} µm outward', ha='center', fontsize=6.5)
    ax.annotate('', (0, y[-1, 180]-7), (0, 68), arrowprops=dict(arrowstyle='->', lw=.7))
    ax.text(4, 7, '0°', ha='center', fontsize=6.3)
    ax.text(4, -10, f'{-radial[-1, 0]:.2f} µm inward', ha='center', fontsize=6.5)
    ax.annotate('', (51, 0), (x[0, 0]-3, 0), arrowprops=dict(arrowstyle='->', lw=.7))
    ax.plot([-47, -27], [-44, -44], color=G, lw=.58, dashes=(3, 2))
    ax.text(-21, -44, 'Unloaded', fontsize=6.2, va='center')
    ax.text(0, -65, 'Displacement ×600', fontsize=6.3, ha='center')
    c.text(40, 73.9, 'Displacement magnitude (µm)', 'center', size=6.5)
    scale_ax = c.fig.add_axes([8/W, 1-79/c.h, 64/W, 2.8/c.h])
    scale_ax.imshow(np.linspace(4, 21, 256)[None, :], aspect='auto', extent=(4, 21, 0, 1),
                    cmap=cmap, norm=scale, interpolation='bilinear')
    scale_ax.set(yticks=[], xticks=[4, 8, 12, 16, 21])
    scale_ax.spines[['left', 'top', 'right']].set_visible(False)
    scale_ax.tick_params(axis='x', length=2, pad=1.6, labelsize=6)


def fig4(c, d):
    from render import CORE, G, K, P, S, floats, legend, single, subset
    c.panel(1, 2.5, 'a', 'Static finite-element model of the loaded ring')
    c.panel(85, 2.5, 'b', 'Measured peaks of the 5–10 kHz envelope')
    c.panel(85, 50, 'c', 'Two paths for the same excitation')
    c.panel(1, 88, 'd', 'Normalised spectral shape in run 3')
    c.panel(85, 88, 'e', 'Run 3 relative to the training mean')
    c.panel(1, 139, 'f', 'Mean absolute error across 13 held runs')
    ring_field(c, d)
    ax = c.axis(96, 13, 66, 25, xlabel='Run', ylabel='Frequency (Hz)')
    for i, block in enumerate(CORE):
        for j, (name, mark, col) in enumerate([('X', 'o', 'blue'), ('Y', 's', 'gold'), ('Z', '^', 'pink')]):
            row = single(d['5.frequency'], block=block, axis=name)
            if j == 0:
                ax.hlines(2*float(row['rpm'])/60, i-.485, i+.485, color=K, lw=.85)
            ax.plot(i+(j-1)*.30, float(row['median']), marker=mark, mfc=P[col], mec=K,
                    ms=3.1, mew=.45, ls='none', label=name if i == 0 else None)
    ax.set_xticks(range(len(CORE)), CORE)
    ax.set_xlim(-.65, len(CORE)-.35)
    ax.set_ylim(0, 3)
    ax.set_yticks([0, 1, 2, 3])
    legend(ax, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.04))
    c.line([(134, 9), (138, 9)], K, .85)
    c.text(140, 9, '2× nominal rate', size=6.1)

    # Distinguish a calculated support reaction from the measured fixture acceleration.
    c.text(86, 62, 'Grain impact', bold=True)
    for yy, name, stroke, mode, output in [
            (57, 'Ring FEM', S['pink'], '--', 'Support PSD'),
            (67, 'Flat gain', S['blue'], '-.', 'Impact PSD')]:
        c.line([(102, 62), (106, 62), (106, yy), (110, yy)], color=G)
        c.line([(110, yy), (115, yy)], color=stroke, lw=1, ls=mode)
        c.text(117, yy, name)
        c.ax.annotate('', (143, yy), (132, yy),
                      arrowprops=dict(arrowstyle='->', lw=.7, color=G))
        c.text(145, yy, output, size=6.3)
    c.text(86, 75, 'Test against measured fixture acceleration', bold=True)
    c.text(86, 80, 'Transfer from supports to sensor is unmeasured', size=6.3, color=G)

    for i, (key, x, ylabel) in enumerate([('19.spectra', 12, 'Normalised level (dB)'),
                                          ('21.spectral_differences', 96, 'Difference (dB)')]):
        ax = c.axis(x, 98, 65.8, 29, xlabel='Frequency (kHz)', ylabel=ylabel)
        rows = sorted(d[key], key=lambda r: int(r['hz']))
        np.testing.assert_array_equal(floats(rows, 'hz'), np.arange(1000, 3001))
        for model, label, col, style in [('measured', 'Measured', K, '-'),
                                         ('structural', 'Ring FEM', S['pink'], '--'),
                                         ('flat', 'Flat', S['blue'], '-.')]:
            ax.plot(floats(rows, 'hz', .001), floats(rows, model+('_delta_db' if i else '_db')),
                    lw=.6 if model == 'measured' else .9, color=col, ls=style, label=label)
        ax.set(xticks=[1, 1.5, 2, 2.5, 3], xlim=(1, 3))
        legend(ax, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.02))
    for i, (key, name, ref, upper) in enumerate([('19.summary', 'Shape', 'empirical', 10),
                                                 ('21.summary', 'Difference', 'zero', 3)]):
        rows = subset(d[key], candidate='structural') if i else d[key]
        r1, r2 = single(rows, control='flat'), single(rows, control=ref)
        vals = [float(r1['candidate_db' if i else 'structural_db']), float(r1['control_db']),
                float(r2['control_db'])]
        x0 = 25+83*i
        c.text(x0+23, 145, name+' MAE (dB)', 'center', bold=True)
        x = c.rule(x0, 162, 46, (0, upper), list(range(0, upper+1, 2 if not i else 1)))
        for j, (label, val, col) in enumerate(zip(('Ring FEM', 'Flat', 'Training mean'), vals,
                                                   ('pink', 'blue', 'mint'))):
            y = 149.4+j*4.4
            c.text(x0-2, y, label, 'right', size=6.2)
            c.rect(x0, y-.94, x(val)-x0, 1.88, P[col], S[col])
            c.text(x0+56, y, f'{val:.3f}', 'right', size=6.1)
