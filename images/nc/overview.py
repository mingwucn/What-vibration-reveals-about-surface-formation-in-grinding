"""Restore the seven-panel campaign overview with the pass-5 ridge comparison.

Run python -B images/nc/overview.py <new external directory>. The original
Blender render and panels a–e,g are reused without rerunning simulations.
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880 at 164.6 × 170 mm.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import overview as original  # The archived drawing primitives use scripts/render.py.

ROOT = original.ROOT
COMMIT = 'fa9a5114b3b6845fa5ee85f8094492a2d88d5003'
SCENE = 'evidence/runs/P2_overview_v1/renders/contact.png'
FORECAST = dict(scope='core', split='block', clock='earlyClock', learner='ridge',
                seed='fixed', design='nested', control='base', blocks=13, targets=195)
SOURCES = {
    '5.passes': (f'evidence/runs/{original.MECH}/passes.csv', {}),
    '15.polar': ('evidence/neutral/polar.csv', {}),
    '14.plot_pairs': (f'evidence/runs/{original.LOW}/plot_pairs.csv', {}),
    '18.summary': ('evidence/runs/P2_pass5ml_20261213T081839Z/summary.csv', FORECAST),
    '15.simulation': ('evidence/neutral/simulation.csv', dict(scope='core', split='block')),
}


def identities():
    """Require exact archived bytes for the drawing code, Blender image and tables."""
    paths = [path for path, _ in SOURCES.values()] + [SCENE]
    paths += ['images/scripts/' + name for name in ('overview.py', 'render.py', 'visual_specs.json')]
    tree = subprocess.check_output(['git', 'ls-tree', '-r', COMMIT, '--', *paths],
                                   cwd=ROOT, text=True)
    blobs = {line.split('\t')[1]: line.split()[2] for line in tree.splitlines()}
    results = {}
    for path in paths:
        raw = (ROOT / path).read_bytes()
        blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
        if blob != blobs[path]:
            raise ValueError('Unexpected source ' + path)
        results[path] = dict(path=path, blob=blob, sha256=hashlib.sha256(raw).hexdigest())
    return results


class Archive(original.Frozen):
    def __init__(self):
        pins = identities()
        self.inputs = {ROOT / path: pins[path]['sha256'] for path, _ in SOURCES.values()}
        self.sources = {
            key: dict(evidence=f'EVD-{int(key.split(".")[0]):03}', **pins[path], filters=filters)
            for key, (path, filters) in SOURCES.items()
        }
        current = json.loads((HERE / 'sources.json').read_bytes())['files']['18.summary']
        if self.sources['18.summary'] != dict(current, filters=FORECAST):
            raise ValueError('Pass-5 source differs from the Article')
        self.scene = pins[SCENE]
        self.recipe = {p: v['sha256'] for p, v in pins.items() if p.startswith('images/')}
        self.recipe['images/nc/overview.py'] = original.digest(Path(__file__))

    def load(self):
        data = super().load()
        for path, selector in SOURCES.values():
            k = Path(path).stem
            data[k] = [row for row in data[k]
                       if all(row[field] == str(v) for field, v in selector.items())]
        keys = [f'{b}-{j:02d}' for b in range(1, 17) for j in range(1, 21)]
        if [r['pass_key'] for r in data['passes']] != keys:
            raise ValueError('Unexpected archive sequence')
        if [r['pass_key'] for r in data['passes'] if not r['measured_ra_um']] != ['1-01']:
            raise ValueError('Unexpected pairing')
        if len(data['polar']) != 1728 or len(data['plot_pairs']) != 214:
            raise ValueError('Incomplete turn maps or spectral pairs')
        if len(data['simulation']) != 4 or any(r['count'] != '13' for r in data['simulation']):
            raise ValueError('Unexpected shared-contact population')
        return data

    def provenance(self):
        return dict(myvis_revision=original.REV, commit=COMMIT, sources=self.sources,
                    schematic=self.scene, recipe_sha256=self.recipe,
                    notes='Archive order, logarithmic XYZ RMS and roughness in nm. '
                          'Nominal turns clipped at ±12 dB. Fixed and scaled 1–3 kHz spectra. '
                          'Panel f uses only timing known through pass 5 for 195 later targets. '
                          'Panel g uses the target recording time for progression on 259 paired '
                          'passes. Only roughness is converted from µm to nm. Both withhold runs.')


def forecast(c, rows):
    """Display archived reference and nested ridge errors with equal weight per run."""
    scores = {row['metric']: row for row in rows}
    if len(scores) != len(rows) or set(scores) != {
            'mae_nm', 'mse_nm2', 'mean_nm2', 'within_nm2', 'signed_nm'}:
        raise ValueError('Unexpected ridge comparison')
    c.heading(1, 31.5, 'f', 'Ridge forecasts at pass 5 for 195 later passes')
    c.rect(1.2, 25.9, 3.5, 2.1, original.BLUE, original.B)
    c.note(6, 26.95, 'Squared error of run mean', 6.1)
    c.rect(35, 25.9, 3.5, 2.1, original.CREAM, original.G)
    c.note(39.9, 26.95, 'Centred pass error', 6.1)
    c.note(93.5, 27, 'MAE (nm)', 6, 'right', True)
    start, scale = 23, .51
    for y, field, label in [(20.2, 'reference', 'Reference'), (12.9, 'value', '+ Early vibration')]:
        c.note(1, y, label, 6.2)
        x = start
        for k, fill, edge in [('mean_nm2', original.BLUE, original.B),
                              ('within_nm2', original.CREAM, original.G)]:
            value = float(scores[k][field])
            w = scale * value
            c.rect(x, y - 2.4, w, 4.8, fill, edge, .45)
            c.note(x + w/2, y, f'{value:.2f}', 6, 'center')
            x += w
        c.note(93.5, y, f"{float(scores['mae_nm'][field]):.3f}", 6.3, 'right', True)
    c.line([(start, 7.2), (start + scale*110, 7.2)], original.GREY)
    for value in range(0, 101, 20):
        x = start + scale*value
        c.line([(x, 6.4), (x, 7.2)], original.GREY, .45)
        c.note(x, 5, str(value), 5.6, 'center')
    c.note(start + scale*55, 1.7, 'Mean squared error (nm²)', 6.1, 'center')


class Overview(original.FigureRenderer):
    def draw(self, fig, data):
        sheet = original.Plate(fig)
        original.top(sheet, ROOT / SCENE, data['passes'])
        original.atlas(sheet, data['passes'])
        original.turns(sheet, data['polar'])
        original.frequency(sheet, data['plot_pairs'])
        forecast(sheet, data['summary'])
        original.contact(sheet, data['simulation'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    out = parser.parse_args().destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error('Use a new external staging directory')
    git = ['git', '-C', str(original.VENDOR)]
    if (subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip() != original.REV or
            subprocess.check_output(git + ['status', '--porcelain', '--untracked-files=no'])):
        raise ValueError('Unexpected MyVis checkout')
    spec = original.FigureSpec('overview', original.WIDTH, original.HEIGHT)
    receipt = Overview(spec, Archive()).render(out)
    receipt['outputs']['pdf']['path'] = 'overview.pdf'
    original.write(out / 'overview.json', receipt)
    print(spec.stem, receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
