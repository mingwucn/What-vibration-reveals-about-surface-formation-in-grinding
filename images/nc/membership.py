"""Render the correspondence and membership plate from retained archive rows.

python -B images/nc/membership.py <new external directory>
MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880. No modelling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from render import (CORE, Canvas, FigureRenderer, FigureSpec, Frozen, ROOT, REV,
                    MYVIS, W, P, K, G, L, WHITE, single, subset, saved)


class Archive(Frozen):
    def provenance(self):
        record = super().provenance()
        record['recipe_sha256'] = {
            'images/nc/' + name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('render.py', 'membership.py')}
        return record


def correspondence(c, rows):
    assert len(rows) == 320 and len(subset(rows, match_status='ambiguous')) == 314
    assert single(rows, match_status='excluded')['pass_key'] == '1-01'
    conflicts = subset(rows, match_status='contradictory')
    assert [r['pass_key'] for r in conflicts] == ['8-18', '8-19', '8-20', '9-01', '9-02']
    assert [int(r['row']) for r in conflicts] == list(range(158, 163))
    assert all(r['pass_id'] == 'unknown' for r in rows)
    assert sum(r['archive_ra_um'] != '' for r in rows if int(r['archive_block']) in CORE) == 259
    c.panel(1, 2.6, 'a', 'Correspondence between vibration and roughness records')
    c.text(47.5, 8, 'Pass within the archived run', 'center', bold=True)
    c.text(2.1, 36, 'Archived run', 'center', rotation=90)
    for j in range(20):
        x = 12.5+3.7*j
        c.text(x, 12.6, str(j+1), 'center', size=6)
        for i in range(16):
            y = 16.2+2.77*i
            if j == 0:
                c.text(8.8, y, str(i+1), 'right', size=6, bold=i+1 not in CORE)
            row = single(rows, pass_key=f'{i+1}-{j+1:02}')
            fill = WHITE if row['match_status'] == 'excluded' else P['blue_light']
            c.rect(x-1.64, y-1.18, 3.28, 2.36, fill if i+1 in CORE else P['gold'])
            if row['match_status'] != 'ambiguous':
                c.point(x, y, 'x' if row['match_status'] == 'excluded' else 's', K, K, 3.4)
    c.text(90, 10, '320 vibration recordings', bold=True, size=7)
    c.point(91, 16.2, 'x', K, K, 4.2)
    c.text(94, 16.2, '1 recording without a retained target', bold=True)
    c.text(94, 20.2, 'Run 1, pass 1')
    c.point(91, 26.2, 's', K, K, 3.8)
    c.text(94, 26.2, '5 rows with conflicting settings (158–162)', bold=True)
    c.text(94, 30.2, 'Run 8, passes 18–20 and run 9, passes 1–2')
    c.text(94, 36.2, '314 other proposed pairs', bold=True)
    c.text(94, 40.2, 'No independent pass identifiers')
    c.line([(90, 44.7), (162, 44.7)], L, .55)
    c.rect(90, 48.2, 2.8, 2.4, P['gold'], G)
    c.text(94, 49.4, 'Runs 7–9 omitted from the primary analysis')
    c.rect(90, 54.9, 2.8, 2.4, P['blue_light'], G)
    c.text(94, 56.1, '259 pairs retained across 13 runs')


def assignments(c, d):
    order = sorted(CORE, key=lambda b: float(single(d['6.clock'], block_id=b)['global_rank']))
    rpm = {b: int(single(d['18.by_block'], block=b)['rpm']) for b in order}
    assert order[6] == 16 and rpm[16] == 60
    c.panel(1, 66, 'b', 'Outer folds in acquisition order')
    c.key(82, 66, 'Training', 'o', WHITE, G)
    c.key(103, 66, 'Test', 's', P['blue'], K)
    c.line([(119, 66), (121, 66)], G, .7)
    c.text(122.5, 66, 'Later run, unused')
    c.text(1, 73, 'Run', bold=True)
    c.text(1, 77.5, 'Ring speed (rpm)')
    for i, b in enumerate(order):
        x = 39+10*i
        c.text(x, 73, str(b), 'center', bold=b == 16)
        c.text(x, 77.5, str(rpm[b]), 'center', color=G)
    c.line([(1, 80.7), (163, 80.7)], G, .55)
    c.line([(1, 93.2), (163, 93.2)], L, .55)
    folds = [('block', 16, 'Hold out run 16'), ('rpm', 16, 'Hold out 60 rpm')]
    folds.extend(('forward', b, f'Forecast run {b}') for b in order[6:])
    for i, (split, target, name) in enumerate(folds):
        rows = [r for r in subset(d['18.selection'], split=split)
                if str(target) in r['test_blocks'].split()]
        assert len(rows) == 6 and len({(r['training_blocks'], r['test_blocks']) for r in rows}) == 1
        train, test = [set(map(int, rows[0][key].split())) for key in ('training_blocks', 'test_blocks')]
        assert test == ({b for b in order if rpm[b] == 60} if split == 'rpm' else {target})
        assert train == (set(order[:order.index(target)]) if split == 'forward' else set(order)-test)
        y = 84.3+5.3*i+(2.0 if split == 'forward' else 0)
        c.text(1, y, name)
        for j, b in enumerate(order):
            x = 39+10*j
            if b in train:
                c.point(x, y, 'o', WHITE, G)
            elif b in test:
                c.point(x, y, 's', P['blue'], K, 5)
            else:
                c.line([(x-1, y), (x+1, y)], G, .7)


class Membership(FigureRenderer):
    def draw(self, fig, d):
        c = Canvas(fig, self.spec.height_mm)
        correspondence(c, d['25.linkage'])
        assignments(c, d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    out = parser.parse_args().destination.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        parser.error('Choose a new external staging directory')
    git = ['git', '-C', str(MYVIS)]
    if (subprocess.check_output(git+['rev-parse', 'HEAD'], text=True).strip() != REV or
            subprocess.check_output(git+['status', '--porcelain', '--untracked-files=no'])):
        raise ValueError('Unexpected MyVis checkout')
    queries = [saved('25.linkage'), saved('6.clock', index=1),
               saved('18.selection', scope='core', clock='earlyClock'),
               saved('18.by_block', scope='core', split='block', clock='earlyClock',
                     learner='ridge', design='base')]
    notes = ('320 archived recordings. Primary population excludes runs 7–9. '
             'Recorded outer memberships for run 16, its speed and all seven '
             'chronological tests. Pass identifiers remain unverified.')
    receipt = Membership(FigureSpec('membership', W, 132), Archive(queries, notes)).render(out)
    receipt['outputs']['pdf']['path'] = 'membership.pdf'
    (out/'membership.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+'\n',
                                        encoding='utf8', newline='\n')
    print('membership', receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
