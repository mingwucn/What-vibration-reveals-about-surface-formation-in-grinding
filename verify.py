"""Check reported arithmetic using retained tables only. Python 3.10+."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / 'evidence/derived/nc/supplementary.json').read_bytes())['tables']


def require(ok, context):
    if not ok:
        raise ValueError(context)


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def table(n):
    return rows(ROOT / INDEX[f'SupplementaryData{n}.csv']['path'])


def check(value, expected, context):
    require(math.isclose(value, float(expected), rel_tol=1e-9, abs_tol=1e-9),
            (context, value, expected))


def integrity():
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, path = line.split('  ', 1)
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path)
    require(len(INDEX) == 19, 'table count')
    for item in INDEX.values():
        data = (ROOT / item['path']).read_bytes()
        require(hashlib.sha256(data).hexdigest() == item['sha256'], item)
        require(hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest() == item['blob'], item)
    print('Snapshot and 19 table identities verified')


def forecasts():
    path = (ROOT / INDEX['SupplementaryData6.csv']['path']).with_name('predictions.csv')
    errors = defaultdict(dict)
    keys = 'scope split clock learner seed design'.split()
    for r in rows(path):
        key = tuple(r[k] for k in keys) + (r['block'],)
        pos = int(r['position'])
        require(pos not in errors[key], key)
        errors[key][pos] = abs(float(r['measured_nm']) - float(r['predicted_nm']))
    scores = defaultdict(dict)
    for r in table(6):
        key = tuple(r[k] for k in keys)
        block = r['block']
        e = errors.pop(key + (block,))
        require(set(e) == set(range(6, 21)), key)
        scores[key][block] = mean(e.values())
        check(scores[key][block], r['mae_nm'], (key, block))
    require(not errors, 'unmatched predictions')
    count = 0
    for r in table(7):
        if r['metric'] != 'mae_nm':
            continue
        key = tuple(r[k] for k in keys)
        a, b = scores[key[:-1]+(r['control'],)], scores[key]
        require(a.keys() == b.keys() and len(a) == int(r['blocks']), key)
        x, y = mean(a.values()), mean(b.values())
        check(x, r['reference'], key)
        check(y, r['value'], key)
        check(x-y, r['gain'], key)
        count += 1
        if (r['clock']=='earlyClock' and r['design']=='nested' and
            r['split'] in ('block','rpm') and r['seed'] in ('fixed','ensemble','42')
            and (r['learner']!='forest' or r['seed']=='ensemble')):
            print(*key[:2], r['learner'], f'{x:.3f} -> {y:.3f} nm',
                  sum(a[i]>b[i] for i in a), 'improved of', len(a))
    print(count, 'MAE comparisons verified')


def inspection():
    for design in ('uniform','base','nested'):
        selected = [r for r in table(13) if
                    (r['scope'],r['split'],r['percentile'],r['budget'],r['design']) ==
                    ('core','forward','90','late3',design) and
                    (r['rule']=='uniform' if design=='uniform' else
                     (r['learner'],r['clock'],r['rule'])==('ridge','earlyClock','first'))]
        require(len(selected)==len({r['block'] for r in selected})==7, design)
        require(all(r['positions']=='8 13 18' for r in selected), design)
        totals = [sum(int(r[k]) for r in selected) for k in ('late_checks','high_passes','misses')]
        require(totals == [21,3,3], (design, totals))
        print(design, '21 checks, 3 of 3 high passes missed')


def physical():
    contact = list(table(16))
    summary = list(table(17))
    for r in summary:
        for role in ('reference','candidate'):
            for outcome in ('Ra','V'):
                values = [float(s[r['metric']]) for s in contact
                          if (s['scope'],s['split'],s['model'],s['outcome']) ==
                          (r['scope'],r['split'],r[role],outcome)]
                require(len(values)==int(r['blocks']), r)
                check(mean(values), r[role+'_'+outcome], r)
    spectra = defaultdict(list)
    keys = 'scenario cohort split convention candidate'.split()
    for s in table(18):
        spectra[tuple(s[k] for k in keys)].append(s)
    n = len(spectra)
    for r in table(19):
        group = spectra.pop(tuple(r[k] for k in keys))
        require(len(group)==int(r['blocks']), r)
        for k in ('mae_db','mse_db2','magnitude_db2','pattern_db2'):
            check(mean(float(s[k]) for s in group), r[k], r)
    require(not spectra, 'unmatched spectra')
    print(len(summary), 'contact and', n, 'spectral summaries verified')


if __name__ == '__main__':
    integrity()
    forecasts()
    inspection()
    physical()
