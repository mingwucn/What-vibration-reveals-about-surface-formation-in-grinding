"""Typeset the two MyVis Nature TikZ figures using archived TASK-003 rows."""
from pathlib import Path
from hashlib import sha256, sha1
import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "evidence/runs"
PINS = {'pass5ml': 'feb957d4441048f8de96d585f71d269e5200d0de',
        'contactsplit': 'a49b5d35a786b9663bb32b3d10d93166e4b49bc3',
        'inspection': '81f8912f1c783ef91e08e0328dd1a25c55e0fa85'}


def records(job, file):
    stamp = '20261213T081839Z' if job == 'pass5ml' else '20261213T105952Z'
    d = RUNS / f'P2_{job}_{stamp}'
    manifest = (d/'manifest.json').read_bytes()
    assert sha1(b'blob %d\0' % len(manifest) + manifest).hexdigest() == PINS[job]
    data = (d/file).read_bytes()
    assert sha256(data).hexdigest() == json.loads(manifest)['files'][file]['sha256']
    for r in csv.DictReader(io.StringIO(data.decode('utf8'))):
        if r['scope'] == 'core':
            yield r


def macro(name, text):
    return '\\def\\'+name+'{'+str(text)+'}'


def inspection():
    """Join the two retained summaries on cohort, split, clock, learner and design."""
    errors = {}
    for r in records('pass5ml', 'summary.csv'):
        if (r['clock'], r['learner'], r['seed'], r['metric'], r['control']) != (
                'earlyClock', 'ridge', 'fixed', 'mae_nm', 'base'):
            continue
        if r['design'] in ('nested', 'stylus', 'stylusPlus'):
            sp = r['split']
            assert errors.setdefault((sp, 'base'), r['reference']) == r['reference']
            errors[sp, r['design']] = r['value']
            assert (r['blocks'], r['targets']) == (('7','105') if sp=='forward' else ('13','195'))

    def primary(r):
        return r['design']=='uniform' or (r['learner'],r['clock'],r['rule']) == ('ridge','earlyClock','first')

    table = {}
    for r in records('inspection', 'inspection_summary.csv'):
        if not r['omitted_block'] and primary(r):
            k = r['split'],r['percentile'],r['budget'],r['design']
            assert k not in table
            table[k] = r
    for pct, word in [('90','Ninety'),('80','Eighty')]:
        totals = []
        for sp in ('block','rpm','forward'):
            row = [table[sp,pct,'late3',k] for k in ('uniform','base','nested')]
            assert len({r['high_passes'] for r in row}) == 1
            n = 7 if sp=='forward' else 13
            assert all((int(r['targets']),int(r['total_checks'])) == (15*n,3*n) for r in row)
            vals = [f"{float(errors[sp,k]):.3f}" for k in ('base','nested')]
            totals.append('/'.join(vals+[row[0]['high_passes']]+[r['misses'] for r in row]))
        yield macro('miss'+word, ','.join(totals))

    costs = []
    for key in ('uniform','base','nested','stylus','stylusPlus'):
        r = table['forward','90','total5',key]
        assert int(r['total_checks']) == 35 and int(r['targets']) == 105
        mae = '---' if key=='uniform' else f"{float(errors['forward',key]):.3f}"
        costs.append('/'.join([mae]+[r[k] for k in ('early_checks','late_checks','misses','high_passes')]))
    yield macro('costRows', ','.join(costs))

    cases = {('block','11'):'held',('forward','1'):'later'}
    schedules = {}
    for r in records('inspection','inspection_schedule.csv'):
        case = cases.get((r['split'],r['block']))
        if case and primary(r) and r['percentile']=='90' and r['budget'] in ('late3','total5'):
            schedules.setdefault((case,r['budget'],r['design']),[]).append(r)
    for key, rows in schedules.items():
        rows.sort(key=lambda r:int(r['position']))
        assert [int(r['position']) for r in rows]==list(range(6,21))
    for case in cases.values():
        base, nested, uniform = [schedules[case,'late3',k] for k in ('base','nested','uniform')]
        for field in ('threshold_nm','high','measured_nm'):
            assert all(a[field]==b[field]==c[field] for a,b,c in zip(base,nested,uniform))
        yield macro(case+'Threshold',f"{float(base[0]['threshold_nm']):.2f}")
        for name, series, field in [('Measured',base,'measured_nm'),('Base',base,'predicted_nm'),
                                    ('Vibration',nested,'predicted_nm')]:
            yield macro(case+name,' '.join(f"({r['position']},{float(r[field]):.6f})" for r in series))
        high = [r for r in base if r['high']=='1']
        yield macro(case+'Peaks',','.join(f"{r['position']}/{float(r['measured_nm']):.3f}" for r in high))
        for name, series in [('Base',base),('Vib',nested)]:
            pos = [r['position'] for r in series if r['selected']=='1']
            assert len(pos)==3
            yield macro(case+name+'Checks',','.join(pos))
    five = {tuple(r['position'] for r in schedules['later','total5',k] if r['selected']=='1')
            for k in ('uniform','base','nested')}
    assert len(five)==1
    yield macro('fiveChecks',','.join(five.pop()))


def contact():
    block = {(r['split'],r['block'],r['selection']):r for r in records('contactsplit','block_mae.csv')}
    pairs = {(r['split'],r['candidate']):r for r in records('contactsplit','contrasts.csv')
             if not r['omitted'] and r['reference']=='progress'}
    for split,word in [('block','Block'),('rpm','Speed')]:
        dots = []
        for n in [1,2,3,4,5,6,10,11,12,13,14,15,16]:
            old, new = [block[split,str(n),key] for key in ('progress','independent')]
            x,y = [float(old[k])-float(new[k]) for k in ('Ra_nm','V')]
            assert -11 < x < 11 and -.55 < y < .58
            dots.append(f"{n}/{x:.6f}/{y:.6f}/{int(x>0 and y>0)}")
        yield macro('dots'+word,','.join(dots))
        yield macro('wins'+word,pairs[split,'independent']['both_wins'])
    for method in ('progress','joint','shared','independent'):
        nums=[]
        for sp in ('block','rpm'):
            row = pairs[sp,'joint' if method=='progress' else method]
            side = 'reference' if method=='progress' else 'candidate'
            nums += [f"{float(row[side+'_Ra_nm']):.3f}", f"{float(row[side+'_V']):.6f}"]
        yield macro('mae'+method,'/'.join(nums))


def build(write, only=None):
    tmp=Path(tempfile.gettempdir()).resolve()
    if tmp.is_relative_to(ROOT):
        raise RuntimeError('Choose a temp directory outside the project')
    for fn in (inspection,contact):
        name=fn.__name__
        if only and name != only:
            continue
        p=HERE/(name+'.tex')
        marker='% Archived values\n'
        old=p.read_text(encoding='utf8')
        head,rest=old.split(marker)
        tail=rest.split('% End values\n')[1]
        new=head+marker+'\n'.join(fn())+'\n% End values\n'+tail
        if not write:
            assert old==new, name+' figure data differ from verified inputs'
            print(name,'data checked')
            continue
        with tempfile.TemporaryDirectory(dir=tmp,prefix='task003-tikz-') as work:
            d=Path(work)
            wrapper=(r'\documentclass[tikz,border=0pt]{standalone}\usepackage[T1]{fontenc}'
                     r'\usepackage{helvet,mathtools,siunitx}\usetikzlibrary{arrows.meta,calc}'
                     r'\begin{document}'+'\n'+new+r'\end{document}')
            (d/'art.tex').write_text(wrapper,encoding='utf8')
            env=dict(os.environ,TEXINPUTS=ROOT.as_posix()+os.pathsep+os.environ.get('TEXINPUTS',''))
            result=subprocess.run(['pdflatex','-halt-on-error','-interaction=nonstopmode','art.tex'],
                        cwd=d,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
            if result.returncode:
                raise RuntimeError(result.stdout.decode(errors='replace')[-1000:])
            p.write_text(new,encoding='utf8',newline='\n')
            shutil.copyfile(d/'art.pdf',HERE/(name+'.pdf'))
            print(name,'typeset')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write',action='store_true',help='Refresh TeX data blocks and standalone PDFs')
    ap.add_argument('--only',choices=('inspection','contact'),help='Select a single figure')
    args=ap.parse_args()
    build(args.write,args.only)
