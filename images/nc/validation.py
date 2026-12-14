"""Reproduce the Results decomposition and the worked validation example.

No fit or feature calculation. Uses recorded target, prediction, selection and
split rows. Plot dimensions are in mm, MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess

from render import (CORE, SPLITS, W, K, L, G, WHITE, S, P, ROOT, REV, MYVIS, FIGURES,
                    FigureRenderer, FigureSpec, Canvas, Frozen, fig3, saved,
                    subset, single, trace, floats)


class Evidence(Frozen):
    def provenance(self):
        record = super().provenance()
        record["recipe_sha256"] = {
            "images/nc/" + name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("render.py", "validation.py")}
        return record


class Decomposition(FigureRenderer):
    def draw(self, fig, d):
        fig3(Canvas(fig, self.spec.height_mm), d, include_exchange=False)


def folded(d, split):
    rows = [r for r in subset(d["18.selection"], split=split)
            if "16" in r["test_blocks"].split()]
    assert len(rows) == 6 and len({r["band"] for r in rows}) == 6
    for k in ("chosen_hz", "training_blocks", "test_blocks", "fold"):
        assert len({r[k] for r in rows}) == 1
    chosen = single(rows, band=rows[0]["chosen_hz"])
    assert min(floats(rows, "inner_mae")) == float(chosen["inner_mae"])
    train, test = [set(map(int, chosen[k].split())) for k in ("training_blocks", "test_blocks")]
    assert not train & test
    order = sorted(CORE, key=lambda b: float(single(d["6.clock"], block_id=b)["global_rank"]))
    assert order[6] == 16
    if split == "forward":
        assert train == set(order[:6]) and test == {16}
    else:
        assert test == ({16} if split == "block" else {3, 6, 16})
        assert train == set(CORE) - test
    return rows, chosen, train, test


def band_name(s):
    return "–".join(f"{float(x)/1000:g}" for x in s.split("-"))


def design(c, d):
    c.panel(1, 2.7, "a", "Forecast for run 16 at 60 rpm")
    c.text(2, 9, "Passes 1–5    Observe", bold=True)
    c.text(45, 9, "Passes 6–20    Forecast all 15 values before observing any of them", bold=True)
    for j in range(1, 21):
        x = 1.6 + 8.1*(j-1)
        c.rect(x, 12.2, 7.4, 5.8, P['blue'] if j <= 5 else WHITE, G)
        c.text(x+3.7, 15.1, str(j), 'center', size=6.4, bold=j <= 5)
    c.line([(41.72,6.8),(41.72,19.6)],K,.8)
    c.text(1.6, 22, "Reference inputs", bold=True)
    c.text(26, 22, "Wheel speed, workpiece speed, depth, planned progression, acquisition order and early recording cadence")
    c.panel(1, 30, "b", "Vibration features from the first five passes")
    for i, name in enumerate(["X", "Y", "Z"]):
        y = 36 + 5.7*i
        c.text(2, y, name, bold=True)
        for j in range(5):
            c.rect(8+5.8*j, y-1.5, 4.4, 3, P['blue_light'], G)
    c.text(19.7, 53.5, "8 s per recording", 'center')
    for x0, x1 in [(37,45),(104,112)]:
        c.ax.annotate('',xy=(x1,42),xytext=(x0,42),
                      arrowprops=dict(arrowstyle='-|>',lw=.8,color=K,mutation_scale=8))
    bands = ["100-1000","1000-3000","3000-5000","5000-7000","7000-10000","5000-10000"]
    scale = c.rule(49, 50.7, 52, (0,10), list(range(0,11,2)))
    for i,band in enumerate(bands):
        lo, hi = [scale(int(n)/1000) for n in band.split("-")]
        c.rect(lo,34.3+i*2.63,hi-lo,1.82,P['blue'] if i<5 else P['gold'],G,.5)
    c.text(75,58, "Candidate passbands (kHz)", 'center')
    c.text(114,36.6,"For each band",bold=True)
    for j,name in enumerate(["RMS for each axis", "Log level and two log ratios", "Mean over passes 1–5"]):
        c.text(114,41.3+j*4.65,name)
    c.panel(1, 65, "c", "Select the band by grouped ridge validation within the training runs")
    c.key(126,65,"Selected",'D',P['blue'],K)
    c.key(148,65,"Other",'o',WHITE,G)
    c.panel(1, 117.7, "d", "Refit, then score the withheld pass sequence")
    for x, txt, style, marker, fill, line in [
            (83,'Measured','-','o',K,K),(110,'Reference','--','o',WHITE,G),
            (137,'With vibration','-','s',P['blue'],S['blue'])]:
        c.line([(x-4,117.7),(x+4,117.7)],line,.75,style)
        c.point(x,117.7,marker,fill,line,3.5)
        c.text(x+5.1,117.7,txt,size=6.1)
    for i, (split, label) in enumerate(SPLITS):
        rows, chosen, train, test = folded(d,split)
        dx = 51.2*i
        centre = 37.4+dx
        c.text(centre,71.5,["Hold out run 16","Hold out 60 rpm","Train on earlier runs"][i],
               'center',bold=True,size=7)
        c.text(centre,76.1,f"{len(train)} training runs  /  {len(test)} test " + ('run' if len(test)==1 else 'runs'),
               'center',size=6.3)
        x = c.rule(17+dx,105.5,39,(4,12),[4,6,8,10,12])
        for j,band in enumerate(bands):
            y = 80.9+j*4.2
            if i==0:
                c.text(13.5,y,band_name(band),'right',size=6.3)
            row=single(rows,band=band)
            best = row is chosen
            end=x(float(row['inner_mae']))
            c.line([(x(4),y),(end,y)],S['blue'] if best else L,.8)
            c.point(end,y,'D' if best else 'o',P['blue'] if best else WHITE,K if best else G,4.4)
        c.text(centre,112.6,'Inner MAE (nm)','center',size=6.3)
        c.text(centre,123.5,band_name(chosen['band'])+' kHz selected','center',bold=True)
        a=c.axis(15+dx,127,43.5,25.7,xlabel='Pass',ylabel='Roughness (nm)' if i==0 else '')
        a.set(xticks=[6,10,15,20],xlim=(5.5,20.5),yticks=[85,95,105],ylim=(80,110))
        scores=[]
        for model,role in [('base','base'),('nested','vibration')]:
            series=sorted(subset(d['18.predictions'],split=split,design=model),
                          key=lambda r:int(r['position']))
            score=single(d['18.by_block'],split=split,design=model)
            assert int(score['rpm'])==60 and score['fold']==chosen['fold']
            assert [int(r['position']) for r in series]==list(range(6,21))
            assert all(r['band_hz']==score['band_hz'] for r in series)
            if model=='nested':
                assert score['band_hz']==chosen['band']
            else:
                trace(a,floats(series,'position'),floats(series,'measured_nm'),'observed','Measured')
            trace(a,floats(series,'position'),floats(series,'predicted_nm'),role,model)
            scores.append(float(score['mae_nm']))
        c.text(centre,166.5,f"Run 16 MAE   {scores[0]:.2f}  →  {scores[1]:.2f} nm",'center',bold=True)
    c.text(13.5,76.1,'kHz','right',bold=True,size=6.2)


class Validation(FigureRenderer):
    def draw(self, fig, d):
        design(Canvas(fig, self.spec.height_mm), d)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination",type=Path)
    out = p.parse_args().destination.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        p.error("Choose a new external render directory")
    if subprocess.check_output(['git','-C',str(MYVIS),'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('MyVis revision mismatch')
    task = dict(scope='core',clock='earlyClock',learner='ridge',seed='fixed',block=16)
    for cls,stem,h,queries,notes in [
        (Decomposition,'decomposition',88,FIGURES[3][2],
         'Run 3, then scores across all 13 primary runs. Identical numeric panels to the earlier Fig. 3a–d.'),
        (Validation,'validation',170,[
            saved('6.clock',index=1),saved('18.selection',scope='core',clock='earlyClock'),
            saved('18.by_block','18.predictions',**task)],
         'Pass-5 retrospective forecasts. Run 16 is in all three test designs. '
         'Six candidate bands, recorded inner errors and 15 retained later predictions per curve. '
         'Axis cells in b show sampling windows, not amplitude. The overlapping band is 5–10 kHz.')]:
        receipt = cls(FigureSpec(stem,W,h), Evidence(queries,notes)).render(out)
        receipt['outputs']['pdf']['path']=stem+'.pdf'
        (out/(stem+'.json')).write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n',
                                       encoding='utf8',newline='\n')
        print(stem, receipt['validation']['compliant'])


if __name__ == '__main__':
    main()
