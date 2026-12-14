"""Pass-5 forecasts from archived predictions on the primary grinding runs.

MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880, 164.6 × 154 mm.
Run python -B images/scripts/pass5_models.py FRESH_EXTERNAL_DIRECTORY.
No fits or raw signals. The same ridge-selected band is used across learners.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess

from prediction_plates import Sheet
from render import (ROOT, VENDOR, RUNS, WIDTH, REV, BLUE, GOLD, STROKE, WHITE,
                    LINE, GREY, INK, RECIPE, FigureSpec, FigureRenderer,
                    IFigureEvidence, check, digest, dot, write)


RETURN = "a519604549a4cb48f5b7c866c68631d51a8847f9"
ML = RUNS / "P2_pass5ml_20261213T081839Z"
PARTS = RUNS / "P2_pass5parts_20261213T081839Z"
SOURCES = {
    "matched": (ML / "summary.csv",
                "f3482bf7fd1e4269cc394ce59de84295b37dc9f05f3f39f836b643fb3b7e68db",
                "0b73b16704f6c38b612e478d9ea81f3699f86275"),
    "ridge": (PARTS / "pass5_summary.csv",
              "2eb1e2540a68ea43bc6fa8ae2a69d6d7fba9631e766ad981585b717a4a39ca36",
              "fbfc6a5c264b22a798eae5985cf651e8c2526c12"),
    "individual": (PARTS / "pass5_by_block.csv",
                   "f324c80a61923d8ca1ec62b14ce5dd09d977fc0e40bba6af46fbb72fa40ed1bc",
                   "d2f85b12316ea38ea4fcc891b03befcba7acf48b"),
}
LEARNERS = [("ridge","fixed","Ridge"), ("forest","ensemble","Random forest"),
            ("lightgbm","42","LightGBM")]
DESIGNS = ["low", "high", "nested", "stylus", "stylusPlus"]
SPLITS = [("block","Run",13), ("rpm","Speed",13), ("forward","Chronological",7)]


def read(key):
    with SOURCES[key][0].open(encoding="utf-8-sig",newline="") as f:
        return [r for r in csv.DictReader(f) if r["clock"]=="earlyClock" and r.get("scope","core")=="core"]


def single(rows, **keys):
    result, = [r for r in rows if all(r[k]==v for k,v in keys.items())]
    return result


class Forecasts(IFigureEvidence):
    def verify(self):
        for path, expected, blob in SOURCES.values():
            check(path,expected)
            raw=path.read_bytes()
            if hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()!=blob:
                raise ValueError(f"Unexpected source blob {path}")

    def load(self):
        rows=read("matched")
        ridge=read("ridge")
        individual=read("individual")
        results={}
        for learner,seed,label in LEARNERS:
            for split,description,n in SPLITS:
                for design in DESIGNS:
                    for metric in ["mae_nm","mean_nm2","within_nm2"]:
                        keys=dict(split=split,design=design,metric=metric,control="base")
                        r=single(rows,learner=learner,seed=seed,**keys)
                        assert (int(r["blocks"]),int(r["targets"]))==(n,n*15)
                        assert math.isclose(float(r["reference"])-float(r["value"]),float(r["gain"]),abs_tol=1e-10)
                        if learner=="ridge" and design=="nested":
                            other=single(ridge,**keys)
                            for field in ("value","reference","gain","min_delete","max_delete","positive"):
                                assert math.isclose(float(r[field]),float(other[field]),abs_tol=1e-10)
                        results[(learner,split,design,metric)]=r
        runs=[]
        for j in range(4,17):
            pair=[single(individual,split="block",design=k,rank=str(j)) for k in ("base","nested")]
            assert pair[0]["keys"]==pair[1]["keys"] and pair[0]["passes"]=="15"
            runs.append((pair[0]["block"],*[float(r["mae_nm"]) for r in pair]))
        assert {int(b) for b,*_ in runs}==set(range(1,17))-{7,8,9}
        return {"|".join(k):v for k,v in results.items()},runs

    def provenance(self):
        return {
            "myvis_revision": REV,
            "claim": "A common selected band changes mean and trajectory errors differently across learners.",
            "population": "13 primary runs, positions 6 to 20, rank and cadence known by pass 5.",
            "encodings": {
                "a": "Mean held-run MAE in nm at fixed, ridge-selected and metrology inputs.",
                "b": "Ridge MAE per withheld block in recording order, nm.",
                "c": "MAE gain in nm. Bars omit one scored block at a time, no refits.",
                "d": "Squared run-mean and centred error, equal run averages in nm squared."
            },
            "sources": {k: {"source":p.relative_to(ROOT).as_posix(),"sha256":sha,"commit":RETURN,"blob":blob}
                        for k,(p,sha,blob) in SOURCES.items()}
        }


def table(c,results):
    c.head(1,"a","Forecast errors for passes 6–20")
    c.note(163,151,"13 held-out runs, 195 passes",6.6,"right")
    xcols=[48,70,92,114,136,162]
    c.line([(1,146.5),(163.5,146.5)],INK,.7)
    c.note(1,142.7,"Equal-run MAE (nm)",6.6,bold=True)
    c.note(85,142.7,"Base + early vibration",6.6,"center",True)
    c.line([(54,139.8),(117,139.8)],GREY,.4)
    c.note(142,142.7,"Base + early stylus",6.6,"center",True)
    c.line([(120,139.8),(163,139.8)],GREY,.4)
    for x,t in zip([1,*xcols],["Learner","Base","1–3 kHz","5–10 kHz","Selected","Stylus","Both"]):
        c.note(x,136.4,t,6.6,"left" if x==1 else "right",True)
    c.line([(1,133.5),(163.5,133.5)],GREY,.45)
    for i,(learner,_,name) in enumerate(LEARNERS):
        y=129.7-i*6.4
        c.note(1,y,name,6.8)
        cells=[results[learner,"block",k,"mae_nm"] for k in DESIGNS]
        vals=[float(cells[0]["reference"])]+[float(r["value"]) for r in cells]
        for x,v in zip(xcols,vals):
            c.note(x,y,f"{v:.3f}",6.9,"right",v==min(vals))
    c.line([(1,113),(163.5,113)],INK,.7)
    c.note(1,109.3,"Ridge selects the band in training folds. The last column adds this band to the stylus model. Bold marks each row minimum.",6.5)


def paired(c,runs):
    c.head(1,"b","Ridge forecasts for each held-out run",102.5)
    c.key(14,97,"Base","o",WHITE)
    c.key(38,97,"Add selected band","s",BLUE)
    x=lambda v:10+v*2.92
    for i,(block,b,a) in enumerate(runs):
        y=91.3-i*4.08
        c.note(6,y,block,6.25,"right",block=="13")
        c.line([(x(a),y-.79),(x(b),y+.79)],GREY if block=="13" else LINE,.95)
        dot(c.base,x(b),y+.79,"o",WHITE,3.9)
        dot(c.base,x(a),y-.79,"s",BLUE,3.8)
    c.line([(10,39.5),(x(20),39.5)],GREY,.5)
    for v in range(0,21,5):
        c.line([(x(v),39.5),(x(v),38.6)],GREY,.5)
        c.note(x(v),36.4,str(v),6.1,"center")
    c.note(39.2,32.7,"Run MAE (nm)",6.45,"center")


def gains(c,results):
    c.head(77,"c","Gain from the selected vibration band",102.5)
    c.note(77,97,"Learner",6.3,bold=True)
    c.note(124,97,"Omit one scored run",6.3,"center",True)
    c.note(151,97,"Gain",6.3,"right",True)
    c.note(163,97,"Wins",6.3,"right",True)
    x=lambda v:103+(v+2.1)*6.35
    c.line([(x(0),40),(x(0),95)],GREY,.45,ls="--")
    symbols=[("o",BLUE),("s",GOLD),("^",WHITE)]
    for i,(split,label,n) in enumerate(SPLITS):
        top=92.8-18.7*i
        c.note(77,top,label,6.35,bold=True)
        for k,(learner,_,title) in enumerate(LEARNERS):
            y=top-4.45*(k+1)
            r=results[learner,split,"nested","mae_nm"]
            lo,hi,v=[float(r[name]) for name in ("min_delete","max_delete","gain")]
            assert -2.1<lo<=v<=hi<3.6
            c.note(77,y,title,6.25)
            c.line([(x(lo),y),(x(hi),y)],GREY,.77)
            for end in [lo,hi]:
                c.line([(x(end),y-.57),(x(end),y+.57)],GREY,.55)
            dot(c.base,x(v),y,*symbols[k],4.2)
            c.note(151,y,f"{v:.3f}".replace("-","−"),6.3,"right")
            c.note(163,y,r["positive"]+"/"+str(n),6.3,"right")
    c.line([(x(-2.1),39.5),(x(3.6),39.5)],GREY,.5)
    for v in [-2,-1,0,1,2,3]:
        c.line([(x(v),39.5),(x(v),38.6)],GREY,.5)
        c.note(x(v),36.4,str(v).replace("-","−"),6.2,"center")
    c.note(121,32.7,"MAE gain (nm)",6.45,"center")


def components(c,results):
    c.head(1,"d","Where does the forecast improve?",26.8)
    c.note(163,26.8,"Run holdout, mean squared errors (nm²)",6.5,"right")
    c.line([(1,23.5),(163,23.5)],INK,.65)
    c.note(1,20,"Learner",6.45,bold=True)
    c.note(35,20,"Squared error of run mean",6.45,bold=True)
    c.note(103,20,"Centred error within run",6.45,bold=True)
    c.line([(1,17.2),(163,17.2)],GREY,.45)
    for i,(learner,_,title) in enumerate(LEARNERS):
        y=14-i*5.39
        c.note(1,y,title,6.4)
        for j,metric in enumerate(["mean_nm2","within_nm2"]):
            r=results[learner,"block","nested",metric]
            old,new=[float(r[field]) for field in ["reference","value"]]
            x=35+68*j
            c.note(x+10,y,f"{old:.3f}",6.5,"right")
            c.note(x+14,y,"→",6.8,"center")
            c.note(x+29,y,f"{new:.3f}",6.5,"right")
            change=float(r["gain"])
            c.note(x+58,y,("Gain " if change>0 else "Loss ")+f"{abs(change):.3f}",6.5,"right",i==0)
    c.line([(1,.65),(163,.65)],INK,.65)


class Plate(FigureRenderer):
    def draw(self,fig,data):
        s=Sheet(fig,self.spec.height_mm)
        results={tuple(k.split("|")):r for k,r in data[0].items()}
        table(s,results)
        paired(s,data[1])
        gains(s,results)
        components(s,results)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path)
    out=parser.parse_args().destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error("Choose a fresh destination outside the paper")
    if subprocess.check_output(["git","-C",VENDOR,"rev-parse","HEAD"],text=True).strip()!=REV:
        raise ValueError("Unexpected MyVis revision")
    name="p2_pass5_models"
    render=Plate(FigureSpec(name,WIDTH,154),Forecasts())
    receipt=render.render(out/"images")
    receipt["outputs"]["pdf"]["path"]=f"images/{name}.pdf"
    (out/"receipts").mkdir()
    write(out/"receipts"/(name+".json"),receipt)
    recipe=[Path(__file__),Path(__file__).with_name("prediction_plates.py"),
            Path(__file__).with_name("render.py"),RECIPE]
    write(out/"manifest.json",{
        "schema":"autocam-sealed-publication-v1",
        "purpose":"Comparison of retained pass-5 models under matched inputs and splits.",
        "source_revision":RETURN, "myvis_revision":REV,
        "sources":render.evidence.provenance()["sources"],
        "recipe_sha256":{p.resolve().relative_to(ROOT).as_posix():digest(p) for p in recipe},
        "files":{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    })


if __name__=="__main__":
    main()
