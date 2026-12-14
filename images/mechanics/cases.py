"""Compose the discussion plates from frozen solution samples and reported scores.

python -B images/mechanics/cases.py FRESH_DIRECTORY [stem ...]
"""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge

from draw import A, B, G, K, L, P, S, W, PROFILE, HERE, ROOT, IFigureEvidence, FigureSpec, Plate
from memory_panels import MemoryPanels, load_memory, INPUTS as MEMORY
from grain_panels import GrainPanels, load_grain, INPUTS as GRAIN

LOCK = json.loads((HERE / "case_sources.json").read_bytes())
INPUTS = {
    **MEMORY, **GRAIN,
    "pathway": ["diagnostics.csv", "transfer.csv", "spectra.csv", "summary.csv"],
    "transient": ["response.csv", "transients.npz"] +
                 [f"fine{rpm}_{n}.csv" for n in (2048, 4096) for rpm in (60, 80)],
    "mixture": ["fixture.csv", "contrasts.csv", "scenarios.csv", "blocks.csv"],
    "coupling": ["bench.csv", "joint_components.csv"],
}
# Height in mm, figure number, illustrative panel(s). Letters follow the original panels.
CASES = {"memory": (84, 35, "c, time grid in d"), "pathway": (91, 37, "c"),
         "transient": (43, 38, "f"), "mixture": (90, 39, "c sectors and e"),
         "encounter": (44, 40, "f"), "advance": (85, 41, "d"), "coupling": (51, 30, "e")}


def col(records, key):
    return np.array([float(row[key]) for row in records])


class Archive(IFigureEvidence):
    def __init__(self, stem):
        self.stem = stem
        self.inputs = {name: LOCK[name] for name in INPUTS[stem]}
        self.records = {}

    def provenance(self):
        _, number, sketch = CASES[self.stem]
        return dict(revision=PROFILE, inputs=self.inputs, figure=number, schematic=sketch)

    def verify(self):
        for item in self.inputs.values():
            raw = (ROOT / item["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == item["sha256"], item
            assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == item["blob"]

    def rows(self, name, **keys):
        if name not in self.records:
            with (ROOT / self.inputs[name]["path"]).open(encoding="utf-8-sig", newline="") as f:
                self.records[name] = list(csv.DictReader(f))
        return [r for r in self.records[name] if all(r[k] == v for k, v in keys.items())]

    def one(self, name, **keys):
        result, = self.rows(name, **keys)
        return result

    def load(self):
        if self.stem in MEMORY:
            return load_memory(self.stem, self.rows)
        if self.stem in GRAIN:
            return load_grain(self.stem, self.rows)
        return getattr(self, self.stem)()

    def pathway(self):
        scenarios = ["mesh3", "reference", "step25", "loss01", "loss04", "soft", "stiff"]
        scores = [self.one("summary.csv", cohort="core", split="block", scenario=s, control="flat")
                  for s in scenarios]
        assert all(r["n"] == "13" for r in scores)
        diag = [self.one("diagnostics.csv", depth_um="40", scenario=s) for s in scenarios[:2]]
        assert [r["load_key"] for r in diag] == ["c104"]*2
        raw = self.rows("transfer.csv", scenario="mesh3", depth_um="40")
        ref = self.rows("transfer.csv", scenario="reference", depth_um="40")
        assert len(raw) == len(ref) == 161
        np.testing.assert_array_equal(col(raw, "hz"), col(ref, "hz"))
        np.testing.assert_allclose(np.abs(col(raw, "delta_db")).max(), float(diag[0]["matched_max_db"]))
        curves = {}
        for scenario in ("soft", "reference", "stiff"):
            r = self.rows("spectra.csv", scenario=scenario, block="3")
            np.testing.assert_array_equal(col(r, "hz"), np.arange(1000, 3001))
            curves[scenario] = col(r, "structural_db")
            np.testing.assert_array_equal(curves.setdefault("measured", col(r, "measured_db")),
                                          col(r, "measured_db"))
        return dict(h=col(diag, "mesh_mm"), dofs=col(diag, "dofs"), hz=col(ref, "hz"),
                    delta=col(raw, "delta_db"), curves=curves,
                    errors=np.r_[col(scores, "structural_db"), float(scores[1]["control_db"])])

    def transient(self):
        rows = [self.one("response.csv", depth="30", key=k) for k in ("r4","r10","r3","r9")]
        assert [(r["h"], r["rpm"]) for r in rows] == [("2","60"),("2","80"),("1","60"),("1","80")]
        assert all(r["n"] == "512" for r in rows)
        for n in (2048, 4096):
            for rpm in (60, 80):
                rows.append(self.one(f"fine{rpm}_{n}.csv", depth="30", h="1", n=str(n), rpm=str(rpm)))
        assert all((r["roundcase"], r["kg"], r["damping"]) == ("False","0.1","0.03") for r in rows)
        with np.load(ROOT / self.inputs["transients.npz"]["path"]) as z:
            assert z["r9"].shape == (1536, 4, 9) and z["r0"].shape == (384, 4, 9)
            return dict(mixed=z["r9"][:, 1, 0], control=z["r0"][:, 1, 0],
                        harmonics=col(rows, "dynamic").reshape(4, 2))

    def mixture(self):
        support = []
        for h in ("4","3","2"):
            r = [self.one("fixture.csv", h=h, eta="0.02", mass="0.1", index="16",
                          ratio="1.0", spacing="25", band=b) for b in ("five","six")]
            support.append(col(r, "cos_sum"))
        contrasts = []
        for band in ("hi", "six"):
            r = [self.one("contrasts.csv", scope="core", window="center", upper=band, feature=axis)
                 for axis in ("XY","XZ","YZ")]
            assert all(v["n"] == "13" for v in r)
            contrasts.append(col(r, "mean"))
        scenarios = [self.one("scenarios.csv", rpm="60", mod="0.6", Q="8", share=s)
                     for s in ("0.0","0.5","1.0")]
        measured = self.one("blocks.csv", block_id="3", rpm="60.0")
        xy = np.array([[float(r[k]) for k in ("c0XY","c1XY")] for r in scenarios+[measured]])
        return dict(support=np.array(support), contrasts=np.array(contrasts), xy=xy)

    def coupling(self):
        steps = [self.one("bench.csv", block="3", density="2", seed="42", mode="0",
                          n=str(n), position="20", h0="0.0002") for n in (1000,2000,4000)]
        result = []
        for block in ("10","12","15"):
            pair = [self.one("joint_components.csv", scope="core", split="block", block=block,
                             outcome="V", model=model) for model in ("progress","joint")]
            assert float(pair[1]["betaV"]) == 0.
            result.append([*col(pair, "mae"), *col(pair, "centred_mse")])
        return dict(moment=np.column_stack([col(steps, k) for k in ("cut2","all2")]),
                    result=np.array(result))


def sector(ax, h, *, supports=False):
    """Illustrative curved cell strokes. No graph or field is inferred from samples."""
    half = 28
    layers = {4: 2, 3: 3, 2: 4, 1: 7}[h]
    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set(xlim=(-1, 1), ylim=(1.19, 2.28))
    ax.add_patch(Wedge((0, 0), 2, 90-half, 90+half, width=.55,
                       fc=P["blue_light"], ec=B, lw=.7))
    angle = np.deg2rad(np.linspace(-half, half, 6*layers+1))
    radii = np.linspace(1.45, 2, layers+1)
    for i, (inner, outer) in enumerate(zip(radii, radii[1:])):
        if i:
            ax.plot(inner*np.sin(angle), inner*np.cos(angle), color=B, lw=.42)
        line = np.where((np.arange(len(angle))+i) % 2, outer, inner)
        ax.plot(line*np.sin(angle), line*np.cos(angle), color=B, lw=.42)
    if supports:
        ax.set_ylim(1.2,2.97)
        ax.plot([0,0,-.09,.09,-.09,.09,0,0], [2,2.09,2.15,2.26,2.37,2.48,2.54,2.62],
                lw=.6,color=K)
        ax.add_patch(Rectangle((-.21,2.62),.42,.26,ec=G,fc=P["gold"],lw=.55))
    else:
        ax.annotate("", (0,2), (0,2.28), arrowprops=dict(arrowstyle="-|>", color=K,
                    lw=.6, mutation_scale=6, shrinkA=0, shrinkB=0))


class Cases(MemoryPanels, GrainPanels, Plate):
    def rule(self, x0, x1, y, color=L):
        self.f.add_artist(Line2D([x0/W, x1/W], [y/self.h]*2, lw=.5, color=color,
                                 transform=self.f.transFigure))

    def pathway(self, d):
        for i, (h, dof) in enumerate(zip(d["h"], d["dofs"])):
            x = .3 + 34*i
            a = self.ax(x, 59, 32, 19)
            if not i:
                self.head(a, x, 88, "c", "Ring sectors at the tool (schematic)")
            sector(a, h)
            self.text(x+16, 81, f"{h:g} mm limit", "center", size=6.5, weight="bold")
            self.text(x+16, 55, f"{dof:,.0f} DOF", "center", size=6.5)
        a = self.ax(83, 59, 79, 23)
        self.head(a, 71, 88, "d", "Change in support gain from 2 to 3 mm")
        a.axhline(0, lw=.5, ls="--", color=G)
        a.plot(d["hz"]/1000, d["delta"]*1000, color=B, lw=.7)
        a.set(xticks=[1,1.5,2,2.5,3], xlim=(1,3), xlabel="Frequency (kHz)", ylabel="Difference (dB × 1,000)")
        a = self.ax(12, 11, 82, 25)
        self.head(a, .3, 46, "e", "Support stiffness and spectral shape in run 3")
        for name,label,ink,ls in [("soft","1",S["gold"],":"), ("reference","10",B,"-"),
                                  ("stiff","100",S["pink"],"--"), ("measured","Measured",K,"-")]:
            a.plot(np.arange(1000,3001)/1000, d["curves"][name], color=ink, ls=ls,
                   label=label if name=="measured" else label+" kN/mm", lw=.85 if name!="measured" else .52)
        a.set(xticks=[1,1.5,2,2.5,3], xlim=(1,3), xlabel="Frequency (kHz)", ylabel="Level (dB)")
        a.legend(loc="lower center", ncol=4, bbox_to_anchor=(.50,1.02), frameon=False,
                 columnspacing=.8, handlelength=1.6, handletextpad=.4, borderaxespad=0)
        self.head(a, 100, 46, "f", "Shape error across 13 runs")
        self.text(100.4, 40.5, "Changed input", size=6.2, weight="bold")
        self.text(163, 40.5, "MAE (dB)", "right", size=6.2, weight="bold")
        self.rule(100, 163, 38)
        labels = ["3 mm mesh", "2 mm reference", "25 Hz step", "Loss factor 0.01",
                  "Loss factor 0.04", "1 kN/mm", "100 kN/mm", "Flat transmission"]
        for i, (label, v) in enumerate(zip(labels, d["errors"])):
            y = 35-4.3*i - (1.7 if i==7 else 0)
            self.text(100.4,y,label,size=6.3)
            self.text(163,y,f"{v:.5f}", "right",size=6.3)
        self.rule(100,163,6.3)

    def transient(self, d):
        for i in range(2):
            a = self.ax(1+20.5*i, 17.5, 20, 17.7)
            if not i:
                self.head(a,.3,40,"f","Elastic basis (schematic)")
            sector(a,2-i,supports=True)
            self.text(11+20.5*i,15,f"{2-i} mm", "center",size=6.3)
        self.text(21,9.5,"Nine load shapes", "center",size=6)
        self.text(21,5,"Eight support masses","center",size=6)
        a = self.ax(54,11,46,21)
        self.head(a,43,40,"g","Tool force at 80 rpm")
        for k,label,c,ls in [("mixed","Mixed",B,"-"),("control","Round",G,"--")]:
            a.plot(np.linspace(0,3,len(d[k])+1)[1:],d[k],label=label,color=c,ls=ls,lw=.8)
        a.set(xlim=(0,3), xticks=[0,1,2,3], yticks=[38,39,40], xlabel="Revolutions", ylabel="Force (N)")
        a.legend(loc="lower center",bbox_to_anchor=(.5,1.),frameon=False,ncol=2,
                 columnspacing=.9,handlelength=1.6, borderaxespad=0)
        self.head(a,105,40,"h","Relative second harmonic")
        cols=[112,125,144,163.5]
        for x,s in zip(cols,("mm","Steps","60 rpm","80 rpm")):
            self.text(x,33,s,"right",size=6.2,weight="bold")
        self.rule(106,164,30)
        for i, (h,n) in enumerate(((2,512),(1,512),(1,2048),(1,4096))):
            for x,s in zip(cols,[str(h),f"{n:,}",*[f"{v:.9f}" for v in d["harmonics"][i]]]):
                self.text(x,26-6.25*i,s,"right",size=6)
        self.rule(106,164,3.6)

    def mixture(self, d):
        # These drawings show the refinement sequence, not the support geometry.
        for i, h in enumerate((4,3,2)):
            x = 16+20*i
            a = self.ax(x, 68, 19, 12)
            if not i:
                self.head(a,.3,87,"c","Support projections by mesh (schematic sectors)")
            sector(a, h)
            self.text(x+9.5,65,f"{h} mm","center",size=6.5,weight="bold")
            for j in range(2):
                self.text(x+9.5,59-5.5*j,format(d["support"][i,j],".6f"),"center",size=6.4)
        self.rule(2,75,62)
        self.text(2,59,"5–6 kHz",size=6.2)
        self.text(2,53.5,"6–7 kHz",size=6.2)
        self.text(38,48,"Coherence of the two projected reactions","center",size=6)
        a = self.ax(94,55,66.5,23)
        self.head(a,82,87,"d","Measured change in coherence across 13 runs")
        a.axvline(0,color=G,ls="--",lw=.55)
        for j,(label,colr,marker) in enumerate([("Halves of 5–10 kHz",B,"o"),("Halves of 5–7 kHz",A,"s")]):
            vals = d["contrasts"][j]
            yy = np.array([2,1,0])+.13-.26*j
            a.hlines(yy,0,vals,color=colr,lw=1)
            a.plot(vals,yy,ls="none",marker=marker,color=colr,mfc=P[("blue","gold")[j]],
                   mew=.65,ms=4,label=label)
        a.set(xlim=(-.2,.53), xticks=[-.2,0,.2,.4], ylim=(-.55,2.55), yticks=[2,1,0],
              yticklabels=["XY","XZ","YZ"], xlabel="Upper minus lower coherence")
        a.legend(loc="lower center",bbox_to_anchor=(.52,1.),frameon=False,ncol=2,borderaxespad=0)

        a = self.ax(1,4,75,32)
        self.head(a,.3,39,"e","Timing of individual impacts (schematic)")
        a.set_axis_off()
        a.set(xlim=(-.5,14.5),ylim=(-.4,6.6))
        # Conceptual event marks only. No random process is run to draw panel e.
        for j,(label,offset) in enumerate([("Separate",0),("Shared",7.6)]):
            a.text(offset+3.2,6.05,label,fontsize=6.5,weight="bold",ha="center")
            for k,axis in enumerate("XYZ"):
                y = 4.15-1.65*k
                a.text(offset,y+.35,axis,va="center",ha="center",fontsize=6.3)
                a.plot([offset+.5,offset+6.5],[y,y],lw=.5,color=G)
                # Two clusters in a nominal turn in both illustrations.
                pos = np.array([[.73,1.06,1.32,2.56,3.85,4.12,4.5,5.35],
                                [.42,.93,1.41,1.85,3.25,3.96,4.23,4.67],
                                [.65,1.23,1.65,2.25,3.59,3.81,4.43,5.18]])[0 if j else k]
                a.vlines(offset+.5+pos, y, y+np.array([.6,1.12,.75,.39,.7,1.15,.87,.4]),
                         color=[B, S["pink"], G][k], lw=.85)
            a.text(offset+3.5,-.15,"One turn",ha="center",fontsize=6)
        a = self.ax(105,11,55,23)
        self.head(a,82,39,"f","Simulated and measured XY coherence")
        for i,(v1,v2) in enumerate(d["xy"]):
            a.plot([v1,v2],[3.15-i,2.85-i],color=L,lw=.8)
        for j,(label,mark,colr) in enumerate([("5–7.5 kHz","o","blue"),("7.5–10 kHz","s","gold")]):
            a.plot(d["xy"][:,j],3.15-.3*j-np.arange(4),ls="none",marker=mark,
                   mfc=P[colr],mec=G,ms=4,mew=.6,label=label)
        a.set(yticks=[3,2,1,0],yticklabels=["Separate","Half shared","Shared","Run 3"],
              ylim=(-.55,3.55), xlim=(-.05,1.05), xticks=[0,.5,1])
        a.legend(loc="upper center",bbox_to_anchor=(.48,-.27),frameon=False,ncol=2,
                 columnspacing=1,handletextpad=.25,borderaxespad=0)

    def coupling(self, d):
        a = self.ax(1,3,45,40)
        self.head(a,.4,48,"e","Equal area (schematic)")
        a.set_axis_off()
        a.set(xlim=(0,10),ylim=(-1,9))
        for j in range(2):
            y=7-5*j
            for z in ([5] if j==0 else [2.5,7.5]):
                # Two half-width cuts keep the same total area and depth.
                s=np.linspace(-1,1,101)
                x=z+s*3.6/(j+1)
                v=y-1.45*(1-s*s)
                a.fill_between(x,v,y,color=P["blue"])
                a.plot(x,v,color=B,lw=.7)
                a.text(z,y+.7,"A" if not j else "A/2",ha="center",fontsize=6.5)
            a.plot([0,10],[y,y],lw=.6,color=G)
            a.text(5,y-2.4,["Squared area   A²","Sum of squares   A²/2"][j],
                   fontsize=6.3,ha="center")
        a=self.ax(59,11,38,28)
        self.head(a,48,48,"f","Impulse areas in run 3")
        for j,(label,ink,marker) in enumerate([("Cut",B,"o"),("Cut + recovery",A,"s")]):
            a.plot([4,2,1],d["moment"][:,j]*1e12,color=ink,marker=marker,ms=3.4,
                   label=label,ls="--" if j else "-")
        a.set(xlim=(4.25,.75),xticks=[4,2,1],xlabel="Spacing (µm)",ylabel="Area moment J")
        a.legend(loc="lower center",bbox_to_anchor=(.48,1),ncol=2,frameon=False,
                 columnspacing=.6,handlelength=1.2,handletextpad=.4,borderaxespad=0)
        self.head(a,102,48,"g","Zero vibration slope in three runs")
        self.text(120,41,"MAE","center",size=6.5,weight="bold")
        self.text(149,41,"Centred MSE","center",size=6.5,weight="bold")
        self.rule(111,134,38)
        self.rule(136,164,38)
        cols=[106,121,133,149,163.7]
        for x,s in zip(cols,("Run","Base","Joint","Base","Joint")):
            self.text(x,35,s,"right",size=6.2,weight="bold")
        self.rule(102,164,32)
        for i,run in enumerate((10,12,15)):
            for x,s in zip(cols,[str(run),*[format(v,".3f" if j<2 else ".4f")
                                           for j,v in enumerate(d["result"][i])]]):
                self.text(x,28-7*i,s,"right",size=6.3)
        self.rule(102,164,10)
        self.text(102,5,"Base uses settings and progression",size=6)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    for stem in sys.argv[2:] or CASES:
        height, number, _ = CASES[stem]
        receipt = Cases(FigureSpec(stem, W, height), Archive(stem)).render(out)
        receipt["outputs"]["pdf"]["path"] = stem+".pdf"
        (out/(stem+".json")).write_text(json.dumps(receipt, indent=2, ensure_ascii=False)+"\n",
                                        encoding="utf8", newline="\n")
        print("Figure", number, stem, receipt["validation"]["compliant"], flush=True)
