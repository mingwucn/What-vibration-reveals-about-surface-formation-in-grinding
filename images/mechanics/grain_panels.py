"""H3 illustrations and retained grain-model outputs for Figures 40 and 41.

The bench is a single wheel in run 3. Its profiles are distinct from the
earlier grain pilot. Only changes.csv supplies the 13-run median decreases.
"""
import numpy as np
from matplotlib.lines import Line2D

from draw import G, K, L, P, S, W


INPUTS = {"encounter": ["bench.csv"], "advance": ["bench.csv", "changes.csv"]}
STEPS = (4, 2, 1)
FRACTIONS = ("0.005", "0.01", "0.02", "0.04")


def load_grain(stem, rows):
    bench = rows("bench.csv", block="3", seed="42", density="2")

    def series(n, threshold, mode, key):
        selected = [r for r in bench if int(r["n"]) == n and float(r["h0"]) == threshold
                    and int(r["mode"]) == mode]
        selected.sort(key=lambda r: int(r["position"]))
        assert [int(r["position"]) for r in selected] == list(range(1, 21))
        return np.array([float(r[key]) for r in selected])

    if stem == "encounter":
        # Storage units are mm for h0 and µm for roughness.
        return {key: np.array([[series(4000 // step, h0, 0, key)
                                for h0 in (0, .0002)] for step in STEPS])
                for key in ("ra", "hits")}
    if stem != "advance":
        raise ValueError(stem)
    data = {"traces": np.array([series(4000, .0002, mode, "ra") for mode in (0, 2, 1)])}
    data["full"] = series(4000, .0002, 3, "ra")[-1]
    for outcome, factor in (("Ra", -1000.), ("V", -1.)):
        # Like panels a–c, show early minus late. The archive has late minus early.
        records = rows("changes.csv", scope="core", outcome=outcome)
        lookup = {(r["first"], r["advance"]): r for r in records}
        assert len(lookup) == len(records) == 8
        values = factor * np.array([[[float(lookup[first, f][key]) for f in FRACTIONS]
                                     for key in ("observed", "predicted")] for first in ("1", "2")])
        assert np.all(values[:, 0] == values[:, 0, :1])
        data[outcome] = values
    return data


class GrainPanels:
    def encounter(self, d):
        a = self.ax(.5, 1, 47, 36)
        self.head(a, .4, 41, "f", "Schematic profile sampling")
        a.set(xlim=(0, 47), ylim=(0, 36))
        a.set_axis_off()
        # Illustrative linework only. Vertical marks locate sample centres.
        a.plot([10, 46], [31, 31], lw=.6, color=G, ls="--")
        a.text(28, 32.2, "Indentation cap above stock", ha="center", fontsize=6)
        for i, step in enumerate(STEPS):
            y = 27 - 10*i
            a.text(.2, y-2.7, f"{step} µm", fontsize=6.5, va="center")
            x = np.linspace(0, 24, 151)
            z = y - np.maximum(0, 4.8 - .084*(x-12)**2)
            a.fill_between(10+1.5*x, y-7, z, color=P["blue_light"], lw=0)
            a.plot(10+1.5*x, z, color=S["blue"], lw=.7)
            centres = np.arange(step/2, 24, step)
            samples = np.interp(centres, x, z)
            a.vlines(10+1.5*centres, y-7, samples, color=S["blue"], lw=.4)
            a.plot(10+1.5*centres, samples, ls="none", marker="o", ms=1.9,
                   mew=.4, mec=G, mfc=P["gold"])

        a = self.ax(61, 10, 40, 22)
        self.head(a, 49.5, 41, "g", "Active encounters in run 3")
        for values, label, colour, mark in zip(d["hits"][-1], ("Full", "Partial"),
                                                ("blue", "gold"), ("o", "s")):
            a.plot(range(1, 21), values, lw=.7, marker=mark, ms=2.6, mew=.45,
                   mfc=P[colour], mec=G, color=S[colour], label=label)
        a.set(xlabel="Pass", ylabel="Count", xlim=(0, 21), xticks=[1, 5, 10, 15, 20],
              ylim=(0, 3000), yticks=[0, 1000, 2000, 3000])
        a.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), frameon=False,
                 ncol=2, borderaxespad=0, columnspacing=1, handlelength=1.3, handletextpad=.5)

        self.head(a, 106, 41, "h", "Pass 20 at three spacings")
        for y in (36.5, 26, 8):
            self.f.add_artist(Line2D([106/W, 164/W], [y/self.h]*2, color=G if y != 26 else L,
                                     lw=.5, transform=self.f.transFigure))
        self.text(128, 34, "Roughness (µm)", "center", size=6, weight="bold")
        self.text(153, 34, "Count", "center", size=6, weight="bold")
        columns = [111.5, 122, 134, 147, 158]
        for x, title in zip(columns, ("Step (µm)", "Full", "Partial", "Full", "Partial")):
            self.text(x, 29, title, "center", size=6)
        for i, step in enumerate(STEPS):
            data = [str(step), *(f"{v:.4f}" for v in d["ra"][i, :, -1]),
                    *(f"{v:.0f}" for v in d["hits"][i, :, -1])]
            for x, label in zip(columns, data):
                self.text(x, 23-6*i, label, "center", size=6.3)
        self.text(106, 4, "Retained profile, no advance", size=6)

    def advance(self, d):
        a = self.ax(.6, 50.5, 74, 27)
        self.head(a, .4, 82, "d", "Surface entering the next pass (schematic)")
        a.set(xlim=(0, 74), ylim=(0, 30))
        a.set_axis_off()
        # This incoming-profile sketch represents the stock rules, never sample values.
        x = np.array([0, 3, 5, 8, 11, 13, 16, 19, 22])
        prev = np.array([13, 11, 12, 7, 10, 9, 12, 7, 10])
        for i, (label, z, hue) in enumerate(zip(("Retain", "2% advance", "Reset"),
                                                (prev, prev+5, np.full_like(prev, 20)),
                                                ("blue", "gold", "mint"))):
            xx = x+1+25*i
            a.fill_between(xx, 4, z, color=P[hue+"_light"], lw=0)
            a.plot(xx, z, color=S[hue], lw=1)
            if i:
                a.plot(xx, prev, color=G, lw=.65, ls="--")
            a.plot([xx[0], xx[-1]], [4, 4], lw=.55, color=G)
            a.text(12+25*i, 24, label, weight="bold", fontsize=6.5, ha="center")
        a.annotate("", (34, 12), (34, 7), arrowprops=dict(arrowstyle="<->", color=K,
                   lw=.55, mutation_scale=6, shrinkA=0, shrinkB=0))
        a.plot([10, 16], [1.4, 1.4], color=G, lw=.65, ls="--")
        a.text(18, 1.4, "Previous surface before advance or reset", fontsize=6, va="center")
        self.text(37, 47, f"Full advance in run 3 gave {d['full']:.2f} µm at pass 20.",
                  "center", size=6)

        a = self.ax(92, 53, 70, 21)
        self.head(a, 82, 82, "e", "One simulated wheel in run 3")
        for y, label, colour, marker in zip(d["traces"], ("Retain", "2% advance", "Reset"),
                                             ("blue", "gold", "mint"), ("o", "s", "^")):
            a.plot(range(1, 21), y, lw=.7, marker=marker, ms=2.9, mew=.45,
                   mfc=P[colour], mec=G, color=S[colour], label=label)
        a.set(xlim=(0, 21), xticks=[1, 5, 10, 15, 20], xlabel="Pass",
              ylabel="Roughness (µm)", ylim=(.18, .65), yticks=[.2, .4, .6])
        a.legend(loc="lower center", bbox_to_anchor=(.5, 1.02), frameon=False,
                 ncol=3, borderaxespad=0, columnspacing=1, handlelength=1.3, handletextpad=.5)

        for j, (key, title, ylabel, limits, ticks) in enumerate((
                ("Ra", "Median roughness decrease", "Decrease (nm)", (-6, 80), [0, 20, 40, 60, 80]),
                ("V", "Median log RMS decrease", "Decrease in log RMS", (-.04, .56), [0, .2, .4]))):
            a = self.ax(13+81*j, 10, 68, 22)
            self.head(a, .4+82*j, 40, "fg"[j], title)
            for i, (hue, shape, style) in enumerate((("blue", "o", "-"), ("gold", "s", "--"))):
                obs, sim = d[key][i]
                x = np.arange(4) + (i-.5)*.33
                # Separate the early windows horizontally. The measured
                # decreases of 14.08 and 13.61 nm otherwise overlap in print.
                for k, centre in enumerate(x):
                    a.plot([centre-.14, centre+.14], [obs[k], obs[k]], lw=.85, color=G,
                           ls=style, label=f"Observed {i+1}–5" if k == 0 else None)
                a.plot(x, sim, color=S[hue], marker=shape, mfc=P[hue],
                       mec=K, mew=.5, ms=4, ls="none", label=f"Model {i+1}–5")
            a.set(xlim=(-.38, 3.38), xticks=range(4), xticklabels=["0.5", "1", "2", "4"],
                  xlabel="Advance (% of programmed depth)", ylabel=ylabel, ylim=limits, yticks=ticks)
            a.legend(loc="lower center", bbox_to_anchor=(.49, 1.035), ncol=4, frameon=False,
                     fontsize=5.5, handlelength=1.15, handletextpad=.25, borderaxespad=0, columnspacing=.6)
