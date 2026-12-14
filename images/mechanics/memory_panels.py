"""H1 exposure and thermal history. Only recorded predictions and checks are read."""
import numpy as np
from matplotlib.patches import Arc, Circle, Wedge

from draw import G, K, L, P, S


INPUTS = {"memory": ["heat_checks.csv", "state_oof.csv", "state_summary.csv", "h1_scores.csv"]}


def load_memory(stem, rows):
    assert stem == "memory"
    checks = sorted(rows("heat_checks.csv", tau="60", duration="200"),
                    key=lambda r: -int(r["step"]))
    assert [r["step"] for r in checks] == ["4", "2", "1"]
    case = rows("state_oof.csv", scope="core", test="block", block="3", duration="10")
    data = {"errors": np.array([float(r["error"]) for r in checks])}
    for name, parameter in (("ring", "500"), ("heat_load", "5400")):
        records = sorted((r for r in case if r["model"] == name), key=lambda r: r["key"])
        assert [r["key"] for r in records] == [f"3-{i:02d}" for i in range(6, 21)]
        assert all(r["parameter"] == parameter and float(r["held"]) == 3 for r in records)
        actual = 1000 * np.array([float(r["actual"]) for r in records])
        np.testing.assert_array_equal(data.setdefault("actual", actual), actual)
        data[name] = 1000 * np.array([float(r["predicted"]) for r in records])

    summary, = rows("state_summary.csv", scope="core", test="block", duration="10")
    scores = rows("h1_scores.csv", scope="core", metric="centred_mse_nm2", reference="zero")
    values = []
    for model in ("turns", "ring", "heat_load"):
        entry = [1000 * float(summary[model])]
        for split in ("block", "rpm"):
            row, = [r for r in scores if r["method"] == model and r["split"] == split]
            assert row["timing"] == ("later_timestamps" if model == "heat_load" else "nominal_10s")
            assert (row["blocks"], row["passes"]) == ("13", "195")
            entry.append(float(row["value"]))
        values.append(entry)
    data["scores"] = np.array(values)
    return data


class MemoryPanels:
    def memory(self, d):
        # This replacement is a thought experiment, not an observed changeover.
        a = self.ax(0, 44, 80, 33)
        a.set(xlim=(0, 80), ylim=(0, 33), aspect="equal")
        a.set_axis_off()
        self.head(a, .4, 81, "c", "Where could memory persist? (schematic)")
        for dx, ring, tint in ((0, "A", "blue"), (47, "B", "mint")):
            centre = (10 + dx, 16)
            a.add_patch(Circle(centre, 8.8, fc=P["gold_light"], ec=S["gold"], lw=.7))
            a.add_patch(Wedge(centre, 8.8, 0, 360, width=1.7,
                              fc=P["gold"], ec=S["gold"], lw=.55))
            a.add_patch(Circle(centre, 1.8, fc="white", ec=G, lw=.55))
            a.add_patch(Arc(centre, 10, 10, theta1=65, theta2=305, color=G, lw=.65))
            a.annotate("", (centre[0]+3.65, 12.55), (centre[0]+2.55, 11.65),
                       arrowprops=dict(arrowstyle="-|>", mutation_scale=6, lw=.65, color=G,
                                       shrinkA=0, shrinkB=0))
            a.add_patch(Wedge((24.2+dx, 16), 5.4, 0, 360, width=1.25,
                              fc=P[tint], ec=S[tint], lw=.65))
            a.text(24.2+dx, 16, ring, ha="center", va="center", fontsize=6.5, weight="bold")
            a.text(10+dx, 28, "Wheel" if dx == 0 else "Same wheel", ha="center", fontsize=6.5)
            a.text(24.2+dx, 6.2, "Ring A" if dx == 0 else "New ring B", ha="center", fontsize=6.5)
        a.annotate("", (46, 16), (31.5, 16), arrowprops=dict(arrowstyle="->", color=G, lw=.8))
        a.text(38.75, 19, "Replace ring", ha="center", fontsize=6)
        a.text(40, .7, "Ring history restarts. Wheel travel continues.", fontsize=6,
               ha="center", va="bottom")

        # Draw a short interval of the step grid. Errors refer to the full decay check.
        b = self.ax(84, 44, 80, 33)
        b.set(xlim=(0, 80), ylim=(0, 33))
        b.set_axis_off()
        self.head(b, 84, 81, "d", "Thermal decay over 200 s")
        for x, label, align in ((1, "Step", "left"), (29, "First 8 s", "center"),
                                (79, "Absolute error", "right")):
            b.text(x, 30, label, fontsize=6.5, weight="bold", ha=align)
        for j, step in enumerate((4, 2, 1)):
            y = 24 - j*7.5
            b.text(1, y, f"{step} s", fontsize=6.5, va="center")
            ticks = np.arange(0, 9, step)*4.25 + 12
            b.plot(ticks, np.full_like(ticks, y), lw=.65, color=G)
            b.vlines(ticks, y-1.65, y+1.65, colors=G, lw=.65)
            b.plot(ticks, np.full_like(ticks, y), ls="none", marker="o", mec=G,
                   mfc=P["gold"], ms=3.3, mew=.5)
            mantissa, exponent = format(d["errors"][j], ".2e").split("e")
            b.text(74.8, y, f"{mantissa} × 10", ha="right", va="center", fontsize=6.5)
            b.text(74.95, y+.95, str(int(exponent)).replace("-", "−"), va="center", fontsize=5.25)
        b.text(1, .7, "Unit initial state, 60 s time constant", fontsize=6, va="bottom")

        c = self.ax(13, 10.5, 64, 21.8)
        self.head(c, .4, 40.5, "e", "Roughness change in held-out run 3")
        for name, label, colour, style in (("actual", "Measured", K, "-"),
                                           ("ring", "Relaxation", S["blue"], "-"),
                                           ("heat_load", "Thermal", S["gold"], "--")):
            observed = name == "actual"
            c.plot(np.arange(6, 21), d[name], color=colour, ls=style, label=label,
                   marker="o" if observed else None, ms=2.6, mfc="white", mew=.55,
                   lw=.55 if observed else 1.05)
        c.set(xlim=(5.75, 20.25), ylim=(-30, 0), yticks=[-30, -20, -10, 0],
              xticks=[6, 8, 10, 12, 14, 16, 18, 20], xlabel="Pass", ylabel="Change (nm)")
        c.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=3, frameon=False,
                 borderaxespad=0, handlelength=1.6, columnspacing=1, handletextpad=.4)

        t = self.ax(84, 0, 80, 37)
        t.set(xlim=(0, 80), ylim=(0, 37))
        t.set_axis_off()
        self.head(t, 84, 40.5, "f", "Prediction errors across 13 runs")
        t.hlines([36, 25, 6], .5, 79.5, lw=.55, color=[G, L, G])
        for x, label in ((32, "MAE (nm)"), (63, "Centred MSE (nm²)")):
            t.text(x, 32.2, label, ha="center", fontsize=6.25, weight="bold")
        t.text(1, 27.2, "Model", fontsize=6.25)
        positions = [39, 58, 79]
        for x, label in zip(positions, ["Run", "Run", "Speed"]):
            t.text(x, 27.2, label, ha="right", fontsize=6.25)
        for j, name in enumerate(["Turns", "Relaxation", "Thermal"]):
            y = 21.6 - j*6.1
            t.text(1, y, name, va="center", fontsize=6.5)
            for x, value in zip(positions, d["scores"][j]):
                t.text(x, y, f"{value:.3f}", ha="right", va="center", fontsize=6.5)
        t.text(1, 1.4, "Thermal predictions use later recording times.", fontsize=6)
