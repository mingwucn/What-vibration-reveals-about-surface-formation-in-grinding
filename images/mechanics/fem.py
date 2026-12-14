"""Draw a schematic sector, then render EVD-007 field samples and reaction data.

Run python -B images/mechanics/fem.py FRESH_DIRECTORY. This reader imports
neither the finite-element solver nor the contact solver.
"""
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge

from draw import Evidence, FigureSpec, G, K, L, P, Plate, S, W, one, path


class StaticField(Evidence):
    def __init__(self):
        self.names = ["field.npz", "loads.npz", "forces.csv", "mesh_verified.csv",
                      "ports.py", "contact.py"]

    def provenance(self):
        return {**super().provenance(), "panels": {
            "c": "Schematic only. Equal-scale 8 degree sectors with illustrative linework.",
            "d,e": "Archived c84 displacement evaluations at fixed orientation, 30 µm approach.",
            "f": "Archived c7, c23 and c84 tool forces and displacement DOF."}}

    def load(self):
        with np.load(path("field.npz")) as saved:
            x, y, ux, uy, angles, loads = (saved[k] for k in ("x", "y", "ux", "uy", "angle", "load"))
        # This is the polar evaluation grid from ports.py, never element connectivity.
        radius = np.hypot(x, y)
        phi = np.linspace(0, 360, 721)
        np.testing.assert_allclose(radius[:, 0], np.linspace(101.02, 106.98, 13))
        np.testing.assert_allclose(radius, np.broadcast_to(radius[:, :1], (13, 721)))
        np.testing.assert_allclose(x + 1j*y, radius * np.exp(1j*np.deg2rad(phi)), atol=1e-10)
        np.testing.assert_allclose(np.rad2deg(angles), [0, 103, 118, 144, 160, -103, -118, -144, -160])
        assert ux.shape == uy.shape == x.shape and np.isfinite([ux, uy]).all()
        np.testing.assert_allclose([ux[:, 0], uy[:, 0]], [ux[:, -1], uy[:, -1]], atol=1e-10)
        comparison = []
        with np.load(path("loads.npz")) as forces:
            for h, key in zip((4, 2, 1), ("c7", "c23", "c84")):
                row = one("forces.csv", key=key, shape="mixed", n="64", preload="1.0",
                          depth="30", stiffness="10000", mesh=f"w6h{h}")
                mesh = one("mesh_verified.csv", h=str(h), wall="6")
                assert forces[key].shape == (64, 9)
                np.testing.assert_allclose(forces[key][:, 0].mean(), float(row["mean"]), atol=1e-11, rtol=0)
                comparison.append([h, int(mesh["dofs"]), forces[key][0, 0], float(row["mean"])])
            np.testing.assert_array_equal(loads, forces["c84"][0])
        return dict(x=x, y=y, ux=ux, uy=uy, angles=angles, loads=loads, phi=phi,
                    r=radius[:, 0], magnitude=1000*np.hypot(ux, uy),
                    radial=1000*(ux*x + uy*y)/radius, comparison=np.array(comparison))


class FieldPlate(Plate):
    def sketch(self, limits):
        """Illustrative linework only. No solution values or polar field samples enter these drawings."""
        ring = self.ax(1, 88, 27, 27)
        self.head(ring, .4, 118, "c", "Schematic refinement near the tool")
        ring.set(xlim=(-123, 123), ylim=(-123, 123), aspect="equal")
        ring.set_axis_off()
        ring.add_patch(Wedge((0, 0), 107, 0, 360, width=6, fc=P["blue"], ec=S["blue"], lw=.5))
        ring.add_patch(Wedge((0, 0), 113, -4, 4, width=18, fc=P["gold"], ec=K, lw=.55))
        ring.text(-4, 24, "Tool", fontsize=6, ha="center")
        ring.plot([0, 93], [0, 0], color=G, lw=.55)
        ring.text(0, -27, "8° sector", fontsize=6, ha="center")
        self.text(32.3, 101, "6 mm", "center", size=6, rotation=90)
        # Each enlarged view places the outer contact at the top. Staggered
        # strokes suggest progressively smaller cells without encoding node IDs.
        for i, limit in enumerate(limits):
            x = 38 + 43.8*i
            a = self.ax(x, 92.5, 38, 21)
            a.set(xlim=(-8.1, 8.1), ylim=(100, 108.95), aspect="equal")
            a.set_axis_off()
            a.add_patch(Wedge((0, 0), 107, 86, 94, width=6, fc=P["blue_light"],
                              ec=S["blue"], lw=.75, zorder=1))
            a.annotate("", (0, 107.05), (0, 108.9),
                       arrowprops=dict(arrowstyle="-|>", lw=.75, color=K, mutation_scale=7,
                                       shrinkA=0, shrinkB=0))
            rows, columns = 2 * 2**i, 5 * 2**i
            phi = np.deg2rad(np.linspace(-4, 4, 2*columns+1))
            radii = np.linspace(101, 107, rows+1)
            for row, (inner, outer) in enumerate(zip(radii, radii[1:])):
                if row:
                    a.plot(inner*np.sin(phi), inner*np.cos(phi), lw=.42, color=S["blue"])
                zig = np.where((np.arange(len(phi)) + row) % 2, outer, inner)
                a.plot(zig*np.sin(phi), zig*np.cos(phi), lw=.42, color=S["blue"])
            if i == 0:
                a.annotate("", (-8, 100.76), (-8, 106.74),
                           arrowprops=dict(arrowstyle="<->", lw=.55, mutation_scale=6, color=K,
                                           shrinkA=0, shrinkB=0))
            self.text(x+19, 90.7, f"{limit:g} mm limit", "center", size=6.5, weight="bold")
        self.f.add_artist(Line2D([.5/W, 164/W], [87/self.h]*2, lw=.45, color=L,
                                 transform=self.f.transFigure))

    def fem(self, d):
        self.sketch(d["comparison"][:, 0])
        # A single sequential scale and labelled contours also work in greyscale.
        scale = Normalize(4, 21)
        colour = LinearSegmentedColormap.from_list("ring", [
            P["gold_light"], P["gold"], P["mint"], P["blue"], S["blue"], K])
        a = self.ax(.2, 13.6, 76, 65.2)
        self.head(a, .4, 82, "d", "Finite-element displacement under local contact")
        a.set_aspect("equal")
        a.set_axis_off()
        a.set(xlim=(-145, 145), ylim=(-132, 132))
        x, y = d["x"] + 600*d["ux"], d["y"] + 600*d["uy"]
        a.pcolormesh(x, y, d["magnitude"], cmap=colour, norm=scale, shading="gouraud", rasterized=True)
        for j in (0, -1):
            a.plot(x[j], y[j], color=G, lw=.35)
        a.plot(d["x"][-1], d["y"][-1], color=G, lw=.55, dashes=(3, 2))
        for angle, load in zip(d["angles"], d["loads"]):
            i = round(np.rad2deg(angle)*2) % 720
            tip = np.array([x[-1, i], y[-1, i]])
            normal = np.array([np.cos(angle), np.sin(angle)])
            a.annotate("", tip + 2*normal, tip + (9 + .65*load)*normal,
                       arrowprops=dict(arrowstyle="-|>", lw=.75, mutation_scale=7, color=K,
                                       shrinkA=0, shrinkB=0))
        a.text(126, 7, "Tool", fontsize=6, ha="center")
        a.text(129, -14, f'{d["loads"][0]:.2f} N', fontsize=6, ha="center")
        a.text(0, 58, "90°", fontsize=6, ha="center")
        a.text(0, 43, f'{d["radial"][-1,180]:.2f} µm outward', fontsize=6.5, ha="center")
        a.annotate("", (0, y[-1,180]-8), (0, 70), arrowprops=dict(arrowstyle="->", lw=.65))
        a.text(12, 6, "0°", ha="center", fontsize=6)
        a.text(12, -10, f'{-d["radial"][-1,0]:.2f} µm inward', ha="center", fontsize=6.5)
        a.annotate("", (52, 0), (x[0, 0]-3, 0), arrowprops=dict(arrowstyle="->", lw=.65))
        a.plot([-42, -21], [-45, -45], lw=.6, color=G, dashes=(3, 2))
        a.text(-15, -45, "At rest", va="center", fontsize=6)
        a.text(0, -65, "Shape ×600", ha="center", fontsize=6)

        # Same colour scale throughout. Expand the wall in the second view.
        b = self.ax(88, 53, 74, 24)
        self.head(b, 77.7, 82, "e", "Displacement through the wall")
        j = slice(0, 181)
        values = d["magnitude"][:, j]
        b.pcolormesh(d["phi"][j], d["r"], values, shading="gouraud", cmap=colour,
                     norm=scale, rasterized=True)
        lines = b.contour(d["phi"][j], d["r"], values, levels=[10, 12, 14, 16, 18, 20],
                          colors=[G, G, K, K, "white", "white"], linewidths=.5)
        b.clabel(lines, fontsize=5.5, fmt="%d", inline_spacing=2,
                 manual=[(angle, 104) for angle in (6, 12, 16, 19, 23, 27, 46, 52, 60, 76, 84)])
        b.set(xlim=(0, 90), xticks=range(0, 91, 15), yticks=[102, 104, 106],
              xlabel="Angle from tool (°)", ylabel="Radius (mm)")
        c = self.ax(5.4, 5.6, 66, 2.8)
        c.imshow(np.linspace(4, 21, 256)[None, :], aspect="auto", extent=(4, 21, 0, 1),
                 norm=scale, cmap=colour, interpolation="bilinear")
        c.set(yticks=[], xticks=[4, 8, 12, 16, 21])
        c.spines["left"].set_visible(False)
        c.tick_params(axis="x", length=2, pad=1.8)
        self.text(38.4, 11.5, "Displacement magnitude (µm)", "center", size=6.5)

        self.head(b, 77.7, 38, "f", "Tool force at 30 µm approach")
        for y in (33, 25, 6):
            self.f.add_artist(Line2D([78/W, 164/W], [y/self.h]*2, lw=.55, color=G if y != 25 else L,
                                     transform=self.f.transFigure))
        cols = [94, 109, 135, 161]
        for xx, head in zip(cols, ["Limit (mm)", "DOF", "Force at 0° (N)", "Mean force (N)"]):
            self.text(xx, 29, head, "right", size=6.2, weight="bold")
        for i, (h, dofs, f, mean) in enumerate(d["comparison"]):
            for xx, value in zip(cols, [f"{h:.0f}", f"{dofs:,.0f}", f"{f:.6f}", f"{mean:.6f}"]):
                self.text(xx, 21.6 - 6*i, value, "right", size=6.5)
        self.text(78, 2.5, "Mean over 64 orientations", size=6)


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    receipt = FieldPlate(FigureSpec("fem", W, 121), StaticField()).render(out, formats=("pdf", "png"))
    for ext, record in receipt["outputs"].items():
        record["path"] = "fem." + ext
    (out / "fem.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf8", newline="\n")
