"""1–3 kHz spectral shapes and prediction errors on the 13 primary runs.

MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880, 164.6 × 150 mm.
Usage: python -B images/scripts/low_response.py FRESH_EXTERNAL_DIRECTORY
Pure display of the server return. No transfer calculation, smoothing or fitting.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from prediction_plates import Sheet
from render import (VENDOR, REV, ROOT, RUNS, WIDTH, BLUE, WHITE, GOLD,
                    GREY, INK, STROKE, LINE, RECIPE, FigureRenderer, FigureSpec,
                    IFigureEvidence, check, digest, dot, write)

SOURCE = "a519604549a4cb48f5b7c866c68631d51a8847f9"
RUN = RUNS / "P2_lowfrf_20261213T081839Z"
MANIFEST = "008ab2848f12c6ff399955fb16d2e0f31ac168dbf54a4067902106a5f86a8b93"
BLOB = "55a0daf339c2864382409a01c18058565f787819"
KEY = "p2_low_response"
PRIMARY = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16)
CASES = [
    ("reference", "Reference structure"),
    ("loss01", "Loss factor 0.01"),
    ("loss04", "Loss factor 0.04"),
    ("soft", "Support stiffness 1 kN/mm"),
    ("stiff", "Support stiffness 100 kN/mm"),
    ("mesh3", "Mesh size 3 mm"),
    ("step25", "Frequency step 25 Hz"),
]
SYMBOLS = [("empirical", "Training mean", "o", BLUE),
           ("flat", "Flat", "s", WHITE),
           ("structural", "Structure", "^", GOLD)]


def rows(name, **criteria):
    with (RUN / name).open(encoding="utf8", newline="") as f:
        return [r for r in csv.DictReader(f)
                if all(r[k] == str(v) for k, v in criteria.items())]


class Spectra(IFigureEvidence):
    def __init__(self):
        p = RUN / "manifest.json"
        check(p, MANIFEST)
        raw = p.read_bytes()
        assert hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == BLOB
        entries = json.loads(raw)["files"]
        self.pins = {name: entries[name]["sha256"] for name in (
            "spectra.csv", "empirical_db.npz", "per_block.csv",
            "summary.csv", "diagnostics.csv")}

    def verify(self):
        check(RUN / "manifest.json", MANIFEST)
        for name, sha in self.pins.items():
            check(RUN / name, sha)

    def load(self):
        curves = rows("spectra.csv", scenario="reference", block=3)
        hz = np.array([int(r["hz"]) for r in curves])
        assert np.array_equal(hz, np.arange(1000, 3001))
        data = {key: np.array([float(r[key + "_db"]) for r in curves])
                for key in ("measured", "structural", "flat")}
        with np.load(RUN / "empirical_db.npz", allow_pickle=False) as means:
            assert np.array_equal(hz, means["hz"])
            data["empirical"] = means["core_block_3"]
        by_run = rows("per_block.csv", cohort="core", split="block", scenario="reference")
        assert tuple(int(r["block"]) for r in by_run) == PRIMARY
        for key, *_ in SYMBOLS:
            # Check the plotted example against the three published errors.
            error = np.abs(data["measured"] - data[key]).mean()
            assert np.isclose(error, float(by_run[2][key]), atol=1e-10, rtol=0)
        summary = rows("summary.csv", cohort="core", n=13)
        values = {}
        for split in ["block", "rpm"]:
            tab = {r["scenario"]: r for r in summary if r["split"] == split
                   and r["control"] == "flat"}
            for key, _ in CASES:
                assert tab[key]["wins"] == "0"
                values[key + split] = float(tab[key]["structural_db"])
            for control in ("flat", "empirical"):
                item, = [r for r in summary if r["split"] == split and
                         r["scenario"] == "reference" and r["control"] == control]
                values[control + split] = float(item["control_db"])
        parameters = {r["scenario"]: tuple(map(float, (r["mesh_mm"], r["loss"],
                      r["stiffness_N_mm"], r["spacing_hz"])))
                      for r in rows("diagnostics.csv", depth_um=40)}
        assert parameters == {
            "reference": (2, .02, 10000, 12.5), "loss01": (2, .01, 10000, 12.5),
            "loss04": (2, .04, 10000, 12.5), "soft": (2, .02, 1000, 12.5),
            "stiff": (2, .02, 100000, 12.5), "mesh3": (3, .02, 10000, 12.5),
            "step25": (2, .02, 10000, 25)}
        return hz / 1000, data, by_run, values

    def provenance(self):
        return dict(source_revision=SOURCE, source_run=RUN.name, source_manifest=MANIFEST,
                    manifest_blob=BLOB, sources=self.pins, myvis_revision=REV,
                    claim="The prescribed support transmission increased the spectral shape error in every primary run.",
                    population=PRIMARY, sample="Run 3, first five passes. Sum of mean XYZ powers.",
                    aggregation="Mean absolute error over 2,001 frequency bins, then equal runs. Lower is better.",
                    reference="The empirical curve averages the other training runs in dB.",
                    units="dB relative to arithmetic band-mean power, kHz")


def legend_line(s, x, y, label, col, style, width):
    s.line([(x, y), (x+7, y)], color=col, lw=width, ls=style)
    s.note(x+8.3, y, label, 6.3)


class Response(FigureRenderer):
    def draw(self, fig, retained):
        hz, d, by_run, values = retained
        s = Sheet(fig, self.spec.height_mm)
        s.head(1, "a", "Run 3   ·   Predicted transmission and measured vibration", 146.5)
        s.head(1, "b", "Run 3   ·   Comparison with the other runs", 100)
        for y in (146.5, 100):
            legend_line(s, 78, y, "Measured", STROKE["blue"], "-", 1.2)
        legend_line(s, 103, 146.5, "FE supports", STROKE["gold"], "-", 1.1)
        legend_line(s, 129, 146.5, "Flat transmission", INK, "--", .8)
        legend_line(s, 103, 100, "Mean of 12 training runs", INK, "-", .8)
        for i, bottom in enumerate([110, 70]):
            a = s.axis(15, bottom, 147, 31.5 if i == 0 else 24)
            a.plot(hz, d["measured"], color=STROKE["blue"], lw=.6, zorder=1)
            if i == 0:
                a.plot(hz, d["structural"], color=STROKE["gold"], lw=1.1, zorder=2)
                a.plot(hz, d["flat"], color=INK, lw=.8, ls="--", zorder=3)
                lim, yticks = (-38, 18), [-30, -20, -10, 0, 10]
            else:
                a.plot(hz, d["empirical"], color=INK, lw=.65, zorder=2)
                lim, yticks = (-10, 11), [-10, -5, 0, 5, 10]
                a.set_xlabel("Frequency (kHz)")
            a.set(xlim=(1, 3), ylim=lim, ylabel="Relative power (dB)",
                  xticks=np.arange(1, 3.01, .25), yticks=yticks)
        s.head(1, "c", "Error in each primary run", 55)
        s.head(85, "d", "Mean error across the 13 runs", 55)
        for x, (_, label, mark, fill) in zip([5, 35, 55], SYMBOLS):
            s.key(x, 49.5, label, mark, fill)
        a = s.axis(12, 11.5, 66, 33.7)
        for i, r in enumerate(by_run):
            xx = [float(r[k]) for k, *_ in SYMBOLS]
            a.plot([min(xx), max(xx)], [i, i], color=LINE, lw=.5)
            for x, (_, _, mark, fill) in zip(xx, SYMBOLS):
                dot(a, x, i, mark, fill, 3.8)
        a.set(xlim=(0, 10.6), ylim=(12.6, -.6), yticks=range(13), yticklabels=PRIMARY,
              xticks=range(0, 11, 2), xlabel="Mean absolute error (dB)", ylabel="Held-out run")
        a.tick_params(axis="y", length=0)
        s.note(85, 49.4, "Prediction", 6.7, bold=True)
        for x, title in [(140, "Run (dB)"), (163, "Speed (dB)")]:
            s.note(x, 49.4, title, 6.6, "right", True)
        s.line([(85, 47), (163, 47)], GREY, .6)
        for j, (key, label) in enumerate([("empirical", "Training mean"),
                                         ("flat", "Flat transmission"), *CASES]):
            y = 44.2 - 4.65*j - (j >= 2)*1.5
            s.note(85, y, label, 6.4, bold=(key == "reference"))
            for x, split in [(140, "block"), (163, "rpm")]:
                s.note(x, y, f"{values[key + split]:.2f}", 6.5, "right", key == "reference")
        s.line([(85, 36.5), (163, 36.5)], LINE, .5)
        s.line([(85, 2.4), (163, 2.4)], GREY, .6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    out = parser.parse_args().directory.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        raise ValueError("Supply a fresh external directory for the proof")
    if subprocess.check_output(["git", "-C", VENDOR, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("Unexpected MyVis revision")
    if subprocess.check_output(["git", "-C", VENDOR, "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("Changed MyVis inputs")
    job = Response(FigureSpec(KEY, WIDTH, 150), Spectra())
    receipt = job.render(out / "images")
    receipt["outputs"]["pdf"]["path"] = "images/" + KEY + ".pdf"
    (out / "receipts").mkdir()
    write(out / "receipts" / (KEY + ".json"), receipt)
    recipe = [Path(__file__).with_name(k) for k in
              ("low_response.py", "prediction_plates.py", "render.py")] + [RECIPE]
    write(out / "manifest.json", {
        "schema": "autocam-sealed-publication-v1", "source_revision": SOURCE,
        "purpose": "Measured acceleration spectra and predicted support responses at 1–3 kHz.",
        "myvis_revision": REV, "sources": job.evidence.provenance(),
        "recipe_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in recipe},
        "files": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    main()
