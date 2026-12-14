"""Compare completed-pass benchmarks, keeping the three fitting protocols separate.

MyVis Nature 17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880, 164.6 × 154 mm.
Run python -B images/scripts/benchmarks.py FRESH_EXTERNAL_DIRECTORY.
Uses retained group-balanced MAEs. No model fitting or signal processing.
"""
import argparse
import csv
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

from matplotlib.patches import FancyArrowPatch
from prediction_plates import Sheet
from render import (ROOT, VENDOR, RUNS, WIDTH, REV, BLUE, GOLD, STROKE,
                    WHITE, LINE, GREY, INK, RECIPE, FigureSpec, FigureRenderer,
                    IFigureEvidence, check, digest, dot, write)


PLATE = RUNS / "P2_benchmarks_v1"
P2 = "45e94c8e62abc003683e086fff203e3a63588d28"
LEAN = "889c084c3a60038d1f3fe9b21dd1ef0ea6f4f63d"
PREFIX = "evidence/runs/legacy-publication/"
SOURCES = {
    "seeds": (PLATE / "sources/matched_seed_table.tex",
              "50d03da8156a51d4d775a7970a258e9a07ded30b3bcad426bc05cbf364412273",
              "09c564185f0db96faf6e58e027e1911a22327ac6", LEAN,
              PREFIX + "main/matched_seed_table.tex"),
    "fixed": (PLATE / "sources/fixed_input_representation_comparison.csv",
              "46aa030f46f65aaaf4d35ade63ce0ddd84c345f630ef64fd0c6aea175a4959af",
              "ccb05471dc6f7a54c8043b1b7b56546375d90ac4", LEAN,
              PREFIX + "evidence/restored-context/source/fixed_input_representation_comparison.csv"),
    "refits": (RUNS / "P2_full_20261212T223803Z_r2/summary.csv",
               "560afe405025218527664b07c0efa7ff1d44ed35ff4883820756b97713e0640b",
               "58d8f94248d72129c02dd2e02469298c29657057", P2,
               "evidence/runs/P2_full_20261212T223803Z_r2/summary.csv"),
}
MODELS = ["RandomForest", "ResNetVibCNN", "ResNetAECNN", "ChannelAttentionCNN",
          "ResNetFusion", "BilinearFusion", "TrajectoryCNN"]
FEATURES = [("dB", "dB"), ("dB-z", "Standardised dB"), ("log-mel", "Log-mel"),
            ("WST", "Wavelet scattering"), ("time-domain", "Scalar features"),
            ("process parameters", "Settings only")]
LEARNERS = ["RandomForestModel", "RidgeRegressionModel", "LightGBMModel"]
# Columns indicate programmed settings, AE summaries, vibration bands and kinematics.
REFITS = [("B0", "Training median", "0000"), ("B1", "Settings forest", "1000"),
          ("noV", "Without vibration", "1100"), ("noAE", "Without AE", "1010"),
          ("D", "Empirical forest", "1110"), ("H", "Hybrid forest", "1111")]


def read_csv(key):
    with SOURCES[key][0].open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class Benchmarks(IFigureEvidence):
    def verify(self):
        for path, sha, blob, _, _ in SOURCES.values():
            check(path, sha)
            raw = path.read_bytes()
            if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != blob:
                raise ValueError(f"Source differs from the recorded Git blob for {path}")

    def load(self):
        seeds = {}
        for line in SOURCES["seeds"][0].read_text(encoding="utf8").splitlines():
            fields = re.split(r"\s*&\s*", line.removesuffix(r"\\").strip())
            if fields[0] in MODELS:
                assert len(fields) == 7 and fields[0] not in seeds
                seeds[fields[0]] = [float(x) * 1000 for x in fields[2:]]
        assert set(seeds) == set(MODELS)
        fixed = read_csv("fixed")
        cells = {}
        for key, _ in FEATURES:
            cells[key] = []
            for learner in LEARNERS:
                row, = [r for r in fixed if r["family"] == key and r["learner"] == learner]
                cells[key].append(1000 * float(row["mean_mae"]))
        scores = read_csv("refits")
        values = {}
        for cohort in ("omit789", "full"):
            values[cohort] = {}
            for name, _, _ in REFITS:
                row, = [r for r in scores if r["scope"] == cohort and r["model"] == name
                        and r["seed"] == "42"]
                values[cohort][name] = 1000 * float(row["mean"])
        return {"seeds": seeds, "fixed": cells, "refits": values}

    def provenance(self):
        return {
            "claim": "The comparison between forests changes when the three disputed runs enter the fits.",
            "metric": "Mean of held-run mean absolute errors, from micrometres to nanometres, lower is better.",
            "protocols": {
                "a": "Illustrative timing for completed-pass estimation and pass-5 forecasting.",
                "b": "14 training runs, one validation run and one test run. Individual seeds 42 to 46.",
                "c": "Archived fixed inputs. Excludes numerically unstable raw-target MLP fits.",
                "d": "Refit with each run held out in each cohort. Seed 42. Scales differ between cohorts."
            },
            "sources": {
                key: {"repository": "Paper_Grinding_Fusion_Lean" if rev == LEAN else "Paper_Grinding_XAI",
                      "commit": rev, "source": src, "blob": blob, "sha256": sha,
                      "local": path.relative_to(ROOT).as_posix()}
                for key, (path, sha, blob, rev, src) in SOURCES.items()
            }
        }


def timing(s):
    s.head(1, "a", "When do the measurements enter the estimate?")
    # These cells show the information boundary, not a sample signal.
    x0, pitch = 36.0, 4.35
    centre = lambda j: x0 + (j - 0.5) * pitch
    s.note(1, 144, "Pass in a run", 6.4, color=GREY)
    for j in range(1, 21):
        s.note(centre(j), 144, str(j), 6, "center", color=GREY)
    for y, text, active in [(137, "Completed pass", [12]), (128, "Forecast at pass 5", range(1, 6))]:
        s.note(1, y, text, 7, bold=True)
        for j in range(1, 21):
            selected = j in active
            s.box(centre(j) - 1.88, y - 2.0, 3.76, 4, BLUE if selected else WHITE,
                  STROKE["blue"] if selected else LINE, .5)
        if y == 128:
            s.base.add_patch(FancyArrowPatch((centre(6) - 1.6, y), (centre(20) + 1.6, y),
                                              arrowstyle="-|>", mutation_scale=8, linewidth=1.2,
                                              color=GREY, shrinkA=0, shrinkB=0))
        else:
            dot(s.base, centre(12), y, "o", WHITE, 5.5)
    s.note(128, 144, "Roughness target", 6.4, color=GREY)
    s.note(128, 137, "Pass 12 (example)", 7)
    s.note(128, 128, "Passes 6–20", 7)
    s.box(108, 149.4, 3.4, 3.1, BLUE, STROKE["blue"])
    s.note(113, 151, "Vibration supplied to the model", 6.4)


def matched(s, rows):
    s.head(1, "b", "Same-pass prediction across five seeds", 117)
    s.note(1, 111, "14 runs for training, one for validation and one for testing", 6.4)
    # Give close results separate heights. Vertical displacement has no numerical meaning.
    x = lambda v: 31 + (v - 17) * 1.38
    for i, key in enumerate(MODELS):
        y = 104 - i * 5.55
        values = rows[key]
        s.note(1, y, "Random forest" if i == 0 else key, 6.35, bold=i == 0)
        s.line([(x(min(values)), y), (x(max(values)), y)], color=STROKE["blue"], lw=.75)
        # Deterministic collision-free stacking in millimetres along the category axis.
        offsets = []
        for v in sorted(values):
            level = next(dy for dy in (0, 1.19, -1.19, 2.38, -2.38)
                         if all((x(v)-px)**2 + (dy-py)**2 > 1.15**2 for px, py in offsets))
            offsets.append((x(v), level))
            dot(s.base, x(v), y + level, "o", BLUE if i == 0 else WHITE, 2.75)
    s.line([(x(17), 66.8), (x(53), 66.8)])
    for v in (20, 30, 40, 50):
        s.line([(x(v), 66.8), (x(v), 65.9)])
        s.note(x(v), 63.8, str(v), 6.3, "center")
    s.note(x(35), 59.5, "Mean absolute error (nm)", 6.5, "center")


def representations(s, rows):
    s.head(87, "c", "Learners given the same inputs", 117)
    s.note(87, 111, "Mean absolute error across 16 held-out runs (nm)", 6.4)
    cols = (128, 142.5, 163.2)
    for y, weight in [(107, .7), (101, .4), (64, .7)]:
        s.line([(87, y), (163.5, y)], color=INK, lw=weight)
    s.note(87, 104, "Inputs", 6.5, bold=True)
    for x, text in zip(cols, ("Forest", "Ridge", "LightGBM")):
        s.note(x, 104, text, 6.5, "right", True)
    for i, (key, label) in enumerate(FEATURES):
        y = 97.5 - i * 5.9
        s.note(87, y, label, 6.5)
        for x, val in zip(cols, rows[key]):
            s.note(x, y, f"{val:.2f}", 6.5, "right")
    s.note(87, 59.5, "The first five rows combine AE and vibration.", 6.25, color=GREY)


def refits(s, rows):
    s.head(1, "d", "Refitting the same-pass models with and without runs 7–9", 51.8)
    s.note(163, 51.8, "Mean absolute error (nm)", 6.5, "right")
    labels = [(36, "Settings"), (48, "AE"), (60, "Vibration"), (76, "Kinematics")]
    for x, text in labels:
        s.note(x, 45, text, 6.1, "center", True)
    s.note(1, 45, "Predictor", 6.4, bold=True)
    for i, (name, text, flags) in enumerate(REFITS):
        y = 38.8 - 5.8 * i
        s.note(1, y, text, 6.5, bold=name == "D")
        for (x, _), active in zip(labels, flags):
            if active == "1":
                dot(s.base, x, y, "s", BLUE, 4.5)
            else:
                s.line([(x - .85, y), (x + .85, y)], LINE, .6)
    for scope, start, lo, hi, ticks, title in [
            ("omit789", 88, 8, 10, (8, 9, 10), "13 runs · 259 passes"),
            ("full", 128, 20, 80, (20, 40, 60, 80), "16 runs · 319 passes")]:
        x = lambda v: start + 24 * (v - lo) / (hi - lo)
        s.note(start + 17, 45, title, 6.4, "center", True)
        base = rows[scope]["B0"]
        s.line([(x(base), 7), (x(base), 40)], GREY, .5, ls="--")
        for i, (key, _, _) in enumerate(REFITS):
            y = 38.8 - 5.8 * i
            value = rows[scope][key]
            s.line([(x(base), y), (x(value), y)], LINE, .8)
            dot(s.base, x(value), y, {"B0": "D", "D": "s", "H": "^"}.get(key, "o"),
                {"D": BLUE, "H": GOLD}.get(key, WHITE), 4.4)
            s.note(start + 35, y, f"{value:.2f}", 6.5, "right", key == "D")
        s.line([(x(lo), 6.4), (x(hi), 6.4)])
        for v in ticks:
            s.line([(x(v), 6.4), (x(v), 5.5)])
            s.note(x(v), 3.1, str(v), 6, "center")
    s.note(1, 3.1, "Dashed lines show the MAE of the training median.", 6.3, color=GREY)


class BenchmarkPlate(FigureRenderer):
    def draw(self, fig, data):
        s = Sheet(fig, self.spec.height_mm)
        timing(s)
        matched(s, data["seeds"])
        representations(s, data["fixed"])
        refits(s, data["refits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Fresh directory outside the paper")
    out = parser.parse_args().destination.resolve()
    if out.is_relative_to(ROOT) or out.exists():
        parser.error("Choose a fresh directory outside the project")
    if subprocess.check_output(["git", "-C", VENDOR, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError("Unexpected MyVis revision")
    if subprocess.check_output(["git", "-C", VENDOR, "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("Modified MyVis checkout")
    run = BenchmarkPlate(FigureSpec("p2_benchmarks", WIDTH, 154), Benchmarks())
    receipt = run.render(out / "images")
    receipt["outputs"]["pdf"]["path"] = "images/p2_benchmarks.pdf"
    (out / "receipts").mkdir()
    write(out / "receipts/p2_benchmarks.json", receipt)
    shutil.copytree(PLATE / "sources", out / "sources")
    recipe = [Path(__file__).with_name(name) for name in
              ("benchmarks.py", "prediction_plates.py", "render.py")] + [RECIPE]
    write(out / "manifest.json", {
        "schema": "autocam-sealed-publication-v1",
        "purpose": "Three distinct same-pass benchmarks, plotted from retained scores in nm",
        "source_revision": P2, "myvis_revision": REV,
        "sources": run.evidence.provenance()["sources"],
        "recipe_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in recipe},
        "files": {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    })


if __name__ == "__main__":
    main()
