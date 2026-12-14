"""Format archived run 3 tables as TikZ coordinates. Does not run the solvers."""
import argparse
import csv
from hashlib import sha1, sha256
import io
import json
from math import log10
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "evidence/runs"
STATIC = RUNS / "P2_state_20261212T235052Z"
BAND = RUNS / "P2_lowfrf_20261213T081839Z"
PINS = {STATIC: "65d0d957223ae44272093a2cd00f45b6d4d77f8a",
        BAND: "55a0daf339c2864382409a01c18058565f787819"}
NAMES = ["contact", "grain", "transfer"]


def source(folder, name):
    b = (folder / "manifest.json").read_bytes()
    if sha1(b"blob %d\0" % len(b) + b).hexdigest() != PINS[folder]:
        raise ValueError(f"Unexpected equation source manifest in {folder}")
    item = json.loads(b)["files"][name]
    expected = item if isinstance(item, str) else item["sha256"]
    raw = (folder / name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Equation input changed: {folder / name}")
    return raw


def select(folder, name, **keys):
    reader = csv.DictReader(io.StringIO(source(folder, name).decode("utf-8-sig")))
    return [r for r in reader if all(r[k] == str(v) for k, v in keys.items())]


def coordinates():
    lines = []

    def label(name, text):
        lines.append(r"\def" + chr(92) + name + "{" + text + "}")

    def curve(name, y, low, high, width, height=24, marker_step=None):
        """All archived samples on the native uniform grid, in physical mm."""
        assert min(y) >= low and max(y) <= high
        coords = [f"({i*width/(len(y)-1):.5f},{(v-low)*height/(high-low):.5f})"
                  for i, v in enumerate(y)]
        if marker_step:
            label(name, "\n".join(r"\draw[edge,fill=white] " + xy + " circle(.45mm);"
                                  for xy in coords[::marker_step]))
            return
        # Keep individual drawing paths short without skipping any line segment.
        lines.append(r"\def" + chr(92) + name + "#1{%")
        for i in range(0, len(coords)-1, 120):
            lines.append(r"\draw[#1] " + "--".join(coords[i:i+121]) + ";%")
        lines.append("}")

    run, = select(STATIC, "inputs.csv", pass_key="3-01")
    assert (run["wheel"], run["rpm"], run["depth"]) == ("25.0", "60.0", "40.0")
    for case, mesh, word in zip(("c11", "c27", "c104"), (4, 2, 1), ("Four", "Two", "One")):
        r, = select(STATIC, "forces.csv", key=case, depth=40, shape="mixed", n=64,
                    mesh=f"w6h{mesh}", preload="1.0", stiffness=10000)
        d, = select(STATIC, "mesh_verified.csv", wall=6, h=mesh)
        label("force"+word, f"{float(r['mean']):.6f}")
        label("dofs"+word, f"{int(d['dofs']):,}")
    with np.load(io.BytesIO(source(STATIC, "loads.npz")), allow_pickle=False) as forces:
        for case, word in (("c104", "Mixed"), ("c89", "Round")):
            a = forces[case]
            assert a.shape == (64, 9)
            # The repeated point closes the turn. It is not an extra solve.
            curve("tool"+word, [*a[:, 0], a[0, 0]], 52, 54.2, 47)

    for n, word in ((1000, "Four"), (2000, "Two"), (4000, "One")):
        for state in ("retain", "reset"):
            rec = select(STATIC, "micro.csv", block=3, seed=42, n=n, seconds=10,
                         density=2, forcing="mixed", boundary=state)
            assert [int(r["position"]) for r in rec] == list(range(1, 21))
            values = [float(r["ra_um"]) for r in rec]
            label(state+word, f"{values[-1]:.4f}")
            if n == 2000:
                curve("pass"+state, values, .15, .60, 49)

    for scenario, mesh, word in (("mesh3", 3, "Coarse"), ("reference", 2, "Fine")):
        diag, = select(BAND, "diagnostics.csv", scenario=scenario, depth_um=40,
                       mesh_mm=mesh, load_key="c104", spacing_hz="12.5", loss="0.02")
        label("size"+word, f"{int(diag['dofs']):,}")
        rows = select(BAND, "transfer.csv", scenario=scenario, depth_um=40)
        assert [float(r["hz"]) for r in rows] == [1000+i*12.5 for i in range(161)]
        if mesh == 3:
            label("maxShift", f"{float(diag['matched_max_db']):.6f}")
            curve("coarseGain", [10*log10(float(r["gain"])) for r in rows],
                  -40, 20, 49, marker_step=10)
        else:
            curve("ringGain", [10*log10(float(r["gain"])) for r in rows], -40, 20, 49)
        row, = select(BAND, "per_block.csv", cohort="core", split="block", block=3,
                      scenario=scenario)
        label("err"+word, f"{float(row['structural']):.5f}")
        if mesh == 2:
            label("errFlat", f"{float(row['flat']):.3f}")
    shape = select(BAND, "spectra.csv", scenario="reference", block=3)
    assert [int(r["hz"]) for r in shape] == list(range(1000, 3001))
    for var in ("measured", "structural", "flat"):
        curve("shape"+var, [float(r[var+"_db"]) for r in shape], -40, 20, 51)
    return "\n".join(lines) + "\n"


def build(pdf_only: Path | None = None):
    scratch = Path(tempfile.gettempdir()).resolve()
    if scratch.is_relative_to(ROOT):
        raise RuntimeError("Select a temporary directory outside the project.")
    if pdf_only is not None:
        if pdf_only.exists() or pdf_only.is_symlink() or not pdf_only.resolve().is_relative_to(scratch):
            raise ValueError("Choose a new directory under the external temporary directory.")
        pdf_only = pdf_only.resolve()
    with tempfile.TemporaryDirectory(dir=scratch, prefix="equation-plates-") as td:
        work = Path(td)
        (work/"values.tex").write_text(coordinates(), encoding="ascii")
        shutil.copyfile(HERE/"plates.tex", work/"plates.tex")
        shutil.copyfile(ROOT/"vendor/myvis/assets/styles/nature_tikz.tex", work/"nature_tikz.tex")
        env = dict(os.environ, TMP=td, TEMP=td, TMPDIR=td, TEXMFOUTPUT=td,
                   MIKTEX_ENABLE_INSTALLER="0", shell_escape="f")
        engines = ("pdflatex",) if pdf_only is not None else ("pdflatex", "latex")
        for engine in engines:
            cmd = [engine, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "plates.tex"]
            result = subprocess.run(cmd, env=env, cwd=td, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=150)
            if result.returncode:
                raise RuntimeError(result.stdout.decode(errors="replace")[-1700:])
        if pdf_only is not None:
            pdf_only.mkdir()
            shutil.copyfile(work/"plates.pdf", pdf_only/"Run3.pdf")
            return
        subprocess.run(["dvisvgm", "--no-fonts", "--exact-bbox", "--page=1-3",
                        "--output=plate-%p.svg", "plates.dvi"], env=env, cwd=td,
                       timeout=90, check=True)
        for page, name in enumerate(NAMES, 1):
            svg = (work/f"plate-{page}.svg").read_text(encoding="utf8")
            tree = ElementTree.fromstring(svg)
            for layer in ("concept", "data", "labels"):
                assert len(tree.find(f".//*[@id='{name}-{layer}']")) > 0
            (HERE/f"{name}.svg").write_text(svg, encoding="utf8", newline="\n")
        shutil.copyfile(work/"plates.pdf", HERE/"Run3.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-only", type=Path, metavar="FRESH_DIRECTORY",
                        help="write only Run3.pdf to new temporary storage, leaving tracked plates intact")
    build(parser.parse_args().pdf_only)
