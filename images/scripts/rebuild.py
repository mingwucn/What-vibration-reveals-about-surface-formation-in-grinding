"""Rebuild P2's MyVis plots and Blender illustrations in a fresh external stage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def blender_path():
    custom = os.environ.get("BLENDER_EXE")
    if custom:
        return custom
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    if os.name == "nt":
        home = Path(os.environ["ProgramFiles"]) / "Blender Foundation"
        for install in sorted(home.glob("Blender */blender.exe"), reverse=True):
            return str(install)
    raise FileNotFoundError("Install Blender 5.2 or set BLENDER_EXE to its executable")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_receipts(base, receipts, pdfs):
    """Check the rendered files at their original paths before assembling the release."""
    verified = set()
    for path in receipts:
        receipt = json.loads(path.read_bytes())
        if receipt["profile"]["journal"] != "nature" or receipt["validation"]["compliant"] is not True:
            raise ValueError(f"Failed MyVis validation for {path}")
        for record in receipt["outputs"].values():
            output = base / record["path"]
            if (output.resolve() != output or not output.is_relative_to(base)
                    or digest(output) != record["sha256"]):
                raise ValueError(f"Invalid MyVis output in {path}")
        # Synthesis receipts describe the extensions joined to checked parent panels.
        verified.add(Path(receipt["outputs"]["pdf"]["path"]).name)
    if verified != {pdf.name for pdf in pdfs}:
        raise ValueError(f"Rendered PDFs and MyVis receipts differ in {base}")


def check_size(pdf, pages=1, width=164.6):
    with pymupdf.open(pdf) as doc:
        if len(doc) != pages or any(abs(page.rect.width * 25.4 / 72 - width) > 0.1 for page in doc):
            raise ValueError(f"Expected {pages} page(s) of width {width} mm in {pdf}")


def extra_plates(work, images):
    """Draw the article's additional panels from retained results in fresh directories."""
    mechanics = images / "mechanics"
    mechanics.mkdir()
    receipts = images.parent / "receipts" / "extra_plates"
    receipts.mkdir(parents=True)
    scripts = ["draw", "fem"]
    if (HERE.parent / "mechanics/cases.py").is_file():
        scripts.append("cases")
    for script in scripts:
        print(f"MyVis: mechanics/{script}", flush=True)
        dest = work / ("extra_" + script)
        subprocess.run([sys.executable, "-B", HERE.parent / "mechanics" / (script + ".py"), dest],
                       cwd=work, check=True)
        pdfs = list(dest.glob("*.pdf"))
        check_receipts(dest, dest.glob("*.json"), pdfs)
        for pdf in pdfs:
            check_size(pdf)
            shutil.copyfile(pdf, mechanics / pdf.name)
            shutil.copyfile(pdf.with_suffix(".json"), receipts / pdf.with_suffix(".json").name)

    print("TikZ: equations/Run3.pdf", flush=True)
    dest = images / "equations"
    subprocess.run([sys.executable, "-B", HERE.parent / "equations/build.py", "--pdf-only", dest],
                   cwd=work, check=True)
    check_size(dest / "Run3.pdf", pages=3, width=164)


def main(work, *, with_plates=False):
    if work.is_relative_to(ROOT):
        raise ValueError("Use the external stage supplied by make_figures.py")
    blender = blender_path()
    version = subprocess.check_output([blender, "--version"], text=True).splitlines()[0]
    print(version, flush=True)
    release = work / "release"
    images = release / "images"
    images.mkdir(parents=True)
    recipes = sorted(HERE.glob("*.py")) + [HERE / "visual_specs.json",
                                          HERE.parent / "blender/Grinding_contact.blend"]
    if with_plates:
        recipes.extend(HERE.parent / name for name in (
            "mechanics/draw.py", "mechanics/fem.py", "mechanics/sources.json",
            "mechanics/ring.png", "mechanics/grain.png", "equations/build.py", "equations/plates.tex",
        ))
        recipes.append(ROOT / "vendor/myvis/assets/styles/nature_tikz.tex")
        if (HERE.parent / "mechanics/cases.py").is_file():
            recipes.extend(HERE.parent / "mechanics" / name for name in (
                "cases.py", "case_sources.json", "grain_panels.py", "memory_panels.py",
            ))

    def fingerprints():
        return {p.relative_to(ROOT).as_posix(): digest(p) for p in recipes}

    sources = fingerprints()

    def scene(script, target):
        print(f"Blender: {script}", flush=True)
        log = work / (script + ".log")
        with log.open("wb") as stream:
            result = subprocess.run([blender, "--factory-startup", "--background", "--disable-autoexec",
                                     "--python-exit-code", "1", "--python", HERE / (script + ".py"),
                                     "--", work / target], cwd=work, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(log.read_text(encoding="utf-8", errors="replace")[-2500:])

    def plot(script, group, *args):
        print(f"MyVis: {script}", flush=True)
        dest = work / group
        subprocess.run([sys.executable, "-B", HERE / (script + ".py"), *args], cwd=work, check=True)
        pdfs = list((dest / "images").glob("*.pdf"))
        check_receipts(dest, (dest / "receipts").glob("*.json"), pdfs)
        shutil.copytree(dest / "receipts", release / "receipts" / group)
        for pdf in pdfs:
            # Four parent panels are incorporated into the final composite pages.
            if group in ("mechanics", "plots") and pdf.stem in (
                    "p2_early", "p2_mechanics", "p2_f21", "p2_f22", "p2_contact"):
                continue
            if (images / pdf.name).exists():
                raise ValueError(f"Two recipes emitted {pdf.name}")
            check_size(pdf)
            shutil.copyfile(pdf, images / pdf.name)

    if with_plates:
        extra_plates(work, images)
    scene("overview_scene", "contact.png")
    scene("mechanics_scenes", "scenes")
    scene("two_scales", "scales")
    plot("overview", "overview", work / "overview", "--scene", work / "contact.png")
    plot("render", "plots", work / "plots", "--plots-only")
    plot("mechanics_plates", "mechanics", work / "scenes", work / "mechanics")
    plot("synthesis", "synthesis", work / "synthesis", "--build", work)
    for script in ("prediction_plates", "supplement_plates", "benchmarks", "pass5_models", "low_response"):
        plot(script, script, work / script)
    shutil.copytree(work / "scenes", release / "blender")
    shutil.copytree(work / "scales", release / "blender", dirs_exist_ok=True)
    shutil.copyfile(work / "contact.png", release / "blender/contact.png")
    if fingerprints() != sources:
        raise ValueError("Figure recipes changed during rendering. Rebuild with a stable checkout.")
    profile = json.loads((HERE / "visual_specs.json").read_bytes())["profile"]
    (work / "manifest.json").write_text(json.dumps({
        "profile": profile, "blender": version, "recipe_sha256": sources,
        "figures": {p.relative_to(release).as_posix(): digest(p) for p in images.rglob("*.pdf")},
    }), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-plates", action="store_true", help="render embedded mechanics and equations")
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    main(args.work.resolve(strict=True), with_plates=args.with_plates)
