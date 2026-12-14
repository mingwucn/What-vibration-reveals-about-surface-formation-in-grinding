"""Rebuild publication figures, list their sources, or export the sealed edition."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass(frozen=True)
class Run:
    """A manifest and its checked file locations."""

    directory: Path
    pin: str
    schema: str | None
    files: dict[str, str]

    def read(self, name: str) -> bytes:
        return Paper.checked_bytes(Paper.local_file(self.directory, name), self.files[name])


class Paper:
    """An editable manuscript, its publication index, and its pinned evidence."""

    myvis = "vendor/myvis"
    style = f"{myvis}/assets/styles/nature_tikz.tex"
    style_pin = "17fc5fb736b537eb449b6c91129b7accd5cdb95cef8386dcc1979edd1b2cc1f8"
    # LF-normalized Python and JSON source fingerprint, plus the table style when present.
    profile_pins = {
        "17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880": (
            "b6117545a53a3af1b9163bf12b2e5c6a8f93aa0cfa6d3024545848a3f893ca38", None,
        ),
        "a9f85954ca191498f695a42b14295f19573b9cb5": (
            "19dd2d41b0f2c5054d83cfc53a96907e9ff5d3e47132840b0048eeb115cfbc9c",
            "fdae37c8260db4167f6399500ff00f550e042731b496ea517b53b8b1473fd3a0",
        ),
    }
    archive_schema = "autocam-sealed-publication-v1"
    # These three pinned returns omit the schema field and include file metadata.
    request_commit = "85adb05565c1d024f5ff32f522a9ae53add7626e"
    return_requests = {
        "P2_pass5parts_20261213T081839Z": "research/handoffs/P2_PASS5_DECISION.md",
        "P2_pass5ml_20261213T081839Z": "research/handoffs/P2_ML_BENCHMARKS.md",
        "P2_lowfrf_20261213T081839Z": "research/handoffs/P2_LOW_FREQUENCY_MECHANICS.md",
    }
    source_directories = ("main", "images", "assets", "crossrefs", "CoverLetter")
    optional_sources = ("ref.bib", "cas-sc.cls", "cas-common.sty")
    # These are embedded in exhibits or equations, without independent figure labels.
    additional_plates = {
        "images/equations/Run3.pdf",
        *(f"images/mechanics/{name}.pdf"
          for name in ("contact", "transmission", "history", "inheritance", "fem")),
    }

    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self.config = tomllib.loads(self.local_file(self.root, "paper.toml").read_text(encoding="utf-8"))
        if self.config["schema"] != 1:
            raise ValueError("Unsupported paper.toml schema")

    @staticmethod
    def relative(name: str) -> Path:
        if not isinstance(name, str) or any(char in name for char in '\\<>:"|?*\0'):
            raise ValueError(f"Expected a portable relative path, received {name!r}")
        if any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in name.split("/")):
            raise ValueError(f"Expected a portable relative path, received {name!r}")
        return Path(name)

    @staticmethod
    def local_file(root: Path, name: str) -> Path:
        path = root / Paper.relative(name)
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Expected a regular local file at {path}")
        return path

    @staticmethod
    def checked_bytes(path: Path, digest: str) -> bytes:
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        return content

    @property
    def entries(self) -> list[str]:
        paper = self.config["paper"]
        return paper["default_entries"] + paper.get("optional_entries", [])

    @property
    def figures(self) -> dict:
        return self.config.get("figures", {})

    @property
    def tables(self) -> dict:
        return self.config.get("tables", {})

    @property
    def default_run(self) -> str | None:
        return self.config.get("evidence", {}).get("run")

    @property
    def indexed_sources(self) -> set[str]:
        return {entry["source"] for index in (self.figures, self.tables) for entry in index.values()}

    def _verify_myvis(self) -> None:
        revision = self.config["paper"]["myvis_revision"]
        if revision not in self.profile_pins:
            raise ValueError(f"Unsupported pinned MyVis Nature revision: {revision}")
        source_pin, table_pin = self.profile_pins[revision]
        self.checked_bytes(self.local_file(self.root, self.style), self.style_pin)
        if table_pin is not None:
            table_style = f"{self.myvis}/assets/styles/nature_table.tex"
            self.checked_bytes(self.local_file(self.root, table_style), table_pin)
        base = self.root / self.myvis / "src"
        fingerprint = hashlib.sha256()
        names = (path.relative_to(base).as_posix() for pattern in ("*.py", "*.json")
                 for path in base.rglob(pattern))
        for name in sorted(names):
            content = self.local_file(base, name).read_bytes().replace(b"\r\n", b"\n")
            fingerprint.update(name.encode("utf-8") + b"\0")
            fingerprint.update(hashlib.sha256(content).digest())
        if fingerprint.hexdigest() != source_pin:
            raise ValueError("The populated MyVis Python sources differ from the pinned profile")

    def _verify_runs(self) -> dict[str, Run]:
        lock = json.loads(self.local_file(self.root, "evidence/runs.lock.json").read_bytes())
        if lock["schema"] != "autocam-paper-evidence-v1":
            raise ValueError("Unsupported evidence/runs.lock.json schema")
        pins = lock["runs"]
        if not isinstance(pins, dict) or len({name.casefold() for name in pins}) != len(pins):
            raise ValueError("List distinct run names and their manifest hashes in the evidence lock")
        runs = {}
        for name, pin in pins.items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith("."):
                raise ValueError(f"Invalid sealed run name: {name!r}")
            directory = self.root / "evidence" / "runs" / name
            manifest = json.loads(self.checked_bytes(self.local_file(directory, "manifest.json"), pin))
            if not isinstance(manifest, dict):
                raise ValueError(f"Expected a manifest object in run {name}")
            schema = manifest.get("schema")
            files = manifest.get("files")
            if not isinstance(files, dict) or len({path.casefold() for path in files}) != len(files):
                raise ValueError(f"List distinct files and their SHA-256 hashes in run {name}")
            sizes = {}
            if name in self.return_requests:
                if ("schema" in manifest or manifest.get("run") != name or not files
                        or manifest.get("request") != self.return_requests[name]
                        or manifest.get("request_commit") != self.request_commit
                        or manifest.get("base_sha") != self.request_commit
                        or manifest.get("status") != "complete"
                        or manifest.get("failed_checks") != [] or manifest.get("missing_inputs") != []):
                    raise ValueError(f"Invalid return manifest in run {name}")
                for path, record in files.items():
                    if (not isinstance(record, dict) or set(record) != {"sha256", "bytes", "role"}
                            or type(record["bytes"]) is not int or record["bytes"] < 0
                            or not isinstance(record["role"], str) or not record["role"].strip()):
                        raise ValueError(f"Invalid returned file record for {path} in run {name}")
                    sizes[path] = record["bytes"]
                files = {path: record["sha256"] for path, record in files.items()}
            elif schema not in {"autocam-evidence-v1", "autocam-evidence-v2", self.archive_schema}:
                raise ValueError(f"Unsupported manifest schema in run {name}")
            run = Run(directory, pin, schema, files)
            for path in files:
                size = len(run.read(path))
                if path in sizes and size != sizes[path]:
                    raise ValueError(f"Byte count mismatch for {path} in run {name}")
            runs[name] = run
        if self.default_run is not None and self.default_run not in runs:
            raise ValueError("The default publication run is missing from the evidence lock")
        return runs

    def _selected_input(self, entry: dict, runs: dict[str, Run]) -> tuple[Run, str]:
        name = entry.get("run", self.default_run)
        is_results_table = "result_key" in entry or entry.get("recipe") == "summary_table"
        payload = entry.get("input", "results.json" if is_results_table else entry["file"])
        if name not in runs or payload not in runs[name].files:
            raise ValueError(f"No pinned payload {payload!r} in run {name!r}")
        return runs[name], payload

    def verify(self) -> dict[str, Run]:
        """Check the run and index without executing any figure scripts."""
        self._verify_myvis()
        runs = self._verify_runs()
        aliases = self.config["paper"].get("entry_sources", {})
        for name in {*self.entries, *self.indexed_sources}:
            self.local_file(self.root, aliases.get(name, name))
        outputs = set()
        scripts = set()
        assets = [(label, entry, entry["kind"]) for label, entry in self.figures.items()]
        assets += [(label, entry, "sealed") for label, entry in self.tables.items() if "file" in entry]
        for label, entry, kind in assets:
            if kind == "tikz":
                self.local_file(self.root, entry["file"])
                continue
            if kind not in {"sealed", "python"}:
                raise ValueError(f"Unknown figure kind {kind!r} for {label}")
            output = self.relative(entry["file"]).as_posix()
            if output.casefold() in outputs:
                raise ValueError(f"An indexed output is listed twice: {output}")
            outputs.add(output.casefold())
            self._selected_input(entry, runs)
            if kind == "python":
                script = self.local_file(self.root, entry["script"]).relative_to(self.root)
                if script.parts[0] != "visualizations" or script.suffix != ".py":
                    raise ValueError(f"Put the Python script for {label} in visualizations/")
                if script.as_posix().casefold() in scripts:
                    raise ValueError(f"Give {label} its own figure script")
                scripts.add(script.as_posix().casefold())
                if Path(output).suffix.lower() not in (".pdf", ".png"):
                    raise ValueError(f"Use a PDF or PNG output for {label}")
        for entry in self.tables.values():
            if "file" in entry:
                run, name = self._selected_input(entry, runs)
                self._table_bytes(entry, run, name)
        return runs

    @staticmethod
    def _table_content(run: Run, name: str, key: str) -> bytes:
        data = json.loads(run.read(name))
        tables = data.get("tables") if isinstance(data, dict) else None
        table = tables.get(key) if isinstance(tables, dict) else None
        if not isinstance(table, str) or not table.strip():
            raise ValueError(f"The sealed table {key!r} is missing from {name}")
        return table.encode("utf-8")

    @classmethod
    def _table_bytes(cls, entry: dict, run: Run, name: str) -> bytes:
        recipe = entry.get("recipe")
        if recipe is not None:
            if recipe != "summary_table" or "result_key" in entry:
                raise ValueError("Choose summary_table or a sealed table input")
            return cls._summary_table(run, name)
        if "result_key" in entry:
            return cls._table_content(run, name, entry["result_key"])
        if Path(name).suffix != ".tex":
            raise ValueError("Use a sealed .tex table, a result_key, or the summary_table recipe")
        return run.read(name)

    @staticmethod
    def _summary_table(run: Run, name: str) -> bytes:
        data = json.loads(run.read(name))
        summary = data.get("summary") if isinstance(data, dict) else None
        count = summary.get("count") if isinstance(summary, dict) else None
        if type(count) is not int or count < 0:
            raise ValueError(f"Expected a measurement summary in {name}")
        rows = [r"\begin{tabular}{lr}", r"\hline", r"Statistic & Value \\", r"\hline"]
        for key, label in (("count", "Count"), ("mean", "Mean"), ("min", "Minimum"), ("max", "Maximum")):
            value = summary.get(key)
            if key in summary and value is None and count == 0:
                display = "---"
            elif type(value) is int or (type(value) is float and math.isfinite(value)):
                display = str(value)
            else:
                raise ValueError(f"Invalid summary value for {key} in {name}")
            rows.append(f"{label} & {display} " + r"\\")
        rows.extend([r"\hline", r"\end{tabular}"])
        return ("\n".join(rows) + "\n").encode("utf-8")

    def _python_figure(self, entry: dict, run: Run, name: str) -> bytes:
        temp_root = self._temp_root()
        with tempfile.TemporaryDirectory(prefix="autocam-figure-", dir=temp_root) as temporary:
            stage = Path(temporary).resolve()
            source = stage / "input" / self.relative(name)
            self._write(source, run.read(name))
            manifest = stage / "manifest.json"
            self._write(manifest, self.checked_bytes(self.local_file(run.directory, "manifest.json"), run.pin))
            output = stage / "output" / Path(entry["file"]).name
            output.parent.mkdir()
            myvis = self.root / self.myvis
            python_path = os.pathsep.join(filter(None, (str(myvis), os.environ.get("PYTHONPATH"))))
            environment = dict(os.environ, TMP=str(stage), TEMP=str(stage), TMPDIR=str(stage),
                               MPLCONFIGDIR=str(stage / "matplotlib-cache"), PYTHONPATH=python_path)
            subprocess.run(
                [sys.executable, "-B", str(self.local_file(self.root, entry["script"])),
                 "--input", str(source), "--output", str(output), "--manifest", str(manifest),
                 "--manifest-sha256", run.pin, "--myvis", str(myvis)],
                cwd=stage, env=environment, check=True,
            )
            content = self.local_file(stage, output.relative_to(stage).as_posix()).read_bytes()
            if output.suffix.lower() == ".pdf":
                valid = content.startswith(b"%PDF-") and content.rstrip().endswith(b"%%EOF")
            else:
                valid = content.startswith(b"\x89PNG\r\n\x1a\n")
            if not valid:
                raise ValueError(f"Figure script produced invalid {output.suffix.upper()} bytes: {entry['script']}")
            return content

    def _temp_root(self) -> Path:
        root = Path(tempfile.gettempdir()).resolve(strict=True)
        if root.is_relative_to(self.root):
            raise ValueError("Use an OS temporary directory outside the manuscript")
        return root

    @property
    def bundle(self) -> Path:
        return self.root / "output/figures.zip"

    def figure_inputs(self) -> dict[str, str]:
        return {name: hashlib.sha256(self.local_file(self.root, name).read_bytes()).hexdigest()
                for name in ("paper.toml", "evidence/runs.lock.json")}

    def latest_figures(self) -> dict[str, bytes]:
        """Read a single complete generation. Never silently mix editions."""
        if not self.config["paper"].get("figure_builder"):
            return {}
        if not self.bundle.exists() and not self.bundle.is_symlink():
            return {}
        try:
            with zipfile.ZipFile(self.local_file(self.root, "output/figures.zip")) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                expected = {e["file"] for e in self.figures.values() if e["kind"] != "tikz"}
                if (manifest["inputs"] != self.figure_inputs()
                        or set(manifest["figures"]) != expected):
                    raise ValueError("Figure index or evidence changed")
                result = {}
                for name, digest in manifest["figures"].items():
                    content = archive.read(name)
                    if hashlib.sha256(content).hexdigest() != digest:
                        raise ValueError(f"Figure checksum mismatch for {name}")
                    result[name] = content
                return result
        except (zipfile.BadZipFile, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {self.bundle}: {exc}. Run python -B make_figures.py again.") from exc

    def _tikz_previews(self, stage: Path, runs: dict[str, Run]) -> dict[str, str]:
        """Typeset native artwork for inspection. The manuscript still inputs its live TeX."""
        from compile import LatexBuild

        source, latex = stage / "native", stage / "latex"
        latex.mkdir()
        self._write(source / self.style, self.local_file(self.root, self.style).read_bytes())
        run = runs[self.default_run]
        for name in run.files:
            if name.startswith("images/setup/"):
                self._write(source / self.relative(name), run.read(name))
        compiler = LatexBuild(source, latex)
        previews = {}
        for entry in self.figures.values():
            if entry["kind"] != "tikz":
                continue
            name = entry["file"]
            print(f"TikZ: {name}", flush=True)
            self._write(source / name, self.local_file(self.root, name).read_bytes())
            wrapper = Path(name).name
            self._write(source / wrapper, (r"""\RequirePackage{fix-cm}
\providecommand{\DoNotLoadEpstopdf}{}
\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet,mathtools,siunitx,upgreek}
\usetikzlibrary{arrows.meta,positioning,calc}
\begin{document}
\input{""" + name + r"""}
\end{document}
""").encode())
            pdf, _ = compiler.compile(wrapper)
            payload = pdf.read_bytes()
            dest = Path(name).with_suffix(".pdf").as_posix()
            self._write(stage / "release" / dest, payload)
            previews[dest] = hashlib.sha256(payload).hexdigest()
        return previews

    def _render(self, stage: Path, *, with_plates: bool = False) -> dict:
        builder = self.local_file(self.root, self.config["paper"]["figure_builder"])
        temp = str(stage)
        env = dict(os.environ, TEMP=temp, TMP=temp, TMPDIR=temp, MPLCONFIGDIR=str(stage / "mpl"),
                   MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0")
        command = [sys.executable, "-B", str(builder)]
        if with_plates:
            command.append("--with-plates")
        subprocess.run([*command, temp], cwd=self.root, env=env, check=True)
        return json.loads(self.local_file(stage, "manifest.json").read_bytes())

    @property
    def fresh_figure_names(self) -> set[str]:
        indexed = {entry["file"] for entry in self.figures.values() if entry["kind"] != "tikz"}
        if (self.root / "images/mechanics/cases.py").is_file():
            indexed.update(f"images/mechanics/{name}.pdf" for name in (
                "memory", "pathway", "transient", "mixture", "encounter", "advance", "coupling",
            ))
        return indexed | self.additional_plates

    def rebuild_into(self, work: Path) -> dict[str, bytes]:
        """Render the complete set for a single compilation, without publishing a bundle."""
        if work.exists() or work.is_symlink():
            raise ValueError(f"Choose a new figure work directory: {work}")
        work = work.resolve()
        if work.is_relative_to(self.root) or not work.is_relative_to(self._temp_root()):
            raise ValueError("Build figures under the external OS temporary directory")
        self.verify()
        inputs = self.figure_inputs()
        work.mkdir()
        manifest = self._render(work, with_plates=True)
        if inputs != self.figure_inputs():
            raise ValueError("Figure inputs changed during rendering. Rebuild with a stable checkout.")
        if manifest["profile"] != "mingwucn/MyVis@" + self.config["paper"]["myvis_revision"]:
            raise ValueError("Unexpected MyVis profile for the fresh figures")
        if set(manifest["figures"]) != self.fresh_figure_names:
            raise ValueError("Fresh render does not match the expected set of manuscript figures")
        return {name: self.checked_bytes(self.local_file(work / "release", name), digest)
                for name, digest in manifest["figures"].items()}

    def rebuild(self) -> None:
        runs = self.verify()
        inputs = self.figure_inputs()
        with tempfile.TemporaryDirectory(prefix="paper-figures-", dir=self._temp_root()) as temp:
            stage = Path(temp)
            manifest = self._render(stage)
            previews = self._tikz_previews(stage, runs)
            self._publish_figures(stage, manifest, inputs, previews)

    def _publish_figures(self, stage: Path, manifest: dict, inputs: dict, previews: dict) -> None:
        """Validate the finished set before replacing the last successful build."""
        if inputs != self.figure_inputs():
            raise ValueError("Figure inputs changed during rendering. Rebuild with a stable checkout.")
        manifest["inputs"] = inputs
        manifest["native_previews"] = previews
        manifest["figures"] = {}
        for entry in self.figures.values():
            if entry["kind"] != "tikz":
                name = entry["file"]
                content = self.local_file(stage / "release", name).read_bytes()
                if not content.startswith(b"%PDF-") or not content.rstrip().endswith(b"%%EOF"):
                    raise ValueError(f"Invalid rendered PDF: {name}")
                manifest["figures"][name] = hashlib.sha256(content).hexdigest()
        target = self.bundle
        if target.resolve() != target:
            raise ValueError(f"Expected a local destination at {target}")
        target.parent.mkdir(exist_ok=True)
        # Keep the previous complete edition available until the final rename.
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".figures-", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with zipfile.ZipFile(pending, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for path in (stage / "release").rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(stage / "release").as_posix())
                archive.writestr("manifest.json", json.dumps(manifest, indent=2))
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Published {len(manifest['figures'])} MyVis PDFs and {len(previews)} TikZ previews "
              f"to {target}. LaTeX uses the native TikZ sources at compile time.")

    @staticmethod
    def _write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(content)

    def _write_figures(self, destination: Path, runs: dict[str, Run], *, native: bool = False,
                       latest: dict[str, bytes] | None = None) -> None:
        for entry in self.figures.values():
            output = destination / self.relative(entry["file"])
            kind = entry["kind"]
            if kind == "tikz":
                if native and not output.exists():
                    self._write(output, self.local_file(self.root, entry["file"]).read_bytes())
                continue
            if latest:
                self._write(output, latest[entry["file"]])
                continue
            run, name = self._selected_input(entry, runs)
            content = self._python_figure(entry, run, name) if kind == "python" else run.read(name)
            self._write(output, content)

    def export_figures(self, destination: Path) -> None:
        """Materialize indexed figures in a deliberately requested fresh directory."""
        destination = destination.resolve()
        if destination.is_relative_to(self.root) and not destination.is_relative_to(self.root / "output"):
            raise ValueError("Choose a fresh directory under output/ or outside the paper")
        if destination.exists():
            raise FileExistsError(f"Choose a fresh directory: {destination}")
        runs = self.verify()
        with tempfile.TemporaryDirectory(prefix="autocam-figures-", dir=self._temp_root()) as temporary:
            stage = Path(temporary)
            self._write_figures(stage, runs, native=True)
            shutil.copytree(stage, destination)

    def stage(self, destination: Path, *, sealed: bool = False,
              fresh: dict[str, bytes] | None = None) -> None:
        """Assemble editable sources and indexed evidence at their TeX paths."""
        if destination.resolve().is_relative_to(self.root):
            raise ValueError("Use a build staging directory outside this paper")
        if fresh is not None:
            if sealed:
                raise ValueError("Cannot combine a fresh render with sealed figures")
            if set(fresh) != self.fresh_figure_names:
                raise ValueError("Provide the complete set of freshly rendered manuscript figures")
            for name, content in fresh.items():
                if not content.startswith(b"%PDF-") or not content.rstrip().endswith(b"%%EOF"):
                    raise ValueError(f"Invalid rendered PDF: {name}")
        runs = self.verify()
        destination.mkdir()
        editable = {*self.entries, *self.indexed_sources, self.style}
        editable.update(name for name in self.optional_sources
                        if (self.root / name).exists() or (self.root / name).is_symlink())
        sources = [name for name in self.source_directories
                   if (self.root / name).exists() or (self.root / name).is_symlink()]
        sources.extend(self.config["paper"].get("sources", []))
        for name in sources:
            path = self.root / self.relative(name)
            if path.resolve() != path:
                raise ValueError(f"Use a regular local source at {path}")
            if path.is_dir():
                editable.update(member.relative_to(self.root).as_posix() for member in path.rglob("*")
                                if member.is_file() or member.is_symlink())
            else:
                editable.add(name)
        editable.update(entry["file"] for entry in self.figures.values() if entry["kind"] == "tikz")
        if fresh is not None:
            # Exclude old proofs too. Any new PDF dependency must join the fresh render.
            editable = {name for name in editable
                        if not (name.startswith("images/") and name.lower().endswith(".pdf"))}
        aliases = self.config["paper"].get("entry_sources", {})
        # Keep other editions and duplicate entry sources out of this review package.
        excluded = tuple(self.config["paper"].get("exclude_sources", []))
        for name in sorted(editable):
            if name.startswith(excluded):
                continue
            source = self.local_file(self.root, aliases.get(name, name))
            self._write(destination / self.relative(name), source.read_bytes())
        if fresh is not None:
            print(f"Using {len(fresh)} freshly rendered manuscript graphics.", flush=True)
            for name, content in fresh.items():
                self._write(destination / self.relative(name), content)
        else:
            latest = {} if sealed else self.latest_figures()
            print(f"Figures from {self.bundle}" if latest else "Using the sealed figure sources.", flush=True)
            self._write_figures(destination, runs, latest=latest)
        for entry in self.tables.values():
            if "file" in entry:
                run, name = self._selected_input(entry, runs)
                self._write(destination / self.relative(entry["file"]), self._table_bytes(entry, run, name))
        if self.default_run is not None:
            self._restore_archive_support(destination, runs[self.default_run], fresh=fresh is not None)

    def _restore_archive_support(self, destination: Path, run: Run, *, fresh: bool = False) -> None:
        if run.schema != self.archive_schema:
            return
        indexed = {entry["file"] for entry in (*self.figures.values(), *self.tables.values()) if "file" in entry}
        for name in run.files.keys() - indexed:
            if fresh and name.startswith("images/") and name.lower().endswith(".pdf"):
                continue
            if self.relative(name).parts[0] in self.source_directories:
                self._write(destination / name, run.read(name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="export sealed assets to a fresh directory")
    mode.add_argument("--list", action="store_true", help="verify and list original figure sources")
    args = parser.parse_args()
    try:
        paper = Paper(Path(__file__).resolve().parent)
        if not args.list and args.output is None and paper.config["paper"].get("figure_builder"):
            paper.rebuild()
        elif args.output is None:
            runs = paper.verify()
            for label, entry in paper.figures.items():
                if entry["kind"] == "sealed":
                    run, name = paper._selected_input(entry, runs)
                    source = (run.directory / name).relative_to(paper.root).as_posix()
                else:
                    source = entry.get("script", entry["file"])
                print(f"{label}  {entry['kind']}  {source}")
        else:
            paper.export_figures(args.output)
            print(f"Materialized {len(paper.figures)} indexed figures in {args.output}")
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Figure check failed: {error}\n")


if __name__ == "__main__":
    main()
