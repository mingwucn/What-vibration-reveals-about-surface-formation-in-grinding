"""Build one verified edition of the current paper in the selected layout."""
from pathlib import Path
from hashlib import sha256, sha1
import csv
from decimal import Decimal
import json
import re
import shutil
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from compile import publish_outputs
from nc_cas import build_cas, check_cas

import pymupdf as pdf

REVISION = "17c9a7e1a0ca126a2c3f92d0eaebc3d52561a880"


def load(path):
    return json.loads(path.read_bytes())


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def crosswalk(root, release):
    """Join existing evidence by recording key, preserving the unverified stylus linkage."""
    evidence = {r["id"]: r for r in load(root / "research/registry/evidence.json")["records"]}

    def indexed(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        by_key = {r["pass_key"]: r for r in rows}
        check(len(rows) == len(by_key) == 320 and "" not in by_key, f"Recording keys in {path}")
        return by_key

    def archived(eid, name):
        record = evidence[eid]
        manifest = root / record["path"]
        data = manifest.read_bytes()
        check(blob_id(data) == record["blob_sha"], f"Unexpected manifest for {eid}")
        path = manifest.parent / name
        check(digest(path) == load(manifest)["files"][name], path)
        return indexed(path)

    records = indexed(release / "SupplementaryData1.csv")
    passes = archived("EVD-005", "passes.csv")
    clock = archived("EVD-006", "clock.csv")
    check(records.keys() == passes.keys() == clock.keys(), "Archive key sets differ")
    rows = []
    for key, row in records.items():
        p, t = passes[key], clock[key]
        block = row["archive_block"]
        check(block == p["block_id"] == t["block_id"] and key == f"{block}-{int(t['index']):02d}",
              f"Run or position mismatch at {key}")
        check(row["recording_sha256"] == p["sha256"], f"Recording identity mismatch at {key}")
        value = row["archive_ra_um"]
        check((not value and not p["measured_ra_um"] and key == "1-01") or
              (value and p["measured_ra_um"] and Decimal(value) == Decimal(p["measured_ra_um"])),
              f"Archived roughness mismatch at {key}")
        core = block not in {"7", "8", "9"}
        rows.append(dict(**row, recording_position=t["index"], recording_start=t["start"],
                         acquisition_rank=int(float(t["global_rank"])), wheel_m_s=p["wheel"],
                         workpiece_rpm=p["rpm"], depth_um=p["depth"], primary_signal=int(core),
                         primary_pair=int(core and bool(value)),
                         primary_later_target=int(core and bool(value) and int(t["index"]) >= 6)))
    check({r["acquisition_rank"] for r in rows} == set(range(1, 321)), "Acquisition ranks")
    for col, total in (("primary_signal",260), ("primary_pair",259), ("primary_later_target",195)):
        check(sum(r[col] for r in rows) == total, f"Unexpected support in {col}")
    with (release / "SupplementaryData4.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


TIKZ_INPUTS = {
    "images/nc/plate_layout.tex": "5889c8f0e6c94b3b9ad972e2d3068cf9c859e776a4ada5b0fe4a64ec39b49caa",
    "images/task003/contact.tex": "8a6f98998fecf2830bacd2caa79ca39f37a604f21f42e2197ef672b6c584932b",
    "vendor/myvis/assets/styles/nature_tikz.tex": "17fc5fb736b537eb449b6c91129b7accd5cdb95cef8386dcc1979edd1b2cc1f8",
}


def blob_id(data):
    return sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def check_pin(root, pin):
    path = root / pin["path"]
    data = path.read_bytes()
    check(blob_id(data) == pin["blob"] and sha256(data).hexdigest() == pin["sha256"], path)


def check_receipt(source, receipt):
    check(receipt["validation"]["compliant"] and receipt["spec"]["width_mm"] == 164.6
          and receipt["outputs"]["pdf"]["sha256"] == digest(source), source)


def sealed_file(root, collection, rel):
    folder = root / "evidence/runs" / collection
    manifest = load(folder / "manifest.json")
    source = folder / rel
    check(manifest["myvis_revision"] == REVISION and digest(source) == manifest["files"][rel], rel)
    return source


def archived_display(root, rel):
    if rel.startswith("images/mechanics/"):
        source = root / rel
        receipt = load(source.with_suffix(".json"))
        check(receipt["evidence"]["revision"] == REVISION, rel)
        for pin in receipt["evidence"]["inputs"].values():
            check_pin(root, pin)
    else:
        turns = rel == "images/p2_turns.pdf"
        folder = "P2_displays_v1" if turns else "P2_study_v1"
        stem = "turns" if turns else Path(rel).stem
        source = sealed_file(root, folder, rel)
        receipt = load(sealed_file(root, folder, f"receipts/{stem}.json"))
        info = receipt["evidence"]
        inputs = info.get("files") or info["sources"]
        for name, sha in inputs.items():
            check(digest(root / name) == sha, name)
    check_receipt(source, receipt)
    if rel == "images/p2_f21.pdf":
        # The study supplies a-c. Only the synthesis composite includes d-e.
        # Its renderer receipt covers the extension, not the merged PDF.
        collection = "P2_synthesis_v1"
        extra = load(sealed_file(root, collection, "receipts/p2_f21.json"))
        check(extra["evidence"]["profile"] == REVISION, rel)
        for name, sha in extra["evidence"]["sources"].items():
            check(digest(root / name) == sha, name)
        check_receipt(sealed_file(root, collection, "extensions/p2_f21.pdf"), extra)
        source = sealed_file(root, collection, rel)
    return source


def stage_exhibits(root, src):
    """Use author-edition panels from the verified archives and adapt legacy floats in staging."""
    for name, sha in TIKZ_INPUTS.items():
        check(digest(root / name) == sha, name)
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, src / name)
    setup = (src / "main/nc/s01.tex").read_text(encoding="utf8")
    for name in re.findall(r"\{(images/setup/\w+\.png)\}", setup):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sealed_file(root, "P2_displays_v1", name), src / name)
    for nc in ("Results", "Supplementary"):
        text = (src / f"main/nc/{nc}.tex").read_text(encoding="utf8")
        for rel in re.findall(r"\\input\{(main/(?:exhibits/\w+|nc/s\d+)\.tex)\}", text):
            tex = (root / rel).read_text(encoding="utf8").replace("[pos=htbp]", "[htbp]")
            if rel == "main/exhibits/t07.tex":
                tex = tex.replace(r"\begin{pairedtable}", r"\begin{table}[htbp]")
                tex = tex.replace(r"\end{pairedtable}", r"\end{table}")
            (src / rel).write_text(tex, encoding="utf8")
            for img in re.findall(r"\{(images/(?:p2_|mechanics/)\w+\.pdf)\}", tex):
                (src / img).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(archived_display(root, img), src / img)


    # Bind every viewport to the archived bytes actually passed to TeX.
    records = load(root / "research/registry/artifacts.json")["records"]
    panel_sources = {record["review_source"]: record["review_panels"]
                     for record in records if "review_panels" in record}
    si = (src / "main/nc/Supplementary.tex").read_text(encoding="utf8")
    check(set(panel_sources) == set(re.findall(r"\\input\{(main/nc/s\d+\.tex)\}", si)),
          "Incomplete supplementary panel registry")
    for caption, pins in panel_sources.items():
        body = (src / caption).read_text(encoding="utf8")
        images = re.findall(r"\{(images/[^{}]+?\.(?:pdf|png|tex))\}", body)
        check(set(images) == set(pins), caption)
        for name, pin in pins.items():
            check_pin(root, pin)
            check(digest(src / name) == pin["sha256"], name)


# Compact layout moves four whole floats, in reading order. The same caption,
# source PDF and surrounding numerical results serve both editions.
COMPACT_FIGURES = (
    ("Results", "fig7", "fig:nc7", "Inspection costs and missed excursions"),
    ("Discussion", "exchange", "fig:nc-exchange", "Exchange of matched rings"),
    ("Methods", "validation", "fig:nc-validation", "Training partitions for run 16"),
    ("Methods", "physical_methods", "fig:nc-mechanics-methods", "Contact and structural calculations"),
)


def compact_displays(nc):
    guide, plates = [], [r"\section{Additional figures for the main text}"]
    for number, (section, stem, label, title) in enumerate(COMPACT_FIGURES, 24):
        text = nc / f"{section}.tex"
        body = text.read_text(encoding="utf8")
        call = rf"\input{{main/nc/{stem}.tex}}"
        ref = rf"Fig.~\ref{{{label}}}"
        check(body.count(call) == 1 and ref in body, stem)
        check(rf"\label{{{label}}}" in (nc / f"{stem}.tex").read_text(encoding="utf8"), label)
        text.write_text(body.replace(call, "").replace(ref, rf"Supplementary Fig.~S{number}"),
                        encoding="utf8")
        guide.append(rf"{title} & {ref}, p.~\pageref{{{label}}}\\")
        plates.extend([call, r"\clearpage"])
    si = nc / "Supplementary.tex"
    body = si.read_text(encoding="utf8")
    for marker, insert in [(r"\bottomrule", guide), (r"\bibliographystyle", plates)]:
        check(marker in body, marker)
        body = body.replace(marker, "\n".join(insert) + "\n" + marker, 1)
    si.write_text(body, encoding="utf8")


def check_display_revision(root, figures, src, inventory):
    base = "15eace03d8fa5a2d356b4b5e52b7f6cc13c3926c"
    for stem in ("pipeline", "landscape", "decomposition", "exchange", "validation", "membership",
                 "physical_methods"):
        receipt = load(figures / f"{stem}.json")
        info = receipt["evidence"]
        check(receipt["spec"]["stem"] == stem and info["myvis_revision"] == REVISION
              and info["commit"] in {base, inventory["commit"]}, stem)
        check(info["sources"] and info["recipe_sha256"], stem)
        for key, pin in info["sources"].items():
            check_pin(root, pin)
            if key in inventory["files"]:
                saved = inventory["files"][key]
                check(all(pin[k] == saved[k] for k in ("path", "blob", "sha256", "evidence")), key)
        for name, sha in info["recipe_sha256"].items():
            check(digest(root / name) == sha, name)
        if stem == "exchange":
            # The analytic derivation and original panel predate this revision.
            old = info["derivation"]
            check(old["commit"] == base and set(old["files"]) == {"identity", "illustration"}, stem)
            for pin in old["files"].values():
                data = subprocess.check_output(["git", "show", f"{base}:{pin['path']}"], cwd=root)
                check(blob_id(data) == pin["blob"] and sha256(data).hexdigest() == pin["sha256"], stem)
        source = figures / f"{stem}.pdf"
        check_receipt(source, receipt)
        if stem != "landscape":
            shutil.copyfile(source, src / "images/nc" / source.name)


def stage(root, src, *, compact=False):
    for folder in ("main/nc", "images/nc", "main/exhibits"):
        (src / folder).mkdir(parents=True)
    for f in (root / "main/nc").glob("*.tex"):
        shutil.copyfile(f, src / "main/nc" / f.name)
    for entry, target in (("Manuscript", "Manuscript"), ("Supplementary_Materials", "Supplementary")):
        files = (root / f"{entry}.tex").read_text(encoding="utf8").splitlines()
        check([line for line in files if line and not line.startswith("%")] ==
              [rf"\input{{main/nc/{target}.tex}}"], f"NC entry mismatch in {entry}.tex")

    shutil.copyfile(root / "ref.bib", src / "ref.bib")
    figures = root / "images/nc"
    inventory = load(figures / "sources.json")
    for item in inventory["files"].values():
        check_pin(root, item)
    for i in range(1, 8):
        receipt = load(figures / f"fig{i}.json")
        source = figures / f"fig{i}.pdf"
        check(receipt["evidence"]["myvis_revision"] == REVISION and
              receipt["evidence"]["commit"] == inventory["commit"] and
              receipt["validation"]["compliant"] and receipt["spec"]["width_mm"] == 164.6 and
              receipt["outputs"]["pdf"]["sha256"] == digest(source), source)
        for key, item in receipt["evidence"]["sources"].items():
            pin = inventory["files"][key]
            check(all(item[field] == pin[field] for field in ("path","blob","sha256","evidence")), key)
        shutil.copyfile(source, src / "images/nc" / source.name)

    overview = load(figures / "overview.json")
    info = overview["evidence"]
    check(info["myvis_revision"] == REVISION and info["commit"] == inventory["commit"], "overview")
    for pin in [*info["sources"].values(), info["schematic"]]:
        check_pin(root, pin)
    for name, sha in info["recipe_sha256"].items():
        check(digest(root / name) == sha, name)
    check_receipt(figures / "overview.pdf", overview)
    shutil.copyfile(figures / "overview.pdf", src / "images/nc/overview.pdf")
    angular = load(figures / "angular.json")
    info = angular["evidence"]
    check(info["myvis_revision"] == REVISION and info["commit"] == inventory["commit"], "angular")
    for pin in info["sources"].values():
        check_pin(root, pin)
    for name, sha in info["recipe_sha256"].items():
        check(digest(root / name) == sha, name)
    check_receipt(figures / "angular.pdf", angular)
    shutil.copyfile(figures / "angular.pdf", src / "images/nc/angular.pdf")
    turns = "images/p2_turns.pdf"
    shutil.copyfile(archived_display(root, turns), src / turns)
    nc = src / "main/nc"
    title = (nc / "Title.tex").read_text(encoding="utf8").strip()
    check(r"\newcommand{\NCTitle}{" + title + "}" in (nc / "format.tex").read_text(encoding="utf8"),
          "NC and CAS title mismatch")

    stage_exhibits(root, src)
    check_display_revision(root, figures, src, inventory)
    if compact:
        compact_displays(nc)


def check_pdf(path, figures, tables):
    with pdf.open(path) as doc:
        content = "\n".join(p.get_text() for p in doc)
        check("??" not in content and "[?]" not in content, path)
        for kind, count in (("figure", figures), ("table", tables)):
            labels = [k for k in doc.resolve_names() if k.startswith(kind + ".caption.")]
            check(len(labels) == count, f"{path.name} {kind} destinations: {labels}")
        for page in doc:
            for link in page.get_links():
                check("file" not in link and ("uri" in link or 0 <= link.get("page",-1) < len(doc)),
                      f"{path.name} broken link on p. {page.number + 1}: {link}")
            for x0,y0,x1,y1,*_ in page.get_text("words"):
                check(x0 >= -1 and y0 >= -1 and x1 <= page.rect.width+1 and y1 <= page.rect.height+1,
                      f"{path.name} p. {page.number + 1} text outside media box")
        if tables == 12:
            check(len(re.findall(r"Supplementary Note \d+\.", content)) == 12, "SI navigation")
        print(f"{path.name}: {len(doc)} pages, {figures} figures, {tables} tables")


def supplementary_sources(root):
    """Resolve the 19 publication aliases to their registered, retained files."""
    records = {r["id"]: r for r in load(root / "research/registry/evidence.json")["records"]}
    index = records["EVD-030"]["supplementary_index"]
    check_pin(root, index)
    meta = load(root / index["path"])
    tables = meta["tables"]
    check(set(tables) == {f"SupplementaryData{i}.csv" for i in range(1, 20)}, "Table inventory")
    check(tables[meta["derived_table"]]["evidence_id"] == "EVD-030", "Crosswalk identity")
    for pin in [*meta["inputs"].values(), *tables.values()]:
        path = root / pin["path"]
        check(path.resolve().is_relative_to((root / "evidence").resolve()), path)
        check_pin(root, pin)
        record = records[pin["evidence_id"]]
        source = root / record["path"]
        check(blob_id(source.read_bytes()) == record["blob_sha"], source)
        if record["source_kind"] == "derived_table":
            check(source == path, path)
            continue
        check(path.parent == source.parent, path)
        if record["source_kind"] == "checksum_manifest":
            check(f'{pin["sha256"]}  {path.name}' in source.read_text(encoding="utf8").splitlines(), path)
        else:
            entry = load(source)["files"][path.name]
            check(pin["sha256"] == (entry if isinstance(entry, str) else entry["sha256"]), path)
    return {name: root / pin["path"] for name, pin in tables.items()}


def package_supplementary_data(root, release, tables):
    """Export only on request. Never duplicate individual CSVs in the review folder."""
    files = {**tables, "DataGuide.md": root / "main/nc/DataGuide.md"}
    target = release / "SupplementaryData.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    with ZipFile(target) as archive:
        check(set(archive.namelist()) == set(files), target)
        for name, path in files.items():
            check(archive.read(name) == path.read_bytes(), name)


def source_archive(source, entry, bbl, target, *, cas=False):
    """One editable article with embedded references and only its own assets."""
    def inline(name):
        tex = (source / name).read_text(encoding="utf8").rstrip()
        return re.sub(r"\\input\{(main/nc/\w+\.tex|cas_body\.tex)\}",
                      lambda match: inline(match[1]), tex)

    article = inline(entry)
    if not cas:
        # Expand our internal title formatting in the portable article.
        for macro in ("heading", "draftline", "NCTitle"):
            definition = re.compile(r"^\\newcommand\{\\" + macro +
                                    r"\}(?:\[1\])?\{(.*)\}\n", re.MULTILINE)
            value = definition.search(article)[1]
            article = definition.sub("", article)
            if macro == "heading":
                article = article.replace(r"\heading{\NCTitle}", value.replace("#1", r"\NCTitle"))
            else:
                article = article.replace("\\" + macro, value)
    article, n = re.subn(r"\\bibliographystyle\{naturemag\}\s*\\bibliography\{ref\}",
                         lambda _: bbl.read_text(encoding="utf8").strip(), article)
    check(n == 1 and r"\begin{thebibliography}" in article and r"\input{main/" not in article, target)
    assets = set(re.findall(r"\{(images/[\w/]+\.pdf)\}", article))
    # One additional PDF supplies the detailed three-axis polar maps.
    check(len(assets) == article.count(r"\begin{figure}") + 1, f"Figure files in {target.name}")
    check("images/nc/landscape.pdf" not in assets, "Presentation figure in manuscript")
    if cas:
        assets.update(("cas-sc.cls", "cas-common.sty"))
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("Manuscript.tex", article + "\n")
        for name in sorted(assets):
            archive.write(source / name, name)


def portable_article(archive, original, work, latex):
    """Use the actual single-file TeX export to typeset the selected article PDF."""
    src, scratch = work / "portable-source", work / "portable-build"
    scratch.mkdir()
    with ZipFile(archive) as bundle:
        for entry in bundle.namelist():
            check((src / entry).resolve().is_relative_to(src), entry)
        bundle.extractall(src)
    [article] = latex(src, scratch).build(["Manuscript.tex"])
    with pdf.open(original) as modular, pdf.open(article) as single:
        check(len(modular) == len(single) and all(
            a.get_text().split() == b.get_text().split() for a, b in zip(modular, single)
        ), "Single-file article content differs from the modular source")
    return article


def join_copy(files, target):
    with pdf.open() as combined:
        toc, links = [], []
        for f in files:
            with pdf.open(f) as doc:
                offset = len(combined)
                toc.append([1, f.stem, offset+1])
                toc.extend([level+1, title, page+offset] for level,title,page in doc.get_toc())
                # The two PDFs reuse destination names. Resolve them before joining.
                combined.insert_pdf(doc, links=False)
                for page in doc:
                    for a in page.get_links():
                        if "uri" in a:
                            link = dict(kind=pdf.LINK_URI, uri=a["uri"])
                        else:
                            point = a["to"]
                            if "nameddest" in a:
                                point = point * doc[a["page"]].transformation_matrix
                            link = dict(kind=pdf.LINK_GOTO, page=offset+a["page"], to=point)
                        link["from"] = a["from"]
                        links.append((offset+page.number, link))
        for i, link in links:
            combined[i].insert_link(link)
        combined.set_toc(toc)
        combined.save(target, garbage=3, deflate=True)
    with pdf.open(target) as joined:
        actual = [(p.number, a.get("page"), a.get("uri")) for p in joined for a in p.get_links()]
        check(actual == [(i, a.get("page"), a.get("uri")) for i, a in links],
              "Missing or displaced link in reading copy")


REVIEW_FILES = {"Manuscript.pdf", "Manuscript_with_Supplement.pdf", "Manuscript.zip",
                "Supplementary.pdf", "CoverLetter.pdf"}


def verify_previous_review(directory):
    """Replace only a complete, unmodified build with a known set of files."""
    if not directory.exists():
        return []
    required = REVIEW_FILES | {"SHA256SUMS"}
    owned = required | {"SupplementaryData.zip"}
    files = [p for p in directory.iterdir() if p.name in owned]
    if not files:
        return []
    names = {p.name for p in files}
    check(names == required or names == required | {"SupplementaryData.zip"},
          "Unrecognised contents in output/. Preserving the directory.")
    for p in files:
        check(p.is_file() and not p.is_symlink() and p.resolve().parent == directory,
              f"Unexpected file in output/: {p.name}")
    expected = "".join(f"{digest(directory / name)}  {name}\n"
                       for name in sorted(names - {"SHA256SUMS"}))
    check((directory / "SHA256SUMS").read_bytes() == expected.encode(),
          "Changed files in output/. Preserving the directory.")
    return sorted(files, key=lambda f: (f.name == "SHA256SUMS", f.name))


def build_review(root, output, latex, *, layout="elsevier", refresh=False, supplementary_data=False,
                 compact=False):
    check(not compact or layout == "nature", "Compact edition requires standard article format")
    check(layout in ("elsevier", "nature"), "Unknown manuscript layout")
    out = output.absolute()
    check(out.resolve() == out and not out.is_symlink(), "Redirected review path")
    if refresh:
        check(out == root / "output", "Only the standard output/ path can be refreshed")
        verify_previous_review(out)
    else:
        check(not out.exists(), f"Choose a fresh review directory: {out}")
    temp = Path(tempfile.gettempdir()).resolve()
    check(not temp.is_relative_to(root) and not out.is_relative_to(temp), "Separate temp and output")
    with tempfile.TemporaryDirectory(prefix="nc-review-", dir=temp) as tmp:
        work = Path(tmp).resolve()
        check(work.parent == temp and not work.is_symlink(), "Unsafe scratch location")
        src, release = work / "source", work / "release"
        release.mkdir()
        tables = supplementary_sources(root)
        stage(root, src, compact=compact)
        builder = latex(src, work)
        source_zip = release / "Manuscript.zip"
        if layout == "elsevier":
            original = build_cas(root, src, work)
            source_archive(work / "cas-source", "main/nc/cas_review.tex",
                           original.with_suffix(".bbl"), source_zip, cas=True)
        else:
            [original] = builder.build(["main/nc/Manuscript.tex"])
            source_archive(src, "main/nc/Manuscript.tex", original.with_suffix(".bbl"), source_zip)
        article = portable_article(source_zip, original, work, latex)
        if layout == "elsevier":
            check_cas(article, src / "main/nc")
        else:
            check_pdf(article, 7 if compact else 11, 3)
        supplement, letter = builder.build(["main/nc/Supplementary.tex", "main/nc/CoverLetter.tex"])
        check_pdf(supplement, 27 if compact else 23, 12)
        check_pdf(letter, 0, 0)
        for f in (article, supplement, letter):
            log = f.with_suffix(".log").read_text(encoding="utf8", errors="replace")
            for issue in re.findall(r"Overfull [^\n]+", log):
                print(f.name, issue)
            shutil.copyfile(f, release / f.name)
        join_copy([article, supplement], release / "Manuscript_with_Supplement.pdf")
        if supplementary_data:
            package_supplementary_data(root, release, tables)
        checks = "".join(f"{digest(p)}  {p.name}\n" for p in sorted(release.iterdir()))
        (release / "SHA256SUMS").write_bytes(checks.encode())
        verify_previous_review(release)
        publish_outputs(list(release.iterdir()), out, clean=refresh, fresh=not refresh,
                        guard=verify_previous_review)
    print(f"Verified {layout} review in {out}")
