"""Stage retrieved studies into per-study source directories the curator can run on.

The retrieval agent leaves each study as a manifest plus a `raw/<study>/` pile: the
article PDF, supplement bundles, unpacked archives, figures, and whatever a publisher
chose to call things. `curator run` wants two arguments — a directory of tables and one
manuscript — so this turns the pile into that.

Nothing here inspects file CONTENT to decide what a file is. The manifest already states
`asset_type` for every asset it fetched ("article", "supplement", "source_data", ...),
and that statement is what gets applied. The only content-free filters are the file
extension (a `.png` is not a table) and the ground-truth exclusion, which exists because
a study directory that contains the answer key silently invalidates its own evaluation.

Usage, one or more studies fetched by `retrieval-agent retrieve`:

    python stage_corpus.py --out runs/corpus --manifest ../retrieval/outputs/manifests/<study_id>.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

#: Extensions the curator can read as a table. `sources._read` handles delimited text
#: and Excel; anything else would reach the brain as an unopenable file.
TABLE_SUFFIXES = {".xlsx", ".xls", ".csv", ".tsv", ".txt"}

#: Asset types that can carry per-target effect data. Triage decides which of them
#: actually does; this only decides what triage is allowed to see.
DATA_ASSET_TYPES = {"supplement", "source_data", "screen_library"}

#: `raw/<study>/artifact_<id>__<name>` -> the artifact id that names its converted text.
_ARTIFACT = re.compile(r"(artifact_[0-9a-f]+)")


def _artifact_id(local_path: str) -> str | None:
    m = _ARTIFACT.search(Path(local_path).name)
    return m.group(1) if m else None


#: First bytes of a real spreadsheet: `PK` for the OOXML zip, the OLE2 magic for .xls.
#: A download that failed and returned an error page keeps the extension it was asked
#: for — 17 of one study's 41 `.xlsx` files were HTML. Checking the magic is format
#: validation, not inference about content: a file starting `<!doctype` is not a
#: spreadsheet no matter what it is named.
def _is_real_table(p: Path) -> bool:
    if p.suffix.lower() not in (".xlsx", ".xls"):
        return True                       # delimited text is validated when it is read
    try:
        with open(p, "rb") as fh:
            head = fh.read(8)
    except OSError:
        return False
    return head[:2] == b"PK" or head[:4] == b"\xd0\xcf\x11\xe0"


def _tables_under(path: Path) -> list[Path]:
    """Every table at `path`, following one level of unpacked archive."""
    out: list[Path] = []
    if path.is_file():
        if path.suffix.lower() in TABLE_SUFFIXES:
            out.append(path)
        # a bundle downloaded without an extension may have been unpacked beside it
        unpacked = path.with_name(path.name.split("__")[0] + "_unpacked")
        if unpacked.is_dir():
            out += [p for p in unpacked.rglob("*")
                    if p.is_file() and p.suffix.lower() in TABLE_SUFFIXES]
    elif path.is_dir():
        out += [p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in TABLE_SUFFIXES]
    return out


def stage(manifest_path: Path, root: Path, out_dir: Path) -> dict:
    m = json.loads(manifest_path.read_text())
    sid = manifest_path.stem
    assets = [a for a in (m.get("assets") or []) if a.get("local_path")]

    # ---- manuscript: the converted text of the asset the manifest calls the article --
    stx = root / "structured_text" / sid
    manuscript = None
    article_pdf = None
    # The converter writes the article under a canonical name; the per-artifact files
    # beside it are the SUPPLEMENT PDFs converted, which are not the manuscript.
    canonical = stx / f"{sid}.fulltext.md"
    if canonical.exists():
        manuscript = canonical
    for a in assets:
        if a.get("asset_type") != "article":
            continue
        p = Path(a["local_path"])
        if article_pdf is None and p.suffix.lower() == ".pdf" and p.exists():
            article_pdf = p
        if manuscript is not None:
            continue
        aid = _artifact_id(a["local_path"])
        cand = stx / f"{aid}.md" if aid else None
        if cand and cand.exists():
            manuscript = cand
    # No converted text: the PDF itself is the manuscript. `sources.manuscript_text`
    # reads PDFs, so this is a quality step down, not a blocker — and it is reported.
    used_pdf = False
    if manuscript is None and article_pdf is not None:
        manuscript, used_pdf = article_pdf, True

    # ---- tables: whatever the manifest called data, that the curator can open --------
    tables: list[Path] = []
    for a in assets:
        if a.get("asset_type") not in DATA_ASSET_TYPES:
            continue
        tables += _tables_under(Path(a["local_path"]))
    # de-duplicate by name, keeping the largest (publishers mirror the same file)
    best: dict[str, Path] = {}
    rejected = []
    for p in tables:
        if p.name.lower().startswith("groundtruth"):
            continue                       # never let a run see its own answer key
        if not _is_real_table(p):
            rejected.append(p.name)
            continue
        prev = best.get(p.name)
        if prev is None or p.stat().st_size > prev.stat().st_size:
            best[p.name] = p

    out_dir.mkdir(parents=True, exist_ok=True)
    for link in out_dir.iterdir():
        link.unlink()
    staged = []
    for name, p in sorted(best.items()):
        (out_dir / name).symlink_to(p)
        staged.append(name)
    if manuscript is not None:
        (out_dir / f"MANUSCRIPT{manuscript.suffix}").symlink_to(manuscript)

    return {"study_id": sid, "doi": m.get("doi"), "title": (m.get("title") or "")[:90],
            "manuscript": str(manuscript) if manuscript else None,
            "manuscript_is_pdf": used_pdf,
            "n_tables": len(staged), "tables": staged[:12],
            "rejected_not_a_spreadsheet": sorted(set(rejected)),
            "runnable": bool(manuscript and staged)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", nargs="+", metavar="MANIFEST",
                     help="one or more retrieval manifests "
                          "(agent/retrieval/outputs/manifests/<study_id>.json)")
    src.add_argument("--plan", help="JSON from the corpus/retrieval join")
    ap.add_argument("--out", required=True,
                    help="directory to stage into; each study becomes <out>/<study_id>/")
    ap.add_argument("--groups", default="ready,pdfonly")
    args = ap.parse_args()

    if args.manifest:
        # A manifest lives at <retrieval outputs>/manifests/<study_id>.json; the raw files
        # and structured text it points at are under the same outputs root.
        report = []
        for mp in map(Path, args.manifest):
            mp = mp.resolve()
            info = stage(mp, mp.parent.parent, Path(args.out) / mp.stem)
            info.update(key=mp.stem)
            report.append(info)
        Path(args.out, "_staging_report.json").write_text(json.dumps(report, indent=1))
        for r in report:
            state = "ready      " if r["runnable"] else "NOT RUNNABLE"
            print(f"{state} {r['key']}: manuscript={'yes' if r['manuscript'] else 'no'}"
                  f"{' (pdf)' if r['manuscript_is_pdf'] else ''} tables={r['n_tables']}"
                  f"  -> {Path(args.out) / r['key']}")
        return 0 if all(r["runnable"] for r in report) else 1

    plan = json.loads(Path(args.plan).read_text())
    out_root = Path(args.out)
    report = []
    for group in args.groups.split(","):
        for r in plan.get(group, []):
            raw = Path(r["raw"])
            root = raw.parent.parent
            manifest = root / "manifests" / f"{r['sid']}.json"
            if not manifest.exists():
                report.append({"doi": r["doi"], "runnable": False,
                               "why": "manifest missing"})
                continue
            key = f"{r['first_author']}{r['year']}_{r['sid'][-6:]}".lower()
            info = stage(manifest, root, out_root / key)
            info.update(key=key, group=group, first_author=r["first_author"],
                        year=r["year"])
            report.append(info)
    Path(args.out, "_staging_report.json").write_text(json.dumps(report, indent=1))
    ok = [r for r in report if r.get("runnable")]
    print(f"staged {len(ok)} runnable of {len(report)}")
    for r in report:
        if not r.get("runnable"):
            print(f"  NOT RUNNABLE  {r.get('first_author','?')} {r.get('doi')}: "
                  f"manuscript={bool(r.get('manuscript'))} tables={r.get('n_tables', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
