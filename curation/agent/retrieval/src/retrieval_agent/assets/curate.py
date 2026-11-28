"""Build a human-legible, categorized view of a study's fetched files.

``outputs/raw/{study}/`` is the immutable, content-addressed byte store (opaque artifact-id
names). This module builds ``outputs/curated/{study}/`` alongside it: files sorted into big
categories and named by both the journal's human label and the source filename, as symlinks into
raw/ (no extra disk), plus an ``INDEX.md`` that shows what's present and what's missing.
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Optional

from .describe import Describer, strip_artifact_prefix
from .normalize import filename_from_url

# Category folders (the user's taxonomy). asset_type -> folder; unknown -> additional_data.
FULL_TEXT, SUPPLEMENT, DATA, FIGURES, TABLES, ADDITIONAL = (
    "1_full_text", "2_supplemental_materials", "3_data", "4_figures", "5_tables",
    "6_additional_data")
_CATEGORY_BY_TYPE = {
    "article": FULL_TEXT,
    "supplement": SUPPLEMENT, "source_data": SUPPLEMENT, "extended_data": SUPPLEMENT,
    "key_resources": SUPPLEMENT, "methods": SUPPLEMENT,
    "processed_data_accession": DATA, "raw_data_accession": DATA, "processed_data_repo": DATA,
    "sequencing_accession": DATA, "sc_count_matrix": DATA, "guide_assignment": DATA,
    "guide_level_result": DATA, "gene_level_result": DATA,
    "figure": FIGURES,
    "code_repo": ADDITIONAL, "protocol_repo": ADDITIONAL, "clinical_trial": ADDITIONAL,
    "preprint_version": ADDITIONAL, "correction": ADDITIONAL,
}
_ALL_CATEGORIES = [FULL_TEXT, SUPPLEMENT, DATA, FIGURES, TABLES, ADDITIONAL]
_SANITIZE = re.compile(r'[/\x00-\x1f]')
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".bmp", ".webp"}
# GEO/SRA accession data + sequencing file types belong in DATA even when the upstream
# asset_type says "supplement" (the accession miner labels GEO samples that way).
_DATA_NAME_RE = re.compile(
    r"(GSM\d+|GSE\d+|GSD\d+|SR[RXPZ]\d+|PRJ[A-Z]+\d+|E-MTAB-\d+|SAMN\d+)"
    r"|\.(cel|fastq|fq|bam|sra|h5ad|h5|mtx|loom|bigwig|bw|bed|narrowpeak|tar)(\.gz)?$",
    re.IGNORECASE)


def _category_for(asset_type: Optional[str], filename: str = "") -> str:
    if filename and _DATA_NAME_RE.search(filename) and not re.search(r"MOESM\d+", filename, re.I):
        return DATA                                  # accession/sequencing data, not a supplement
    return _CATEGORY_BY_TYPE.get(asset_type or "", ADDITIONAL)


def _safe(name: str) -> str:
    return _SANITIZE.sub("_", name).strip()[:180] or "file"


def compose_curated_name(label: Optional[str], file: str, clean_name: Optional[str] = None) -> str:
    """The curated filename: the journal label with the source name in parens, real extension LAST.

    e.g. label "Source Data Fig. 2" + file "…MOESM4_ESM.xlsx" -> "Source Data Fig. 2 (…MOESM4_ESM).xlsx"
    Keeping the extension at the end (not inside the parens) is what lets editors/globs open it.
    """
    if clean_name:
        return _safe(clean_name)
    if label and label != file:
        fstem, fext = os.path.splitext(file)
        return _safe(f"{label} ({fstem})") + fext
    return _safe(file)


def _link(src: Path, dest: Path, link_mode: str) -> None:
    """Create dest pointing at src, replacing any stale entry.

    Default is hardlink: a real directory entry editors/viewers open like any file (symlinks often
    won't render in IDE previews), with no extra disk since it shares the inode with raw/. Falls
    back to a symlink across filesystems where hardlinks aren't possible.
    """
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if link_mode == "copy":
        shutil.copy2(src, dest)
        return
    if link_mode == "symlink":
        os.symlink(os.path.realpath(src), dest)
        return
    try:                                            # hardlink (default)
        os.link(os.path.realpath(src), dest)
    except OSError:
        os.symlink(os.path.realpath(src), dest)     # cross-device fallback


def build_curated_tree(study, manifest, structured, snippet_dir, out_dir, *,
                       link_mode: str = "hardlink", describer: Optional[Describer] = None,
                       figure_min_bytes: int = 8000, data_availability: Optional[str] = None,
                       audit: bool = False, log=None) -> dict:
    """Build outputs/curated/{study}/ and its INDEX.md. Returns a pointer dict for the report."""
    study_id = study.study_id
    root = Path(out_dir)
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)   # rebuild cleanly each run
    describer = describer or Describer(assets=manifest.assets, study=study)

    candidates: list[dict] = []
    seen_src: set = set()

    def add(category, src_path, label, *, size=None, source=None, url=None, clean_name=None,
            asset_type=None):
        src = Path(src_path)
        if not src.exists():
            return
        real = os.path.realpath(src)
        if real in seen_src:
            return                                  # same bytes already queued
        seen_src.add(real)
        source_filename = strip_artifact_prefix(src.name)
        human = label or describer.describe(source_filename) or source_filename
        sz = size if size is not None else src.stat().st_size
        candidates.append({"category": category, "real": real, "file": source_filename,
                           "label": human, "size": sz, "source": source, "url": url,
                           "clean_name": clean_name, "asset_type": asset_type,
                           "is_image": os.path.splitext(source_filename)[1].lower() in _IMAGE_EXTS})

    # Pre-resolve webpage labels (lets the optional LLM pass fill any still-generic ones).
    file_assets = [a for a in manifest.assets if getattr(a, "local_path", None)]
    describer.fill_missing([strip_artifact_prefix(Path(a.local_path).name) for a in file_assets],
                           snippet_dir=snippet_dir)

    # 1. Assets with bytes on disk, sorted into categories (filename can override the type).
    #    Skip assets that failed validation (e.g. an error-page stub) — those aren't real files.
    n_archive_members_hidden = 0
    for a in file_assets:
        if getattr(a, "validated", None) is False:
            continue
        fn = strip_artifact_prefix(Path(a.local_path).name)
        cat = _category_for(a.asset_type, fn)
        # Collapse unpacked-archive members that are analysis *intermediates*: an archive supplement
        # (e.g. a Cell "Data S2" bundle) can unpack to hundreds of motif/log/csv files. Hide those
        # (SUPPLEMENT/ADDITIONAL) and keep the archive itself as the one curated item — but KEEP
        # members that are real deliverables: data files (GEO samples -> 3_data), figures, tables.
        # The hidden bytes remain in raw/ (under *_unpacked/) for the downstream extraction agent.
        if "_unpacked/" in (a.local_path or "") and cat in (SUPPLEMENT, ADDITIONAL):
            n_archive_members_hidden += 1
            continue
        add(cat, a.local_path, describer.describe(fn),
            size=a.size_bytes, source=a.source, url=a.url, asset_type=a.asset_type)

    # 2. Agent-native full text.
    ft = getattr(manifest, "full_text", None) or {}
    for key, label in (("markdown_path", "Agent-native full text (clean markdown)"),
                       ("document_path", "Agent-native full text (structured JSON)")):
        if ft.get(key):
            add(FULL_TEXT, ft[key], label, source=ft.get("source"))

    # 3. Docling in-text tables (-> 5_tables) and extracted figures (-> 4_figures); skip the tiny
    #    images Docling pulls from the PDF that are really UI icons / logos, not study figures.
    # When we already have the publisher's real figure images, the Docling PDF crops are redundant
    # clutter (same figures, lower fidelity) — skip them and keep only the real journal figures.
    have_publisher_figures = any(
        getattr(a, "asset_type", None) == "figure" and getattr(a, "local_path", None)
        and getattr(a, "validated", None) is not False for a in file_assets)
    n_tab, n_fig = 0, 0
    for st in (structured or []):
        if st.status != "converted":
            continue
        for t in (st.table_assets or []):
            if t.get("path"):
                n_tab += 1
                ext = os.path.splitext(t.get("filename", "") or t["path"])[1] or ".csv"
                add(TABLES, t["path"], "In-text table", clean_name=f"In-text table {n_tab}{ext}")
        if have_publisher_figures:
            continue                                  # real journal figures present -> skip PDF crops
        for im in (st.image_assets or []):
            p = im.get("path")
            if p and os.path.exists(p) and os.path.getsize(p) >= figure_min_bytes:
                n_fig += 1
                ext = os.path.splitext(im.get("filename", "") or p)[1] or ".png"
                add(FIGURES, p, "Extracted figure", clean_name=f"Extracted figure {n_fig}{ext}")

    # Dedup image variants: the same figure often arrives as a low-res .gif thumbnail AND a full
    # .jpg (e.g. Extended Data Fig 10). Within a category, for images sharing a human label keep
    # only the largest file.
    candidates = _dedup_image_variants(candidates)

    # Emit: assign unique names, create links, collect index rows.
    rows: dict[str, list] = {c: [] for c in _ALL_CATEGORIES}
    used_names: dict[str, set] = {c: set() for c in _ALL_CATEGORIES}
    for c in candidates:
        cat = c["category"]
        base = compose_curated_name(c["label"], c["file"], c["clean_name"])
        name, i = base, 2
        stem, ext = os.path.splitext(base)
        while name.lower() in used_names[cat]:
            name, i = f"{stem} ({i}){ext}", i + 1
        used_names[cat].add(name.lower())
        cat_dir = root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        try:
            _link(Path(c["real"]), cat_dir / name, link_mode)
        except OSError:
            continue
        rows[cat].append({"label": c["label"], "file": c["file"], "size": c["size"],
                          "source": c["source"], "url": c["url"], "curated_name": name,
                          "asset_type": c.get("asset_type")})

    # Inventory pointers: assets we know about but didn't download (e.g. GEO samples in
    # inventory mode, or oversized/gated files) — listed in INDEX so the catalogue is complete.
    pointers: dict[str, list] = {c: [] for c in _ALL_CATEGORIES}
    seen_ptr: set = set()
    for a in manifest.assets:
        url = getattr(a, "url", None)
        if getattr(a, "local_path", None) or not url or url in seen_ptr:
            continue
        if (a.asset_type or "") == "landing_page":
            continue
        seen_ptr.add(url)
        fn = filename_from_url(url) or (a.label or "")
        cat = _category_for(a.asset_type, fn)
        pointers[cat].append({"label": describer.describe(strip_artifact_prefix(fn)) or a.label or fn,
                              "file": fn, "url": url, "source": getattr(a, "source", None),
                              "reason": getattr(a, "failure_reason", None)})

    # Completeness audit: reconcile the (noisy) gap list against what's actually present in the
    # curated tree — collapse sub-panel/bundled false positives, fix naming/placement, and surface
    # only genuinely-missing items. Mutates rows (renames/moves applied on disk) when enabled.
    root.mkdir(parents=True, exist_ok=True)
    audit_summary = None
    gaps_for_index = list(getattr(manifest, "gaps", None) or [])
    if audit:
        from .llm.audit import audit_curation, render_audit_md
        audit_summary = audit_curation(describer=describer, study=study, gaps=gaps_for_index,
                                       rows=rows, root=root, snippet_dir=snippet_dir, log=log)
        gaps_for_index = audit_summary["real_gaps"]
        try:
            (root / "AUDIT.md").write_text(render_audit_md(study, audit_summary), encoding="utf-8")
        except OSError:
            pass

    index_path = root / "INDEX.md"
    index_path.write_text(
        _render_index(study, manifest, rows, link_mode, data_availability, pointers,
                      gaps_override=gaps_for_index, audit_summary=audit_summary,
                      archive_members_hidden=n_archive_members_hidden),
        encoding="utf-8")
    if log is not None:
        try:
            log.log(event="curated_built", study_id=study_id,
                    n_files=sum(len(v) for v in rows.values()), link_mode=link_mode)
        except Exception:  # noqa: BLE001
            pass
    result = {"path": str(root), "index": str(index_path),
              "counts": {c: len(rows[c]) for c in _ALL_CATEGORIES if rows[c]}}
    if audit_summary is not None:
        result["audit"] = {"n_input_gaps": audit_summary["n_input_gaps"],
                           "n_real_gaps": audit_summary["n_real_gaps"],
                           "renamed": len(audit_summary["renamed"]),
                           "moved": len(audit_summary["moved"]),
                           "llm_used": audit_summary["llm_used"]}
    return result


def _dedup_image_variants(candidates: list[dict]) -> list[dict]:
    """For journal image files sharing a category+label, keep only the largest (drop thumbnails).

    Docling crops (``clean_name`` set, all labelled "Extracted figure") are passed through — they
    are distinct images already uniquely numbered, not format variants of one figure.
    """
    keep: list[dict] = []
    best_idx: dict[tuple, int] = {}
    for c in candidates:
        if not c["is_image"] or c["clean_name"]:
            keep.append(c)
            continue
        # Key on the source-filename STEM (not the human label): publisher figures often arrive as a
        # tiny .gif thumbnail AND a full .jpg with the SAME stem (gr1.gif / gr1.jpg) but, when no
        # descriptive label resolves, different filename-labels — so label-keying missed them.
        stem = os.path.splitext(c["file"])[0].lower()
        key = (c["category"], stem or (c["label"] or "").lower())
        if key not in best_idx:
            best_idx[key] = len(keep)
            keep.append(c)
        elif (c["size"] or 0) > (keep[best_idx[key]]["size"] or 0):
            keep[best_idx[key]] = c
    return keep


def _human_size(n) -> str:
    if not n:
        return "?"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _render_index(study, manifest, rows: dict, link_mode: str,
                  data_availability: Optional[str] = None,
                  pointers: Optional[dict] = None,
                  gaps_override: Optional[list] = None,
                  audit_summary: Optional[dict] = None,
                  archive_members_hidden: int = 0) -> str:
    pointers = pointers or {}
    total = sum(len(v) for v in rows.values())
    out = [f"# Curated files — {study.study_id}", "",
           f"- Title: {getattr(study, 'title', None) or '(unresolved)'}",
           f"- DOI: `{getattr(study, 'doi', None) or '—'}`  "
           f"Status: **{getattr(manifest, 'status', '?')}**  Files: {total}  ({link_mode}s into raw/)",
           ""]
    if audit_summary is not None:
        collapsed = (audit_summary["false_gaps_deterministic"]
                     + len(audit_summary["llm_present"]))
        out += [f"- Audit: {audit_summary['n_input_gaps']} detected gaps → "
                f"**{audit_summary['n_real_gaps']} genuinely missing** "
                f"({collapsed} were sub-panels/bundled/present"
                + (f"; {len(audit_summary['renamed'])} renamed, {len(audit_summary['moved'])} moved"
                   if (audit_summary['renamed'] or audit_summary['moved']) else "")
                + "). See `AUDIT.md`.", ""]
    # Data availability statement (from the manuscript) + the accessions parsed from it, so a
    # human sees what data the study deposited (e.g. the primary GEO SuperSeries) vs. reused.
    da = getattr(manifest, "data_availability", None)
    accs = sorted(set(getattr(da, "accession_ids", []) or [])) if da else []
    if data_availability or accs:
        out += ["## Data availability (from manuscript)", ""]
        if data_availability:
            out += [data_availability.strip()[:1500], ""]
        if accs:
            out += [f"- Accessions mentioned: {', '.join(accs)}", ""]
    if archive_members_hidden:
        out += [f"_Note: {archive_members_hidden} files unpacked from supplemental archive(s) are "
                f"kept in `raw/` (under `*_unpacked/`) but not listed here — the archive itself is "
                f"shown as the single supplemental item._", ""]
    titles = {FULL_TEXT: "1. Full text", SUPPLEMENT: "2. Supplemental materials",
              DATA: "3. Data", FIGURES: "4. Figures", TABLES: "5. Tables",
              ADDITIONAL: "6. Additional data"}
    for cat in _ALL_CATEGORIES:
        items = rows[cat]
        ptrs = pointers.get(cat) or []
        out.append(f"## {titles[cat]} ({len(items)} downloaded"
                   + (f", {len(ptrs)} listed" if ptrs else "") + ")")
        if items:
            out += ["", "| Human label | Source file | Size | Source | URL |",
                    "| --- | --- | ---: | --- | --- |"]
            for r in sorted(items, key=lambda x: str(x["label"])):
                url = f"<{r['url']}>" if r.get("url") else "—"
                out.append(f"| {r['label']} | `{r['file']}` | {_human_size(r['size'])} | "
                           f"{r.get('source') or '—'} | {url} |")
        elif not ptrs:
            out += ["", "_none_"]
        if ptrs:
            out += ["", f"_Listed (not downloaded) — {len(ptrs)}:_", "",
                    "| Human label | File | Source | URL |", "| --- | --- | --- | --- |"]
            for r in sorted(ptrs, key=lambda x: str(x["file"]))[:300]:
                out.append(f"| {r['label']} | `{r['file']}` | {r.get('source') or '—'} | "
                           f"<{r['url']}> |")
        out.append("")
    gaps = gaps_override if gaps_override is not None else (getattr(manifest, "gaps", None) or [])
    out += [f"## Missing / gaps ({len(gaps)})", ""]
    if not gaps:
        out.append("_none_")
    else:
        for g in gaps[:60]:
            what = getattr(g, "missing_label", None) or getattr(g, "missing_asset_type", None) or "?"
            out.append(f"- [{getattr(g, 'severity', '?')}] {what} — {getattr(g, 'detail', '')}")
        if len(gaps) > 60:
            out.append(f"- … and {len(gaps) - 60} more")
    out.append("")
    return "\n".join(out)
