"""Build the agent-native full text: a clean, sectioned document for downstream extraction.

JATS-first (the publisher/PMC article XML is already cleanly structured), falling back to the
Docling markdown of the manuscript PDF. The result is an :class:`AgentDocument` written as both a
machine-readable ``{study}.document.json`` and a human/LLM-readable ``{study}.fulltext.md`` — the
canonical input the metadata-extraction agent reads instead of raw Docling markdown with opaque
artifact IDs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from .accession_miner import AccessionRepositoryMiner
from .jats import parse_document as parse_jats_document
from .models import AgentDocument, AgentSection

# Reused from text_extraction: a figure/table caption line.
_CAPTION_RE = re.compile(r"^\s*(Figure|Fig\.?|Table)\s+S?\d+", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_AVAIL_RE = re.compile(r"data\W*availab|code\W*availab", re.IGNORECASE)
_METHODS_RE = re.compile(r"\b(star\W*)?methods\b|materials and methods", re.IGNORECASE)


def build_agent_document(
    study_id: str,
    *,
    jats_xml_text: Optional[str] = None,
    jats_source_path: Optional[str] = None,
    manuscript_markdown: Optional[str] = None,
    manuscript_md_path: Optional[str] = None,
    miner: Optional[AccessionRepositoryMiner] = None,
    figure_captions: Optional[dict] = None,
) -> AgentDocument:
    """Build an :class:`AgentDocument`, JATS-first then Docling-markdown fallback.

    ``figure_captions`` ({"Figure N": caption}) from the publisher's article page complete or
    replace figure captions when the source is the PDF (Docling), which often truncates them.
    """
    doc = _from_jats(study_id, jats_xml_text, jats_source_path) if jats_xml_text else None
    if doc is None and manuscript_markdown:
        doc = _from_markdown(study_id, manuscript_markdown, manuscript_md_path)
    if doc is None:
        return AgentDocument(study_id=study_id, source="none")

    if figure_captions:
        _apply_figure_captions(doc, figure_captions)

    blob = _assembled_text(doc)
    doc.char_count = len(blob)
    miner = miner or AccessionRepositoryMiner()
    hits = miner.mine_text(blob, source="agent_document", locator="full_text")
    doc.accessions = sorted({h["accession"] for h in hits if h.get("accession")})
    return doc


# -- JATS path ----------------------------------------------------------------------
def _from_jats(study_id, xml_text, source_path) -> Optional[AgentDocument]:
    jd = parse_jats_document(xml_text)
    if jd is None or not (jd.title or jd.abstract or jd.sections):
        return None
    return AgentDocument(
        study_id=study_id, source="jats", source_path=source_path,
        title=jd.title or None, abstract=jd.abstract or None,
        sections=[AgentSection(**s) for s in jd.sections],
        figures=jd.figures, tables=jd.tables,
        methods=jd.methods or None,
        data_availability=jd.data_availability or None,
        code_availability=jd.code_availability or None,
    )


# -- Docling markdown fallback ------------------------------------------------------
def _from_markdown(study_id, markdown, source_path) -> Optional[AgentDocument]:
    if not markdown.strip():
        return None
    lines = markdown.splitlines()
    title = None
    sections: list[AgentSection] = []
    figures: list[dict] = []
    cur_heading, cur_level, buf = None, 1, []

    def flush():
        if cur_heading is not None or buf:
            sections.append(AgentSection(heading=cur_heading or "", level=cur_level,
                                         text="\n".join(buf).strip()))

    for ln in lines:
        m = _MD_HEADING_RE.match(ln)
        if m:
            flush()
            buf = []
            level = len(m.group(1))
            heading = m.group(2).strip()
            if title is None:               # first heading doubles as the title
                title = heading
            cur_heading, cur_level = heading, level
        else:
            buf.append(ln)
            if _CAPTION_RE.match(ln):
                figures.append({"label": ln.strip()[:80], "caption": ln.strip()})
    flush()

    methods = next((s.text for s in sections if _METHODS_RE.search(s.heading)), None)
    avail = next((s.text for s in sections if _AVAIL_RE.search(s.heading)), None)
    return AgentDocument(
        study_id=study_id, source="docling", source_path=source_path,
        title=title, sections=sections, figures=figures,
        methods=methods, data_availability=avail,
    )


_FIGNUM_RE = re.compile(r"\b(?:Fig|Figure)\.?\s*(\d+)", re.IGNORECASE)


def _apply_figure_captions(doc: AgentDocument, captions: dict) -> None:
    """Fill/replace each figure's caption with the publisher's, keyed by figure number.

    Publisher captions are authoritative and complete; we prefer them whenever the existing one is
    missing or shorter (Docling truncation). Figures present only in the publisher set are added.
    """
    by_num = {}
    for label, cap in captions.items():
        m = _FIGNUM_RE.search(label or "")
        if m and cap:
            by_num[int(m.group(1))] = cap
    present: set = set()
    for f in doc.figures:
        m = _FIGNUM_RE.search(f.get("label", "") or "") or _FIGNUM_RE.search(f.get("caption", "") or "")
        if not m:
            continue
        n = int(m.group(1))
        present.add(n)
        pub = by_num.get(n)
        if pub and len(pub) > len(f.get("caption", "") or ""):
            f["caption"] = pub
            f["label"] = f.get("label") or f"Figure {n}"
    for n in sorted(set(by_num) - present):
        doc.figures.append({"label": f"Figure {n}", "caption": by_num[n]})


# -- assembly + writers -------------------------------------------------------------
def _assembled_text(doc: AgentDocument) -> str:
    parts = [doc.title or "", doc.abstract or ""]
    parts += [f"{s.heading}\n{s.text}" for s in doc.sections]
    parts += [f"{f.get('label','')} {f.get('caption','')}" for f in doc.figures]
    parts += [f"{t.get('label','')} {t.get('caption','')}" for t in doc.tables]
    parts += [doc.data_availability or "", doc.code_availability or ""]
    return "\n\n".join(p for p in parts if p)


def render_markdown(doc: AgentDocument) -> str:
    """A clean, sectioned markdown rendering of the document (captions + availability inline)."""
    out: list[str] = []
    if doc.title:
        out += [f"# {doc.title}", ""]
    out += [f"_source: {doc.source}_", ""]
    if doc.abstract:
        out += ["## Abstract", "", doc.abstract, ""]
    for s in doc.sections:
        if s.heading:
            out.append(f"{'#' * min(max(s.level + 1, 2), 6)} {s.heading}")
            out.append("")
        if s.text:
            out += [s.text, ""]
    if doc.figures:
        out += ["## Figures", ""] + [f"- {f.get('caption') or f.get('label')}" for f in doc.figures] + [""]
    if doc.tables:
        out += ["## Tables", ""] + [f"- {t.get('caption') or t.get('label')}" for t in doc.tables] + [""]
    if doc.data_availability:
        out += ["## Data availability", "", doc.data_availability, ""]
    if doc.code_availability:
        out += ["## Code availability", "", doc.code_availability, ""]
    if doc.accessions:
        out += ["## Accessions mentioned", "", ", ".join(doc.accessions), ""]
    return "\n".join(out)


def write_agent_document(doc: AgentDocument, out_dir: Path) -> dict:
    """Write document.json + fulltext.md under ``out_dir``; return a manifest pointer dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{doc.study_id}.document.json"
    md_path = out_dir / f"{doc.study_id}.fulltext.md"
    json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(doc), encoding="utf-8")
    return {
        "source": doc.source, "title": doc.title, "n_sections": len(doc.sections),
        "char_count": doc.char_count, "n_accessions": len(doc.accessions),
        "document_path": str(json_path), "markdown_path": str(md_path),
    }
