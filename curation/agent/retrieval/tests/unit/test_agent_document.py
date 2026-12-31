"""Agent-native full text: JATS-first parse + Docling-markdown fallback."""

from __future__ import annotations

from retrieval_agent.assets.agent_document import (
    build_agent_document,
    render_markdown,
    write_agent_document,
)
from retrieval_agent.assets.jats import parse_document

_JATS = """<article>
 <front><article-meta>
   <title-group><article-title>A CRISPR screen in T cells</article-title></title-group>
   <abstract><p>We performed a pooled CRISPR screen in primary T cells.</p></abstract>
 </article-meta></front>
 <body>
   <sec><title>Introduction</title><p>Intro paragraph.</p>
     <sec><title>Background</title><p>Nested paragraph.</p></sec>
   </sec>
   <sec><title>STAR Methods</title><p>We used CRISPR-Cas9.</p></sec>
   <fig><label>Figure 1</label><caption><p>Screen overview.</p></caption></fig>
   <table-wrap><label>Table 1</label><caption><p>Hits.</p></caption></table-wrap>
 </body>
 <back>
   <sec><title>Data availability</title><p>Sequencing data are in GEO under GSE123456.</p></sec>
 </back>
</article>"""


def test_parse_document_extracts_structure():
    jd = parse_document(_JATS)
    assert jd is not None
    assert jd.title == "A CRISPR screen in T cells"
    assert "pooled CRISPR screen" in jd.abstract
    headings = [(s["heading"], s["level"]) for s in jd.sections]
    assert ("Introduction", 1) in headings and ("Background", 2) in headings
    assert "CRISPR-Cas9" in jd.methods
    assert "GSE123456" in jd.data_availability
    assert jd.figures and jd.figures[0]["label"] == "Figure 1"
    assert jd.tables and jd.tables[0]["label"] == "Table 1"


def test_build_agent_document_jats_first_mines_accessions():
    doc = build_agent_document("s1", jats_xml_text=_JATS, jats_source_path="http://x/fullTextXML")
    assert doc.source == "jats"
    assert doc.title and doc.abstract
    assert "GSE123456" in doc.accessions          # mined from the assembled full text
    assert doc.char_count > 0
    assert any(s.level == 2 for s in doc.sections)


def test_build_agent_document_docling_fallback():
    md = ("## Single-cell CRISPR screen\n\nintro text\n\n"
          "## Methods\n\nWe used CRISPR-Cas9 in T cells.\n\n"
          "Figure 1. Screen overview.\n")
    doc = build_agent_document("s2", manuscript_markdown=md, manuscript_md_path="/x.md")
    assert doc.source == "docling"
    assert doc.title == "Single-cell CRISPR screen"
    assert any("Methods" in s.heading for s in doc.sections)
    assert doc.methods and "CRISPR-Cas9" in doc.methods
    assert any("Figure 1" in f["caption"] for f in doc.figures)


def test_build_agent_document_none_when_no_input():
    doc = build_agent_document("s3")
    assert doc.source == "none"


def test_write_agent_document_emits_both_files(tmp_path):
    doc = build_agent_document("s1", jats_xml_text=_JATS)
    ptr = write_agent_document(doc, tmp_path)
    assert (tmp_path / "s1.document.json").exists()
    assert (tmp_path / "s1.fulltext.md").exists()
    assert ptr["source"] == "jats" and ptr["document_path"].endswith("s1.document.json")
    md = render_markdown(doc)
    assert "## Abstract" in md and "GSE123456" in md
