"""Title-search tests across adapters (no network)."""

from __future__ import annotations

from pathlib import Path

from discovery_agent.cache import Cache
from discovery_agent.logging_utils import JsonlLogger
from discovery_agent.models import Query
from discovery_agent.sources.arxiv import ArxivSource
from discovery_agent.sources.europe_pmc import EuropePMCSource
from discovery_agent.sources.pubmed import PubMedSource

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
TITLE = "Genome-wide CRISPR Screens in Primary Human T Cells"


def _src(cls, name, cfg, tmp_path):
    return cls(
        name=name,
        cfg=cfg,
        cache=Cache(tmp_path / "cache", enabled=False),
        search_log=JsonlLogger(tmp_path / "log.jsonl"),
    )


def test_pubmed_title_query_is_plain_for_field_param(cfg, tmp_path):
    # PubMed title search uses the esearch `field=title` parameter, so the term is the plain
    # unquoted title (an embedded [Title] tag / quoted phrase triggers "phrase not found").
    src = _src(PubMedSource, "pubmed", cfg, tmp_path)
    q = Query(query_id="t", family="title_search", clauses=[[TITLE]], search_type="title")
    assert src.build_query_string(q) == TITLE


def test_europepmc_title_query_uses_title_field(cfg, tmp_path):
    src = _src(EuropePMCSource, "europe_pmc", cfg, tmp_path)
    q = Query(query_id="t", family="title_search", clauses=[[TITLE]], search_type="title")
    assert src.build_query_string(q) == f'TITLE:"{TITLE}"'


def test_arxiv_title_query_uses_ti(cfg, tmp_path):
    src = _src(ArxivSource, "arxiv", cfg, tmp_path)
    q = Query(query_id="t", family="title_search", clauses=[[TITLE]], search_type="title")
    assert src.build_query_string(q) == f'ti:"{TITLE}"'


def test_arxiv_concept_query_uses_ti_abs(cfg, tmp_path):
    src = _src(ArxivSource, "arxiv", cfg, tmp_path)
    q = Query(query_id="c", family="f", clauses=[["T cell"], ["CRISPR screen"]])
    qs = src.build_query_string(q)
    assert 'ti:"T cell"' in qs and 'abs:"T cell"' in qs and " AND " in qs


def test_search_by_title_empty_returns_nothing(cfg, tmp_path):
    src = _src(PubMedSource, "pubmed", cfg, tmp_path)
    assert src.search_by_title("   ") == []


def test_arxiv_search_and_normalize_with_mock(cfg, tmp_path, monkeypatch):
    src = _src(ArxivSource, "arxiv", cfg, tmp_path)
    xml = (FIXTURES / "arxiv_feed.xml").read_text(encoding="utf-8")

    class FakeResp:
        text = xml

    monkeypatch.setattr(src, "_request", lambda method, url, **kw: FakeResp())

    raw = src.search_by_title("A Deep Learning Framework", max_records=5)
    assert len(raw) == 1
    norm = src.normalize(raw[0])
    assert norm.source_id == "2305.12345v2"
    assert norm.doi == "10.1038/s41592-023-00001-x"
    assert norm.preprint_doi == "10.48550/arxiv.2305.12345"
    assert norm.year == 2023
    assert "Jane Doe" in norm.authors
    assert "CRISPR" in (norm.title or "")
