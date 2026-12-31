"""Mocked PubMed adapter test (no network)."""

from __future__ import annotations

from pathlib import Path

from discovery_agent.cache import Cache
from discovery_agent.logging_utils import JsonlLogger
from discovery_agent.models import Query
from discovery_agent.sources.pubmed import PubMedSource

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "pubmed_efetch.xml"


def _make_source(cfg, tmp_path):
    cache = Cache(tmp_path / "cache", enabled=False)
    log = JsonlLogger(tmp_path / "search.jsonl")
    return PubMedSource(name="pubmed", cfg=cfg, cache=cache, search_log=log)


def test_build_query_string_all_fields_by_default(cfg, tmp_path):
    # field_tag relaxed to "" -> terms search ALL fields (max recall), still AND/OR structured.
    src = _make_source(cfg, tmp_path)
    q = Query(query_id="q1", family="f", clauses=[["T cell", "CD8 T cell"], ["CRISPR screen"]])
    qs = src.build_query_string(q)
    assert '"T cell"' in qs and "[Title/Abstract]" not in qs
    assert " AND " in qs and " OR " in qs


def test_build_query_string_applies_field_tag_when_set(cfg, tmp_path):
    src = _make_source(cfg, tmp_path)
    src.source_cfg = {**src.source_cfg, "field_tag": "[Title/Abstract]"}  # instance-only override
    q = Query(query_id="q1", family="f", clauses=[["T cell"], ["CRISPR screen"]])
    assert '"T cell"[Title/Abstract]' in src.build_query_string(q)


def test_search_and_normalize_with_mocks(cfg, tmp_path, monkeypatch):
    src = _make_source(cfg, tmp_path)
    xml = FIXTURE.read_text(encoding="utf-8")

    monkeypatch.setattr(
        src, "_esearch", lambda term, max_records, field=None: {
            "esearchresult": {"idlist": ["30449619"], "count": "1"}
        }
    )
    monkeypatch.setattr(src, "_efetch", lambda pmids: xml)

    q = Query(query_id="q1", family="f", clauses=[["T cell"], ["CRISPR screen"]])
    raw = src.search(q, max_records=5)
    assert len(raw) == 1

    norm = src.normalize(raw[0])
    assert norm.pmid == "30449619"
    assert norm.doi == "10.1016/j.cell.2018.10.024"
    assert norm.pmcid == "PMC6664445"
    assert norm.year == 2018
    assert "Shifrut E" in norm.authors
    assert "CRISPR" in (norm.title or "")
    assert norm.abstract
