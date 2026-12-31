"""Mocked OpenAlex adapter test (no network)."""

from __future__ import annotations

from discovery_agent.cache import Cache
from discovery_agent.logging_utils import JsonlLogger
from discovery_agent.models import Query
from discovery_agent.sources.openalex import OpenAlexSource, _reconstruct_abstract


def _src(cfg, tmp_path):
    return OpenAlexSource(
        name="openalex", cfg=cfg,
        cache=Cache(tmp_path / "c", enabled=False),
        search_log=JsonlLogger(tmp_path / "s.jsonl"),
    )


def test_query_string_quotes_one_phrase_per_clause(cfg, tmp_path):
    s = _src(cfg, tmp_path)
    q = Query(query_id="q", family="f", clauses=[["T cell", "CD8 T cell"], ["CRISPR screen"]])
    assert s.build_query_string(q) == '"T cell" "CRISPR screen"'


def test_reconstruct_abstract():
    inv = {"A": [0], "pooled": [1], "CRISPR": [2], "screen": [3]}
    assert _reconstruct_abstract(inv) == "A pooled CRISPR screen"
    assert _reconstruct_abstract(None) is None


def test_search_and_normalize_with_mock(cfg, tmp_path, monkeypatch):
    s = _src(cfg, tmp_path)

    class FakeResp:
        @staticmethod
        def json():
            return {
                "meta": {"count": 1, "next_cursor": None},
                "results": [{
                    "id": "https://openalex.org/W123",
                    "doi": "https://doi.org/10.1016/J.CELL.2018.10.024",
                    "display_name": "Genome-wide CRISPR Screens in Primary Human T Cells",
                    "publication_year": 2018,
                    "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/30449619",
                            "pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6664445"},
                    "authorships": [{"author": {"display_name": "Shifrut E"}}],
                    "abstract_inverted_index": {"Pooled": [0], "screen": [1]},
                    "primary_location": {"source": {"display_name": "Cell"}},
                }],
            }

    monkeypatch.setattr(s, "_request", lambda *a, **k: FakeResp())
    raw = s.search(Query(query_id="q", family="f", clauses=[["T cell"], ["CRISPR screen"]]), max_records=10)
    assert len(raw) == 1 and raw[0].source_id == "W123"

    n = s.normalize(raw[0])
    assert n.doi == "10.1016/j.cell.2018.10.024"
    assert n.pmid == "30449619" and n.pmcid == "PMC6664445"
    assert n.year == 2018 and "Shifrut E" in n.authors
    assert n.abstract == "Pooled screen" and n.journal == "Cell"
