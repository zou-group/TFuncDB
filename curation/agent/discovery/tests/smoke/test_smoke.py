"""Smoke tests.

- ``test_smoke_offline`` runs the full pipeline with a fake in-memory source (no network),
  validating plan -> search -> normalize -> dedup -> score -> artifacts end to end.
- ``test_smoke_live`` is marked ``integration`` and hits PubMed + Europe PMC; deselect with
  ``-m 'not integration'``.
"""

from __future__ import annotations

import json

import pytest

from discovery_agent.config import load_config
from discovery_agent.models import NormalizedRecord, Query, RawRecord
from discovery_agent.orchestrator import Orchestrator, RunOptions
from discovery_agent.sources.base import Source


class FakeSource(Source):
    """In-memory source returning one synthetic relevant record per query."""

    def build_query_string(self, query: Query) -> str:
        return " AND ".join("(" + " OR ".join(c) + ")" for c in query.clauses)

    def search(self, query: Query, max_records: int):
        self.search_log.log(event="search", source=self.name, query_id=query.query_id,
                            result_count=1, cache_hit=False)
        return [RawRecord(source=self.name, source_id=f"{query.query_id}-0",
                          query_id=query.query_id, rank=0,
                          raw={"title": "CRISPR screen in CD8 T cells reveals exhaustion genes",
                               "doi": "10.1/shared"})]

    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        return NormalizedRecord(
            source=self.name, source_id=raw.source_id, doi=raw.raw["doi"],
            title=raw.raw["title"],
            abstract="A pooled CRISPR screen in primary T cells; proliferation and cytotoxicity.",
            query_ids=[raw.query_id],
        )


def test_smoke_offline(tmp_path, monkeypatch, base_dir):
    cfg = load_config(base_dir)
    monkeypatch.setattr(cfg, "base_dir", tmp_path)  # write artifacts to tmp
    # Point all enabled sources at the FakeSource adapter.
    monkeypatch.setattr(
        "discovery_agent.orchestrator.load_source",
        lambda name, cfg, cache, search_log: FakeSource(name, cfg, cache, search_log),
    )
    meta = Orchestrator(cfg).run(RunOptions(mode="smoke", use_cache=False))

    assert meta.n_queries > 0
    assert meta.n_raw_records > 0
    # All synthetic records share one DOI -> dedup collapses to a single candidate.
    assert meta.n_candidates == 1

    cand_file = next((tmp_path / "outputs" / "candidates").glob("candidates_*.jsonl"))
    rows = [json.loads(line) for line in cand_file.read_text().splitlines()]
    assert rows[0]["priority"] == "high"
    assert (tmp_path / "outputs" / "reports").glob("report_*.md")


@pytest.mark.integration
def test_smoke_live(tmp_path, monkeypatch, base_dir):
    cfg = load_config(base_dir)
    monkeypatch.setattr(cfg, "base_dir", tmp_path)
    meta = Orchestrator(cfg).run(
        RunOptions(mode="smoke", sources=["pubmed", "europe_pmc"], use_cache=True)
    )
    assert meta.n_queries > 0
    assert meta.n_raw_records > 0
    assert meta.n_candidates > 0
