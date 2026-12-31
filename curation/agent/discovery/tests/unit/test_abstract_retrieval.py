"""Each enabled source must populate the abstract (the LLM classifier reads title+abstract)."""

from __future__ import annotations

from discovery_agent.models import RawRecord
from discovery_agent.sources.europe_pmc import EuropePMCSource
from discovery_agent.sources.openalex import OpenAlexSource, _reconstruct_abstract


def _src(cls, name, cfg, tmp_path):
    from discovery_agent.cache import Cache
    from discovery_agent.logging_utils import JsonlLogger
    return cls(name=name, cfg=cfg, cache=Cache(tmp_path / "c", enabled=False),
               search_log=JsonlLogger(tmp_path / "s.jsonl"))


def test_europe_pmc_normalize_keeps_abstract(cfg, tmp_path):
    s = _src(EuropePMCSource, "europe_pmc", cfg, tmp_path)
    raw = RawRecord(source="europe_pmc", source_id="X", query_id="q",
                    raw={"title": "A CRISPR screen in T cells",
                         "abstractText": "We performed a pooled CRISPR screen in primary T cells.",
                         "pubYear": "2022"})
    n = s.normalize(raw)
    assert "pooled CRISPR screen" in (n.abstract or "")


def test_openalex_reconstructs_abstract():
    inv = {"Pooled": [0], "CRISPR": [1], "screen": [2], "in": [3], "T": [4], "cells": [5]}
    assert _reconstruct_abstract(inv) == "Pooled CRISPR screen in T cells"
