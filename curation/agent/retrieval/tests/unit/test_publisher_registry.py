"""Tests for the declarative PublisherRegistry."""

from __future__ import annotations

from retrieval_agent.assets.publisher_registry import PublisherRegistry
from retrieval_agent.config import load_config, default_base_dir


def _registry():
    return PublisherRegistry.from_config(load_config(default_base_dir()))


def test_match_by_doi_prefix():
    reg = _registry()
    assert reg.match(doi="10.1016/j.cell.2018.10.024").name == "elsevier"
    assert reg.match(doi="10.1038/s41586-020-2649-2").name == "springer_nature"
    assert reg.match(doi="10.1371/journal.pone.0001234").name == "plos"
    assert reg.match(doi="10.7554/eLife.12345").name == "elife"
    assert reg.match(doi="10.1126/science.abc1234").name == "aaas_science"


def test_match_by_host():
    reg = _registry()
    assert reg.match(urls=["https://www.sciencedirect.com/x"]).name == "elsevier"
    assert reg.match(urls=["https://onlinelibrary.wiley.com/doi/abc"]).name == "wiley"


def test_no_match_returns_none():
    assert _registry().match(doi="10.9999/unknown") is None


def test_elsevier_pii_mmc_candidates():
    reg = _registry()
    entry = reg.match(doi="10.1016/j.cell.2018.10.024")
    cands = entry.candidate_supplement_urls(pii="S0092867418313333")
    urls = [c["url"] for c in cands]
    assert any(u.endswith("S0092867418313333-mmc1.xlsx") for u in urls)
    assert entry.strategy_stop_after() == 2


def test_plos_file_template():
    reg = _registry()
    entry = reg.match(doi="10.1371/journal.pone.0001234")
    cands = entry.candidate_supplement_urls(doi="10.1371/journal.pone.0001234")
    assert any("s001" in c["url"] for c in cands)


def test_extract_pii():
    assert PublisherRegistry.extract_pii(
        "https://www.sciencedirect.com/science/article/pii/S0092867418313333"
    ) == "S0092867418313333"
    assert PublisherRegistry.extract_pii("no pii here") is None


def test_link_hints_present():
    reg = _registry()
    assert "MOESM" in reg.match(doi="10.1038/x").link_hints
