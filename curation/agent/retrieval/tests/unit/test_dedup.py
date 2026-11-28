"""Tests for candidate dedup, evidence merge, and confidence scoring."""

from __future__ import annotations

from retrieval_agent.assets.dedup import (
    confidence_from_evidence,
    merge_candidates,
    same_asset,
)
from retrieval_agent.assets.models import AssetEvidence, ResearchAsset


def _asset(**kw):
    kw.setdefault("asset_id", "asset_x")
    kw.setdefault("parent_article_id", "article_1")
    return ResearchAsset(**kw)


def test_merge_same_label_across_mirrors():
    pmc = _asset(label="Table S1", url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/bin/mmc1.xlsx",
                 source="jats", asset_type="supplement", access_status="open",
                 evidence=[AssetEvidence(source="jats", detail="<supplementary-material>")])
    pub = _asset(label="Supplementary Table 1",
                 url="https://ars.els-cdn.com/content/image/mmc1.xlsx",
                 source="publisher_registry", asset_type="supplement", access_status="open",
                 evidence=[AssetEvidence(source="publisher_registry", detail="elsevier mmc")])
    merged = merge_candidates([pmc, pub])
    assert len(merged) == 1
    m = merged[0]
    # Best URL is the JATS/PMC one; the publisher URL is kept as a mirror.
    assert m.source == "jats"
    assert len(m.mirror_urls) == 1
    assert {e.source for e in m.evidence} == {"jats", "publisher_registry"}
    assert m.confidence > 0.9  # corroborated across two trusted sources


def test_checksum_merges_even_with_different_labels():
    a = _asset(label="mmc1", url="https://a/x.xlsx", checksum="abc123", source="legacy_pipeline")
    b = _asset(label="Table S1", url="https://b/y.xlsx", checksum="abc123", source="jats")
    merged = merge_candidates([a, b])
    assert len(merged) == 1


def test_accession_dedup_across_sources():
    a = _asset(accession="GSE119450", url="https://geo/?acc=GSE119450",
               asset_type="processed_data_accession", source="accession_miner")
    b = _asset(accession="gse119450", url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119450",
               asset_type="processed_data_accession", source="jats")
    assert same_asset(a, b)
    assert len(merge_candidates([a, b])) == 1


def test_distinct_assets_not_merged():
    a = _asset(label="Table S1", url="https://x/mmc1.xlsx", source="jats")
    b = _asset(label="Table S2", url="https://x/mmc2.xlsx", source="jats")
    assert not same_asset(a, b)
    assert len(merge_candidates([a, b])) == 2


def test_most_accessible_access_wins():
    open_mirror = _asset(label="Data S1", url="https://open/x.zip", access_status="open",
                         source="pmc_oa", checksum="z")
    gated = _asset(label="Data S1", url="https://gated/x.zip",
                   access_status="requires_institution", source="publisher_api", checksum="z")
    merged = merge_candidates([open_mirror, gated])[0]
    assert merged.access_status == "open"


def test_validation_failure_caps_confidence():
    a = _asset(label="Table S1", url="https://x/mmc1.xlsx", source="jats",
               validated=False, failure_reason="html_login_page",
               evidence=[AssetEvidence(source="jats", detail="<supplementary-material>")])
    assert confidence_from_evidence(a) <= 0.4


def test_specific_type_wins_over_generic():
    generic = _asset(label="Data S1", url="https://x/d1.zip", asset_type="supplement",
                     source="html", checksum="q")
    specific = _asset(label="Data S1", url="https://x/d1.zip", asset_type="source_data",
                      source="jats", checksum="q")
    merged = merge_candidates([generic, specific])[0]
    assert merged.asset_type == "source_data"
