"""Tests for expected-inventory construction and gap detection."""

from __future__ import annotations

from retrieval_agent.assets.completeness import (
    Contribution,
    build_expected_inventory,
    compute_gaps,
    extract_label_mentions,
)
from retrieval_agent.assets.models import ResearchAsset


def _asset(label=None, **kw):
    kw.setdefault("asset_id", "a")
    kw.setdefault("parent_article_id", "art")
    return ResearchAsset(label=label, **kw)


def test_extract_label_mentions():
    text = ("As shown in Figure 3 and Supplementary Table 1, the screen... "
            "see also Table S2, Data S1, Extended Data Fig 4, and Movie S1 (mmc6).")
    labels = extract_label_mentions(text)
    assert "tables1" in labels  # Supplementary Table 1
    assert "tables2" in labels  # Table S2
    assert "datas1" in labels
    assert "extdatafigs4" in labels
    assert "movies1" in labels
    assert "mmcs6" in labels
    # Main "Figure 3" (no S) is not a supplement mention.
    assert "figs3" not in labels


def test_conflict_uses_richer_source():
    ei = build_expected_inventory([
        Contribution("crossref", labels=set(), count=2),
        Contribution("html", labels={"tables1", "tables2", "tables3", "datas1", "datas2", "datas3"}),
    ])
    assert ei.expected_min_count == 6
    assert any(c["type"] == "count_mismatch" and c["source"] == "crossref"
               for c in ei.conflicts)


def test_gaps_high_severity_for_jats():
    ei = build_expected_inventory([
        Contribution("jats", labels={"tables1", "tables2"}),
        Contribution("pdf_text", labels={"datas1"}),
    ])
    assets = [_asset(label="Table S1", url="https://x/mmc1.xlsx", validated=True)]
    gaps = compute_gaps(ei, assets)
    missing = {g.missing_label: g for g in gaps if g.missing_label}
    assert "tables2" in missing and missing["tables2"].severity == "high"
    assert "datas1" in missing and missing["datas1"].severity == "medium"
    assert "tables1" not in missing  # we have it


def test_missing_asset_type_gap():
    ei = build_expected_inventory([
        Contribution("data_availability", asset_types={"code_repository", "raw_data_accession"}),
    ])
    assets = [_asset(asset_type="raw_data_accession", accession="PRJNA1", url="https://x")]
    gaps = compute_gaps(ei, assets)
    missing_types = {g.missing_asset_type for g in gaps if g.missing_asset_type}
    assert "code_repository" in missing_types
    assert "raw_data_accession" not in missing_types


def test_no_gaps_when_complete():
    ei = build_expected_inventory([Contribution("jats", labels={"tables1"})])
    assets = [_asset(label="Supplementary Table 1", url="https://x/t1.xlsx", validated=True)]
    assert compute_gaps(ei, assets) == []
