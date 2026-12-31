"""Tests for the asset data models and normalization helpers."""

from __future__ import annotations

from retrieval_agent.assets.models import (
    ASSET_TYPES,
    ResearchAsset,
    RetrievalManifest,
    ExpectedInventory,
)
from retrieval_agent.assets.normalize import (
    asset_id_for,
    canonical_url,
    normalize_filename,
    normalize_label,
)


# -- label normalization ---------------------------------------------------------------
def test_normalize_label_equivalences():
    assert normalize_label("Table S1") == "tables1"
    assert normalize_label("Supplementary Table 1") == "tables1"
    assert normalize_label("Supp. Table 1") == "tables1"
    assert normalize_label("supplemental table 01") == "tables1"
    assert normalize_label("Data S2") == "datas2"
    assert normalize_label("Figure S3a") == "figs3a"
    assert normalize_label("mmc4") == "mmcs4"
    assert normalize_label("Source Data Fig. 3") == "sourcedatafigs3"
    assert normalize_label("Extended Data Fig 4") == "extdatafigs4"


def test_source_data_extended_data_does_not_collide_with_source_data_fig():
    # "Source Data Extended Data Fig 1" must keep BOTH modifiers so it stays distinct from
    # "Source Data Fig 1" — otherwise the two files merge and one is dropped during dedup.
    assert normalize_label("Source Data Extended Data Fig. 1") == "sourcedataextdatafigs1"
    assert normalize_label("Source Data Extended Data Fig. 6") == "sourcedataextdatafigs6"
    assert normalize_label("Source Data Fig. 1") != normalize_label("Source Data Extended Data Fig. 1")
    assert normalize_label("Source Data Extended Data Fig. 1") != normalize_label("Extended Data Fig. 1")


def test_normalize_label_unrecognized():
    assert normalize_label("README") is None
    assert normalize_label("") is None
    assert normalize_label(None) is None


# -- filename normalization ------------------------------------------------------------
def test_normalize_filename():
    assert normalize_filename("Table_S1.xlsx") == "tables1xlsx"
    assert normalize_filename("table-s1.XLSX") == "tables1xlsx"
    assert normalize_filename("1-s2.0-S0092-mmc1.xlsx") == "1s20s0092mmc1xlsx"


# -- url canonicalization --------------------------------------------------------------
def test_canonical_url_strips_tracking_and_www():
    a = canonical_url("https://www.cell.com/article/abc?utm_source=x&foo=1")
    b = canonical_url("https://cell.com/article/abc?foo=1")
    assert a == b == "https://cell.com/article/abc?foo=1"


def test_canonical_url_doi_host_and_trailing_slash():
    assert canonical_url("https://dx.doi.org/10.1/x/") == "https://doi.org/10.1/x"


# -- asset id determinism --------------------------------------------------------------
def test_asset_id_deterministic():
    a = asset_id_for("article_1", "supplement", "https://x/mmc1.xlsx")
    b = asset_id_for("article_1", "supplement", "https://x/mmc1.xlsx")
    c = asset_id_for("article_1", "supplement", "https://x/mmc2.xlsx")
    assert a == b != c
    assert a.startswith("asset_")


# -- model smoke -----------------------------------------------------------------------
def test_research_asset_defaults_and_vocab():
    asset = ResearchAsset(asset_id="asset_1", parent_article_id="article_1",
                          asset_type="guide_level_result")
    assert asset.access_status == "unknown"
    assert asset.asset_type in ASSET_TYPES


def test_manifest_jsonable_coerces_sets():
    ei = ExpectedInventory(expected_labels={"tables1", "tables2"},
                           expected_asset_types={"supplement"})
    m = RetrievalManifest(article_id="article_1", expected_inventory=ei)
    data = m.model_dump_jsonable()
    assert data["expected_inventory"]["expected_labels"] == ["tables1", "tables2"]
    assert data["status"] == "needs_manual_review"
