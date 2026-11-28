"""Tests for ScreenAssetCompletenessChecker."""

from __future__ import annotations

from retrieval_agent.assets.models import ResearchAsset
from retrieval_agent.assets.screen_checks import ScreenAssetCompletenessChecker


def _asset(**kw):
    kw.setdefault("asset_id", "a")
    kw.setdefault("parent_article_id", "art")
    return ResearchAsset(**kw)


def test_detects_pooled_crispr_and_flags_missing():
    text = ("We performed a genome-wide pooled CRISPR screen in primary human T cells "
            "and analyzed enrichment with MAGeCK.")
    # Only the sgRNA library is present; guide/gene tables, raw data missing.
    assets = [_asset(label="sgRNA library", asset_type="screen_library", url="https://x/lib.xlsx")]
    res = ScreenAssetCompletenessChecker().check(assets, text)
    assert res["is_screen"]
    assert "pooled_crispr" in res["modalities"]
    assert "raw_seq_accession" in res["missing"]
    assert res["checks"]["sgrna_library"]["present"]
    assert res["warnings"]


def test_complete_pooled_crispr_no_missing_core():
    text = "Genome-wide pooled CRISPR screen; MAGeCK RRA gene-level analysis; FACS sorting."
    assets = [
        _asset(label="sgRNA library", asset_type="screen_library", url="https://x/lib.xlsx"),
        _asset(label="Guide-level counts", asset_type="guide_level_result", url="https://x/g.csv"),
        _asset(label="Gene-level MAGeCK", asset_type="gene_level_result", url="https://x/gene.csv"),
        _asset(accession="GSE119450", asset_type="raw_data_accession", url="https://x"),
        _asset(accession="github.com/lab/screen", asset_type="code_repository", url="https://x"),
        _asset(label="phenotype readout", asset_type="supplement", url="https://x/p.xlsx"),
        _asset(label="count matrix", asset_type="processed_data_accession", url="https://x/c.csv"),
    ]
    res = ScreenAssetCompletenessChecker().check(assets, text)
    # Core high-severity requirements satisfied.
    for key in ("sgrna_library", "guide_level_result", "gene_level_result", "raw_seq_accession"):
        assert res["checks"][key]["present"], key


def test_perturb_seq_detection_and_reference_counts():
    # A bare deposit with no methods detail: the modality is detectable but the domain
    # assets are neither present nor referenced -> they must be flagged.
    text = "We applied Perturb-seq to profile T cells."
    assets = [_asset(accession="GSE1", asset_type="raw_data_accession", url="https://x")]
    res = ScreenAssetCompletenessChecker().check(assets, text)
    assert "perturb_seq" in res["modalities"]
    assert "sc_expression_matrix" in res["missing"]
    assert "guide_assignment" in res["missing"]
    # raw seq accession IS present (deposited as an asset).
    assert "raw_seq_accession" not in res["missing"]


def test_referenced_in_text_counts_as_present():
    # If the methods reference guide assignment / 10x matrices, that satisfies the check
    # even without a dedicated asset (the spec asks for "contain OR reference").
    text = ("Perturb-seq with 10x single-cell RNA-seq; guide assignment per cell was "
            "computed and a count matrix produced.")
    res = ScreenAssetCompletenessChecker().check([], text)
    assert res["checks"]["guide_assignment"]["present"]
    assert res["checks"]["sc_expression_matrix"]["present"]


def test_non_screen_paper_not_flagged():
    text = "A structural study of a membrane protein by cryo-EM."
    res = ScreenAssetCompletenessChecker().check([], text)
    assert not res["is_screen"]
    assert res["missing"] == []
    assert res["warnings"] == []
