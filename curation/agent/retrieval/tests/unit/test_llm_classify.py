"""Stage A classification: refinement, grounding drop, and deterministic precedence on merge."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent.assets.dedup import merge_candidates
from retrieval_agent.assets.llm.classify import classify_assets
from retrieval_agent.assets.llm.schemas import AssetClassificationItem, AssetClassificationResult
from retrieval_agent.assets.models import AssetEvidence, ResearchAsset


class _FakeClient:
    """Stands in for LLMClient: returns a canned classification result, no network."""

    def __init__(self, result):
        self.enabled = True
        self.stages = ["classify"]
        self.model = "claude-test"
        self.max_corpus_chars = 100000
        self.allow_type_override = False
        self._result = result
        self.calls = 0

    def start_study(self):  # pragma: no cover - trivial
        pass

    def complete_structured(self, **kw):
        self.calls += 1
        return self._result


def _asset(**kw):
    kw.setdefault("asset_id", "asset_p")
    kw.setdefault("parent_article_id", "article_1")
    return ResearchAsset(**kw)


def _study():
    return SimpleNamespace(study_id="study_1")


def test_classification_refines_and_grounds():
    parent = _asset(label="Table S3", url="https://x/mmc3.xlsx", asset_type="supplement",
                    source="jats")
    corpus = "Table S3 lists gene-level MAGeCK results for every gene in the screen."
    result = AssetClassificationResult(items=[
        AssetClassificationItem(index=0, asset_type="gene_level_result", confidence=0.9,
                                rationale="gene-level MAGeCK table",
                                grounding_quote="gene-level MAGeCK results"),
    ])
    out = classify_assets(_FakeClient(result), _study(), [parent], corpus)
    assert len(out) == 1
    adv = out[0]
    assert adv.source == "llm" and adv.asset_type == "gene_level_result"
    assert adv.asset_id == parent.asset_id and adv.url == parent.url


def test_ungrounded_classification_is_dropped():
    parent = _asset(label="Table S3", url="https://x/mmc3.xlsx", asset_type="supplement",
                    source="jats")
    corpus = "Table S3 lists gene-level MAGeCK results."
    result = AssetClassificationResult(items=[
        AssetClassificationItem(index=0, asset_type="sc_count_matrix", confidence=0.9,
                                rationale="fabricated",
                                grounding_quote="single-cell ATAC peak matrix of hepatocytes"),
    ])
    out = classify_assets(_FakeClient(result), _study(), [parent], corpus)
    assert out == []  # quote not grounded in corpus


def test_specific_roles_are_not_reclassified():
    # An accession asset is already specific; it is not offered to the LLM at all.
    acc = _asset(asset_id="asset_a", accession="GSE1", asset_type="processed_data_accession",
                 url="https://geo/GSE1", source="accession_miner")
    result = AssetClassificationResult(items=[])
    out = classify_assets(_FakeClient(result), _study(), [acc], "irrelevant")
    assert out == []


def test_llm_refines_generic_incumbent_through_merge():
    parent = _asset(label="Table S3", url="https://x/mmc3.xlsx", asset_type="supplement",
                    source="jats")
    advisory = _asset(label="Table S3", url="https://x/mmc3.xlsx",
                      asset_type="gene_level_result", source="llm", confidence=0.9)
    merged = merge_candidates([parent, advisory])
    assert len(merged) == 1
    # Generic, unvalidated incumbent is upgraded by the advisory LLM type.
    assert merged[0].asset_type == "gene_level_result"
    assert merged[0].source == "jats"  # deterministic still owns the record/url


def test_llm_does_not_override_validated_specific_type():
    parent = _asset(label="Data S1", url="https://x/d1.zip", asset_type="source_data",
                    source="jats", validated=True, checksum="z")
    advisory = _asset(label="Data S1", url="https://x/d1.zip",
                      asset_type="gene_level_result", source="llm", confidence=0.95)
    merged = merge_candidates([parent, advisory])
    assert len(merged) == 1
    # Validated, specific (non-generic) incumbent must win with override off.
    assert merged[0].asset_type == "source_data"


def test_llm_never_owns_record_over_deterministic_source():
    # unpaywall/openalex are deterministic but absent from the URL-priority list; the advisory
    # LLM candidate (same URL) must still never become the record source.
    oa = _asset(label="Open-access full text", url="https://oa/full.pdf", asset_type="article",
                source="unpaywall")
    adv = _asset(label="Open-access full text", url="https://oa/full.pdf", asset_type="article",
                 source="llm", confidence=0.9,
                 evidence=[AssetEvidence(source="llm", detail="classify")])
    merged = merge_candidates([oa, adv])
    assert len(merged) == 1
    assert merged[0].source == "unpaywall"
    assert "llm" in {e.source for e in merged[0].evidence}


def test_allow_override_lets_llm_compete():
    parent = _asset(label="Data S1", url="https://x/d1.zip", asset_type="supplement",
                    source="jats")
    advisory = _asset(label="Data S1", url="https://x/d1.zip",
                      asset_type="gene_level_result", source="llm", confidence=0.95)
    merged = merge_candidates([parent, advisory], allow_llm_type_override=True)
    assert merged[0].asset_type == "gene_level_result"
