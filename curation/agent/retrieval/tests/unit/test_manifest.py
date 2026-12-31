"""Tests for manifest assembly, status computation, and failure artifacts."""

from __future__ import annotations

import yaml

from retrieval_agent.assets.completeness import Contribution, build_expected_inventory
from retrieval_agent.assets.failure_artifacts import (
    build_failure_artifacts,
    write_failure_artifacts,
)
from retrieval_agent.assets.manifest import build_manifest, compute_status
from retrieval_agent.assets.models import AssetGap, ExpectedInventory, ResearchAsset


def _asset(**kw):
    kw.setdefault("asset_id", "a")
    kw.setdefault("parent_article_id", "art")
    return ResearchAsset(**kw)


def test_status_complete():
    ei = build_expected_inventory([Contribution("jats", labels={"tables1"})])
    assets = [_asset(label="Table S1", url="https://x/t1.xlsx", validated=True)]
    assert compute_status(assets, [], ei, None) == "complete"


def test_status_partial_on_missing_label():
    ei = ExpectedInventory(expected_labels={"tables1", "tables2"})
    assets = [_asset(label="Table S1", url="https://x", validated=True)]
    gaps = [AssetGap(missing_label="tables2", severity="high")]
    assert compute_status(assets, gaps, ei, None) == "partial"


def test_status_needs_review_on_validation_failure():
    assets = [_asset(label="Table S1", url="https://x", validated=False,
                     failure_reason="login_or_paywall")]
    assert compute_status(assets, [], ExpectedInventory(), None) == "needs_manual_review"


def test_status_failed_when_no_assets():
    assert compute_status([], [], ExpectedInventory(), None) == "failed"


def test_status_needs_review_on_screen_warning():
    assets = [_asset(label="Table S1", url="https://x", validated=True)]
    sc = {"warnings": ["pooled_crispr paper appears to be missing: sgRNA library table"]}
    assert compute_status(assets, [], ExpectedInventory(expected_labels={"tables1"}), sc) == "partial"


def test_build_manifest_collects_warnings():
    assets = [_asset(label="Data S1", url="https://ega", access_status="controlled_access")]
    m = build_manifest(article_id="art", doi="10.1/x", assets=assets,
                       screen_check={"warnings": ["w1"]})
    assert "w1" in m.warnings
    assert any("controlled_access" in w for w in m.warnings)
    # _label_sources bookkeeping never leaks into output.
    assert all("_label_sources" not in e for e in m.expected_inventory.evidence_sources)


def test_failure_artifacts_from_gaps_and_validation(tmp_path):
    assets = [_asset(label="Table S1", url="https://x/mmc1.xlsx", validated=False,
                     failure_reason="login_or_paywall")]
    m = build_manifest(article_id="art", doi="10.1016/x", assets=assets,
                       gaps=[AssetGap(missing_label="tables2", severity="high",
                                      evidence_source="jats", detail="missing S2")])
    arts = build_failure_artifacts(m, publisher="elsevier",
                                   candidate_links=["https://x/mmc1.xlsx"])
    assert any(a.missing_label == "tables2" for a in arts)
    assert any(a.failure_reason == "login_or_paywall" for a in arts)
    paths = write_failure_artifacts(arts, tmp_path, "art")
    assert paths and paths[0].exists()
    loaded = yaml.safe_load(paths[0].read_text())
    assert loaded["doi"] == "10.1016/x"
    assert loaded["publisher"] == "elsevier"
