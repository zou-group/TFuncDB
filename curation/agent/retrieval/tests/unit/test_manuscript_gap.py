"""The manuscript-presence check: a missing full text is always flagged (the gap blind spot)."""

from __future__ import annotations

from retrieval_agent.assets.completeness import manuscript_gap, manuscript_present
from retrieval_agent.assets.models import ResearchAsset


def _a(**kw):
    kw.setdefault("asset_id", "x")
    kw.setdefault("parent_article_id", "article_1")
    return ResearchAsset(**kw)


def test_validated_pdf_counts_as_manuscript():
    assets = [_a(asset_type="article", file_type="pdf", local_path="/raw/x.pdf", validated=True)]
    assert manuscript_present(assets)
    assert manuscript_gap(assets) is None


def test_validated_jats_xml_counts():
    assets = [_a(asset_type="article", file_type="xml", local_path="/raw/x.xml", validated=True)]
    assert manuscript_present(assets)


def test_supplements_without_manuscript_still_flags_gap():
    # The exact blind spot: a run can look complete on supplements yet have no full text.
    assets = [
        _a(asset_type="supplement", file_type="xlsx", local_path="/raw/s1.xlsx", validated=True),
        _a(asset_type="processed_data_repo", accession="zenodo.1", url="https://zenodo/1"),
    ]
    assert not manuscript_present(assets)
    g = manuscript_gap(assets)
    assert g is not None and g.severity == "high" and g.missing_asset_type == "article"


def test_unfetched_or_html_pointer_does_not_count():
    assets = [
        _a(asset_type="article", file_type="html", url="https://pmc/page"),   # page, no local file
        _a(asset_type="article", file_type="pdf", url="https://pub/pdf", validated=False),  # gated
    ]
    assert not manuscript_present(assets)
    assert manuscript_gap(assets) is not None
