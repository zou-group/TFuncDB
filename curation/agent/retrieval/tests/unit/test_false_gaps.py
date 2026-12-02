"""False gaps on a complete Nature retrieval (Carnevale 2022, e2e test 2026-12-01).

Three causes, each fixed and pinned here:
  1. "Supplementary Table 1 (download XLSX)" normalised to "tables1d" (the "d" of "download" read as
     a panel letter), so the downloaded tables never matched the paper's "Supplementary Table 1".
  2. Every panel mention ("Extended Data Fig. 1a") was expected as its own file.
  3. Extended Data figures are printed in the article PDF and never offered as separate files.
Plus the status: PMC mirror copies blocked by a captcha (each already fetched from the publisher)
and Europe PMC's broken supplement archive forced ``needs_manual_review``.
"""
from __future__ import annotations

from retrieval_agent.assets.completeness import (
    Contribution,
    build_expected_inventory,
    compute_gaps,
    embedded_figure_labels,
    extract_label_mentions,
)
from retrieval_agent.assets.harvest import _classify_file_url
from retrieval_agent.assets.manifest import build_manifest
from retrieval_agent.assets.models import AssetEvidence, ResearchAsset
from retrieval_agent.assets.normalize import normalize_label, parent_label


def _asset(i, **kw):
    return ResearchAsset(asset_id=f"a{i}", parent_article_id="art", **kw)


def test_download_link_text_is_not_a_panel_letter():
    assert normalize_label("Supplementary Table 1 (download XLSX )") == "tables1"
    assert normalize_label("Supplementary Figure 1 (download PDF )") == "figs1"
    assert normalize_label("Source Data Extended Data Fig. 10 (download XLSX )") == "sourcedataextdatafigs10"
    assert normalize_label("Figure S3a") == "figs3a"
    assert normalize_label("Extended Data Fig. 1a") == "extdatafigs1a"


def test_main_figure_is_not_supplementary_figure():
    # Same label means dedup merges the two files.
    assert normalize_label("Figure 1") == "fig1"
    assert normalize_label("Supplementary Figure 1") == "figs1"
    assert normalize_label("Figure S1") == "figs1"


def test_panel_mentions_collapse_to_the_figure():
    text = "(Extended Data Fig. 1a, c) and (Extended Data Fig. 10k); Supplementary Fig. 2b."
    assert extract_label_mentions(text) == {"extdatafigs1", "extdatafigs10", "figs2"}
    assert parent_label("extdatafigs10k") == "extdatafigs10"
    assert parent_label("tables1") is None


def test_captions_mark_figures_embedded():
    text = ("Body cites Extended Data Fig. 2a here.\n"
            "Extended Data Fig. 1 | Multiple genome-wide screens.\n"
            "## Extended Data Fig. 10 | RASA2 ablation boosts CAR-T.\n"
            "Supplementary Figure 3. Gating.\nFigure S4: Controls.\n")
    assert embedded_figure_labels(text) == {"extdatafigs1", "extdatafigs10", "figs3", "figs4"}


def test_complete_nature_retrieval_has_no_gaps():
    ei = build_expected_inventory([
        Contribution("pdf_text", labels={"extdatafigs1", "extdatafigs2", "tables1"}),
        Contribution("landing_harvest", labels={"tables1", "sourcedataextdatafigs1"}),
    ])
    assets = [
        _asset(1, label="Supplementary Table 1 (download XLSX )", validated=True, local_path="t1"),
        _asset(2, label="Source Data Extended Data Fig. 1 (download XLSX )", validated=True,
               local_path="s1"),
    ]
    assert {g.missing_label for g in compute_gaps(ei, assets)} == {"extdatafigs1", "extdatafigs2"}
    assert compute_gaps(ei, assets, embedded_labels={"extdatafigs1", "extdatafigs2"}) == []
    # A panel label from another source is covered by its figure.
    ei2 = build_expected_inventory([Contribution("caption", labels={"extdatafigs3b"})])
    assert compute_gaps(ei2, [], embedded_labels={"extdatafigs3"}) == []


def test_support_link_is_not_a_supplement():
    assert _classify_file_url("https://support.nature.com/support/home", "Contact us") is None
    assert _classify_file_url("https://x.org/suppl/data.xlsx", "Supplementary Data 1") is not None


def _ok(i, url):
    return _asset(i, asset_type="supplement", url=url, validated=True, local_path=f"f{i}")


def test_redundant_failures_do_not_force_review():
    pub = "https://static-content.springer.com/esm/art/MediaObjects/41586_2022_5126_MOESM6_ESM.xlsx"
    pmc = "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9433322/41586_2022_5126_MOESM6_ESM.xlsx"
    bundle = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9433322/supplementaryFiles"
    article = _asset(0, asset_type="article", url="https://x/a.pdf", validated=True, local_path="a")
    assets = [article, _ok(1, pub),
              _asset(2, asset_type="supplement", url=pmc, validated=False, failure_reason="captcha"),
              _asset(3, asset_type="supplement", url=bundle, validated=False,
                     failure_reason="zip_not_parseable",
                     evidence=[AssetEvidence(source="pmc_oa", detail="archive_bundle via pubmed_central")])]
    m = build_manifest(article_id="art", assets=assets)
    assert m.status != "needs_manual_review"
    assert any("ignored for status" in w for w in m.warnings)
    # A failure with no retrieved copy still needs a person.
    lone = _asset(4, asset_type="supplement", url="https://x/other.xlsx", validated=False)
    assert build_manifest(article_id="art", assets=assets + [lone]).status == "needs_manual_review"
