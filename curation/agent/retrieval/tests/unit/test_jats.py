"""Tests for JATSAssetParser."""

from __future__ import annotations

from retrieval_agent.assets.jats import JATSAssetParser


def _parse(fixtures_dir):
    xml = (fixtures_dir / "jats_sample.xml").read_text()
    return JATSAssetParser().parse(xml, article_id="article_1",
                                   base_url="https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1/")


def test_extracts_supplementary_material_files(fixtures_dir):
    res = _parse(fixtures_dir)
    labels = {a.label for a in res.assets if a.source == "jats" and a.label in ("Table S1", "Data S1")}
    assert {"Table S1", "Data S1"} <= labels
    s1 = next(a for a in res.assets if a.label == "Table S1")
    # Relative href resolved against base_url.
    assert s1.url.endswith("/PMC1/mmc1.xlsx")
    assert s1.file_type == "xlsx"
    assert s1.asset_type == "supplement"
    assert s1.evidence[0].locator.endswith("supplementary-material[1]")


def test_source_data_classification(fixtures_dir):
    res = _parse(fixtures_dir)
    d1 = next(a for a in res.assets if a.label == "Data S1")
    assert d1.asset_type == "source_data"
    assert d1.url.endswith("mmc2.pdf")


def test_extracts_sections(fixtures_dir):
    res = _parse(fixtures_dir)
    assert "data_availability" in res.sections
    assert "GSE119450" in res.sections["data_availability"]
    assert "star_methods" in res.sections
    assert "key_resources" in res.sections


def test_ext_link_and_related_object_classified(fixtures_dir):
    res = _parse(fixtures_dir)
    # The related-object zenodo DOI becomes a processed_data_repo asset.
    zen = next((a for a in res.assets if a.accession and "zenodo" in a.accession), None)
    assert zen is not None
    assert zen.asset_type == "processed_data_repo"
    assert zen.source == "jats"


def test_supplement_labels_collected(fixtures_dir):
    res = _parse(fixtures_dir)
    assert "Table S1" in res.supplement_labels
    assert "Data S1" in res.supplement_labels


def test_empty_or_malformed_xml_is_safe():
    p = JATSAssetParser()
    assert p.parse("", "a").assets == []
    assert p.parse("<not-closed>", "a").assets == []
