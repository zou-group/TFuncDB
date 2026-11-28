from discovery_agent.normalization import (
    is_preprint_doi,
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_year,
    title_key,
)


def test_normalize_doi_strips_prefixes():
    assert normalize_doi("https://doi.org/10.1016/J.CELL.2018.10.024") == "10.1016/j.cell.2018.10.024"
    assert normalize_doi("doi:10.1101/2020.01.01") == "10.1101/2020.01.01"
    assert normalize_doi(None) is None


def test_normalize_pmid_and_pmcid():
    assert normalize_pmid("PMID: 30449619") == "30449619"
    assert normalize_pmid(30449619) == "30449619"
    assert normalize_pmcid("pmc PMC123456") == "PMC123456"


def test_normalize_year_extracts_four_digits():
    assert normalize_year("2018 Nov") == 2018
    assert normalize_year(None) is None


def test_title_key_is_loose():
    assert title_key("CRISPR Screen, in T-cells!") == title_key("crispr screen in t cells")


def test_is_preprint_doi():
    assert is_preprint_doi("10.1101/2020.01.01.123456")
    assert not is_preprint_doi("10.1016/j.cell.2018.10.024")
