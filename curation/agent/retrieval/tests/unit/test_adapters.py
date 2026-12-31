"""Adapter unit tests with a fake HTTP layer (no live network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from retrieval_agent.adapters.geo import GEOAdapter
from retrieval_agent.adapters.publisher import PublisherAdapter
from retrieval_agent.adapters.pubmed_central import PubMedCentralAdapter
from retrieval_agent.adapters.sra import SRAAdapter
from retrieval_agent.models import CanonicalStudyRecord


class FakeLog:
    def log(self, **kw):
        pass


class FakeHttp:
    """Stand-in for HttpClient returning canned text/json."""

    def __init__(self, text=None, json=None):
        self._text = text
        self._json = json

    def get_text(self, url, *, params=None, namespace="http", use_cache=True):
        return self._text, False

    def get_json(self, url, *, params=None, namespace="http", use_cache=True):
        return self._json, False


def _study(**kw):
    return CanonicalStudyRecord(study_id="study_x", best_canonical_identifier="x", **kw)


# -- GEO -------------------------------------------------------------------------------
def test_geo_series_stub():
    assert GEOAdapter._series_stub("GSE119450") == "GSE119nnn"
    assert GEOAdapter._series_stub("GSE1") == "GSEnnn"


def test_geo_enumerates_record_and_raw_archive(cfg):
    adapter = GEOAdapter("geo", cfg, FakeHttp(), FakeLog())
    study = _study(accessions=["GSE119450"])
    assert adapter.applies(study)
    arts = adapter.enumerate(study)
    urls = [a.url for a in arts]
    assert any("acc=GSE119450" in u for u in urls)
    assert any(u.endswith("GSE119nnn/GSE119450/suppl/GSE119450_RAW.tar") for u in urls)
    raw = next(a for a in arts if a.kind == "repository_file")
    assert raw.access_hint == "geo_open"


def test_geo_not_applicable_without_geo_accession(cfg):
    adapter = GEOAdapter("geo", cfg, FakeHttp(), FakeLog())
    assert not adapter.applies(_study(accessions=["PRJNA123456"]))


# -- SRA -------------------------------------------------------------------------------
def test_sra_enumerates_accession_links(cfg):
    adapter = SRAAdapter("sra", cfg, FakeHttp(), FakeLog())
    study = _study(accessions=["PRJNA123456", "SRR1234567"])
    assert adapter.applies(study)
    arts = adapter.enumerate(study)
    assert all(a.kind == "accession_link" for a in arts)
    assert all(a.access_hint == "sra_metadata" for a in arts)
    assert {a.label.split()[0] for a in arts} == {"BIOPROJECT", "SRA"}


# -- PubMed Central --------------------------------------------------------------------
def test_pmc_parses_oa_links_and_license(cfg, fixtures_dir):
    oa_xml = (fixtures_dir / "pmc_oa.xml").read_text()
    adapter = PubMedCentralAdapter("pubmed_central", cfg, FakeHttp(text=oa_xml), FakeLog())
    study = _study(pmcid="PMC6289223")
    assert adapter.applies(study)
    arts = adapter.enumerate(study)
    kinds = {a.kind for a in arts}
    assert {"article", "archive_bundle", "pdf"} <= kinds
    pdf = next(a for a in arts if a.kind == "pdf" and "oa_pdf" in (a.url or ""))
    # ftp:// link from the OA service normalizes to the https mirror.
    assert pdf.normalized_url.startswith("https://ftp.ncbi.nlm.nih.gov")
    assert pdf.license_name_hint == "CC BY"


def test_pmc_handles_oa_error_gracefully(cfg):
    err_xml = '<OA><error code="idDoesNotExist">bad</error></OA>'
    adapter = PubMedCentralAdapter("pubmed_central", cfg, FakeHttp(text=err_xml), FakeLog())
    arts = adapter.enumerate(_study(pmcid="PMC999"))
    # Still emits the Europe PMC full-text + supplementary artifacts, just no OA package.
    assert {a.kind for a in arts} == {"article", "archive_bundle"}


def test_pmc_not_applicable_without_pmcid(cfg):
    adapter = PubMedCentralAdapter("pubmed_central", cfg, FakeHttp(), FakeLog())
    assert not adapter.applies(_study(doi="10.1/x"))


# -- Publisher -------------------------------------------------------------------------
def test_publisher_parses_crossref(cfg):
    message = {
        "message": {
            "resource": {"primary": {"URL": "https://www.cell.com/article/abc"}},
            "link": [{"URL": "https://www.cell.com/abc.pdf", "content-type": "application/pdf"}],
            "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
        }
    }
    adapter = PublisherAdapter("publisher", cfg, FakeHttp(json=message), FakeLog())
    study = _study(doi="10.1016/j.cell.2018.10.024",
                   landing_page_url="https://doi.org/10.1016/j.cell.2018.10.024")
    arts = adapter.enumerate(study)
    pdfs = [a for a in arts if a.kind == "pdf"]
    assert pdfs and pdfs[0].license_name_hint == "CC-BY-4.0"
    assert any(a.kind == "landing_page" for a in arts)
