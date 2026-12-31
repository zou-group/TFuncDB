"""Study-resolution unit test with a namespace-dispatching fake HTTP client (no network)."""

from __future__ import annotations

from retrieval_agent.models import RetrievalRequest
from retrieval_agent.study_resolution import StudyResolver


class FakeLog:
    def log(self, **kw):
        pass


class FakeHttp:
    """Returns canned JSON keyed by the cache namespace the resolver passes."""

    def __init__(self, by_namespace):
        self.by_namespace = by_namespace

    def get_json(self, url, *, params=None, namespace="http", use_cache=True):
        return self.by_namespace.get(namespace), False

    def get_text(self, url, *, params=None, namespace="http", use_cache=True):
        return None, False


IDCONV = {"status": "ok", "records": [
    {"doi": "10.1016/j.cell.2018.10.024", "pmid": "30449619", "pmcid": "PMC6289223"}
]}

EPMC = {"resultList": {"result": [{
    "title": "Genome-wide CRISPR Screens in Primary Human T Cells",
    "pmid": "30449619", "pmcid": "PMC6289223", "doi": "10.1016/j.cell.2018.10.024",
    "pubYear": "2018", "journalInfo": {"journal": {"title": "Cell"}},
    "authorString": "Shifrut E, Carnevale J, Marson A.", "isOpenAccess": "Y",
    "fullTextUrlList": {"fullTextUrl": [
        {"documentStyle": "pdf", "url": "https://europepmc.org/articles/PMC6289223?pdf=render"},
        {"documentStyle": "html", "url": "https://europepmc.org/articles/PMC6289223"},
    ]},
    "dbCrossReferenceList": {"dbCrossReference": [
        {"dbName": "GEO", "dbCrossReferenceInfo": [{"info1": "GSE119450"}]},
    ]},
}]}}


def test_resolve_doi_builds_identity_graph(cfg):
    http = FakeHttp({"idconv": IDCONV, "europe_pmc": EPMC})
    resolver = StudyResolver(cfg, http, FakeLog())
    request = RetrievalRequest(request_id="req_1", input_type="doi",
                               input_value="10.1016/j.cell.2018.10.024")
    study = resolver.resolve(request)

    assert study.doi == "10.1016/j.cell.2018.10.024"
    assert study.pmid == "30449619"
    assert study.pmcid == "PMC6289223"
    assert study.identifier_sources["pmcid"] == "ncbi_idconv"
    assert study.year == 2018
    assert study.journal == "Cell"
    assert study.is_open_access is True
    assert study.pdf_url and "pdf=render" in study.pdf_url
    assert "GSE119450" in study.accessions
    # Deterministic study_id derived from the DOI.
    assert study.study_id.startswith("study_")


def test_resolve_is_deterministic(cfg):
    http = FakeHttp({"idconv": IDCONV, "europe_pmc": EPMC})
    req = RetrievalRequest(request_id="r", input_type="doi", input_value="10.1016/j.cell.2018.10.024")
    a = StudyResolver(cfg, http, FakeLog()).resolve(req)
    b = StudyResolver(cfg, http, FakeLog()).resolve(req)
    assert a.study_id == b.study_id


def test_resolve_without_network_still_yields_study(cfg):
    """With no resolver responses, a DOI seed still produces a usable canonical record."""
    http = FakeHttp({})
    req = RetrievalRequest(request_id="r", input_type="doi", input_value="10.1016/j.cell.2018.10.024")
    study = StudyResolver(cfg, http, FakeLog()).resolve(req)
    assert study.doi == "10.1016/j.cell.2018.10.024"
    assert study.landing_page_url == "https://doi.org/10.1016/j.cell.2018.10.024"
    assert study.study_id.startswith("study_")
