"""Elsevier CDN supplement probing (issue #2), with a fake HEAD layer (no network)."""

from __future__ import annotations

from retrieval_agent.adapters.publisher import PublisherAdapter
from retrieval_agent.models import CanonicalStudyRecord


class FakeLog:
    def log(self, **kw):
        pass


class FakeHttp:
    """HEAD returns 200 for a fixed set of mmc URLs, 404 otherwise."""

    def __init__(self, present):
        self.present = set(present)

    def head(self, url):
        if url in self.present:
            return {"status": 200, "content_length": 1234, "content_type": "application/octet-stream"}
        return {"status": 404, "content_length": None, "content_type": None}

    def get_json(self, url, *, params=None, namespace="http", use_cache=True):
        return None, False


def _study(**kw):
    return CanonicalStudyRecord(study_id="study_x", best_canonical_identifier="x", **kw)


CDN = "https://ars.els-cdn.com/content/image/1-s2.0-"


def test_pii_extracted_and_supplements_probed(cfg):
    pii = "S0092867418313333"
    present = [f"{CDN}{pii}-mmc1.xlsx", f"{CDN}{pii}-mmc2.xlsx", f"{CDN}{pii}-mmc3.pdf"]
    http = FakeHttp(present)
    adapter = PublisherAdapter("publisher", cfg, http, FakeLog())
    study = _study(doi="10.1016/j.cell.2018.10.024",
                   landing_page_url=f"https://linkinghub.elsevier.com/retrieve/pii/{pii}")
    arts = adapter.enumerate(study)
    supp_urls = [a.url for a in arts if a.discovered_via == "elsevier_cdn"]
    assert f"{CDN}{pii}-mmc1.xlsx" in supp_urls
    assert f"{CDN}{pii}-mmc3.pdf" in supp_urls
    # xlsx -> source_data, pdf -> supplement
    kinds = {a.url: a.kind for a in arts if a.discovered_via == "elsevier_cdn"}
    assert kinds[f"{CDN}{pii}-mmc1.xlsx"] == "source_data"
    assert kinds[f"{CDN}{pii}-mmc3.pdf"] == "supplement"
    # All marked openly downloadable via the publisher_open hint.
    assert all(a.access_hint == "publisher_open" for a in arts if a.discovered_via == "elsevier_cdn")


def test_stops_after_consecutive_misses(cfg):
    # Only mmc1 present, then a gap -> probing stops, exactly one supplement.
    pii = "S0000000000000001"
    http = FakeHttp([f"{CDN}{pii}-mmc1.xlsx"])
    adapter = PublisherAdapter("publisher", cfg, http, FakeLog())
    study = _study(doi="10.1016/x", landing_page_url=f"https://www.sciencedirect.com/science/article/pii/{pii}")
    arts = adapter.enumerate(study)
    supp = [a for a in arts if a.discovered_via == "elsevier_cdn"]
    assert len(supp) == 1


def test_non_elsevier_doi_skips_cdn(cfg):
    http = FakeHttp([])
    adapter = PublisherAdapter("publisher", cfg, http, FakeLog())
    study = _study(doi="10.1038/s41586-020-0000-0")  # Springer Nature, not Elsevier
    arts = adapter.enumerate(study)
    assert not [a for a in arts if a.discovered_via == "elsevier_cdn"]
