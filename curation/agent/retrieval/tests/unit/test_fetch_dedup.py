"""Pre-fetch logical dedup: group mirror artifacts, fetch the preferred source once."""

from __future__ import annotations

from types import SimpleNamespace

from retrieval_agent import orchestrator as o
from retrieval_agent.models import ArtifactRecord, FetchedFile


def _art(aid, kind, url, **kw):
    return ArtifactRecord(artifact_id=aid, study_id="s1", kind=kind, url=url,
                          source_adapter="publisher", **kw)


# -- logical key + preference --------------------------------------------------------
def test_logical_key_groups_pdfs_and_filenames():
    assert o._logical_key(_art("a", "pdf", "https://nature.com/x.pdf")) == "manuscript_pdf"
    assert o._logical_key(_art("b", "pdf", "https://europepmc.org/articles/PMC1?pdf=render")) == "manuscript_pdf"
    k = o._logical_key(_art("c", "supplement", "https://h/path/Table_S1.xlsx"))
    assert k and k.startswith("file:")
    # No extension -> key by canonical URL, not filename.
    k2 = o._logical_key(_art("d", "supplement", "https://h/download?id=99"))
    assert k2 and k2.startswith("url:")


def test_fetch_pref_default_orders_open_first_render_last():
    pmc = _art("p", "pdf", "https://x/pmc.pdf", access_hint="pmc_oa")
    pub = _art("q", "pdf", "https://nature.com/x.pdf")
    render = _art("r", "pdf", "https://europepmc.org/articles/PMC1?pdf=render")
    assert o._fetch_pref(pmc) < o._fetch_pref(pub) < o._fetch_pref(render)


def test_fetch_pref_config_tokens_win():
    prefs = {"manuscript_pdf": ["nature.com", "pmc_oa"]}
    nature = _art("n", "pdf", "https://nature.com/x.pdf")
    pmc = _art("p", "pdf", "https://x/y.pdf", access_hint="pmc_oa")
    assert o._fetch_pref(nature, prefs) < o._fetch_pref(pmc, prefs)   # config flips the default


def test_group_for_fetch_collapses_mirrors_and_orders():
    arts = [
        _art("render", "pdf", "https://europepmc.org/articles/PMC1?pdf=render"),
        _art("pub", "pdf", "https://nature.com/x.pdf"),
        _art("pmc", "pdf", "https://x/pmc.pdf", access_hint="pmc_oa"),
        _art("supp", "supplement", "https://h/Table_S1.xlsx"),
        _art("land", "landing_page", "https://doi.org/10.x"),  # not fetchable -> passthrough
    ]
    groups = o._group_for_fetch(arts)
    by_key = {k: g for k, g in groups if k}
    # The three PDFs collapse into one manuscript group, preferred-source first.
    assert [a.artifact_id for a in by_key["manuscript_pdf"]] == ["pmc", "pub", "render"]
    assert any(k and k.startswith("file:") for k, _ in groups)
    # Non-fetchable artifact passes through as its own singleton.
    assert any(g[0].artifact_id == "land" for k, g in groups if k is None)


# -- best-source-first fetch (fake fetcher, no network) ------------------------------
class _FakeFetcher:
    def __init__(self, http, events, raw):
        self.calls: list = []

    def fetch(self, art, study_id):
        self.calls.append(art.artifact_id)
        return FetchedFile(artifact_id=art.artifact_id, fetch_status="fetched",
                           sha256="sha_" + art.artifact_id, file_id="f", local_path="/x",
                           requested_url=art.url, file_size=1)


def _fake_orch(tmp_path):
    return SimpleNamespace(
        cfg=SimpleNamespace(extraction={"fetch": {"dedup": True}, "archives": {}},
                            outputs_dir=tmp_path),
        log=SimpleNamespace(info=lambda *a, **k: None),
        _dedup_by_checksum=o.Orchestrator._dedup_by_checksum,
        _unpack=lambda *a, **k: ([], []),
    )


def test_fetch_all_fetches_manuscript_once(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "Fetcher", _FakeFetcher)
    arts = [
        _art("render", "pdf", "https://europepmc.org/articles/PMC1?pdf=render"),
        _art("pub", "pdf", "https://nature.com/x.pdf"),
        _art("pmc", "pdf", "https://x/pmc.pdf", access_hint="pmc_oa"),
    ]
    study = SimpleNamespace(study_id="s1")
    events = SimpleNamespace(log=lambda **k: None)
    opts = SimpleNamespace(unpack_archives=False, max_fetch_files=None)

    files, _children = o.Orchestrator._fetch_all(_fake_orch(tmp_path), study, arts,
                                                 http=None, events=events, opts=opts)
    by_id = {f.artifact_id: f for f in files}
    assert by_id["pmc"].fetch_status == "fetched"            # preferred source fetched
    assert by_id["pub"].fetch_status == "deduplicated"
    assert by_id["render"].fetch_status == "deduplicated"
    assert "mirror of pmc" in (by_id["pub"].failure_reason or "")


def test_dedup_by_checksum_collapses_identical_bytes():
    files = [
        FetchedFile(artifact_id="a", fetch_status="fetched", sha256="SAME", local_path="/a"),
        FetchedFile(artifact_id="b", fetch_status="fetched", sha256="SAME", local_path="/b"),
        FetchedFile(artifact_id="c", fetch_status="fetched", sha256="OTHER", local_path="/c"),
    ]
    o.Orchestrator._dedup_by_checksum(files, SimpleNamespace(log=lambda **k: None),
                                      SimpleNamespace(study_id="s1"))
    assert files[0].fetch_status == "fetched"
    assert files[1].fetch_status == "deduplicated" and "identical bytes as a" in files[1].failure_reason
    assert files[2].fetch_status == "fetched"
