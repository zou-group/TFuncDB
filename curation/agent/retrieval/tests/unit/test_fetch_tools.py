"""Agent-native fetch tools: the validator is ground truth (gated HTML never becomes an asset)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from retrieval_agent.assets.llm.tools import (
    FetchTools,
    RECOVERED_FILENAME,
    load_recovered,
    persist_recovered,
    tool_schemas,
)


class _FakeHttp:
    def __init__(self, files, json_map=None):
        self.files = files  # url -> bytes (None = 404); url+"#text" -> text for get_text
        self.json_map = json_map or {}
        self.last_headers = None

    def head(self, url):
        return {"status": 200, "content_type": "application/pdf", "content_length": 10,
                "resolved_url": url, "error": None}

    def download(self, url, dest, headers=None):
        self.last_headers = headers
        b = self.files.get(url)
        if b is None:
            return {"ok": False, "failure_reason": "http_404", "http_status": 404}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b)
        return {"ok": True, "local_path": str(dest), "file_size": len(b),
                "sha256": hashlib.sha256(b).hexdigest(), "http_status": 200,
                "mime_type": "application/pdf"}

    def get_text(self, url, *, namespace="http", **kw):
        return self.files.get(url + "#text"), False

    def get_json(self, url, *, namespace="http", **kw):
        return self.json_map.get(url), False


def _study():
    return SimpleNamespace(study_id="study_1")


_PDF = b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
_GATED = b"<!doctype html><html><head><title>Sign in</title></head><body>Please log in</body></html>"


def test_schemas_are_well_formed():
    names = {t["name"] for t in tool_schemas()}
    assert names == {"head_url", "fetch_file", "query_pmc_oa_package", "harvest_landing_page",
                     "read_source", "mine_accessions_in_text", "query_repo_api"}
    for t in tool_schemas():
        assert t["input_schema"]["type"] == "object" and t["description"]
    # run_python is gated: absent by default, present only when code-exec is allowed.
    assert "run_python" not in names
    assert "run_python" in {t["name"] for t in tool_schemas(allow_code_exec=True)}


def test_read_source_strips_markup():
    url = "https://x/landing"
    ft = FetchTools(_FakeHttp({url + "#text": "<html><body><h1>Hi</h1><p>Deposited in GEO.</p></body></html>"}),
                    _study(), Path("/tmp"))
    out = ft.dispatch("read_source", {"url": url})
    assert "Deposited in GEO." in out["text"] and "<" not in out["text"]


def test_mine_accessions_in_text_finds_repos():
    ft = FetchTools(_FakeHttp({}), _study(), Path("/tmp"))
    out = ft.dispatch("mine_accessions_in_text",
                      {"text": "Data are in GEO under GSE123456 and ENA PRJEB12345."})
    accs = {a["accession"] for a in out["accessions"]}
    assert "GSE123456" in accs and "PRJEB12345" in accs


def test_there_is_no_tool_for_retrying_a_gated_url_as_a_browser(tmp_path):
    """A gated route is a gap to record, not something to get around with other headers."""
    ft = FetchTools(_FakeHttp({}), _study(), tmp_path)
    assert "fetch_with_strategy" not in {t["name"] for t in tool_schemas(allow_code_exec=True)}
    assert not hasattr(ft, "_t_fetch_with_strategy")


def test_query_repo_api_zenodo_lists_files():
    api = "https://zenodo.org/api/records/7062819"
    http = _FakeHttp({}, json_map={api: {"files": [
        {"key": "code.zip", "size": 100, "links": {"self": "https://zenodo.org/x/code.zip"}}]}})
    ft = FetchTools(http, _study(), Path("/tmp"))
    out = ft.dispatch("query_repo_api", {"repo": "zenodo", "id": "7062819"})
    assert out["files"] and out["files"][0]["url"].endswith("code.zip")


def test_query_repo_api_geo_returns_pointer_urls():
    ft = FetchTools(_FakeHttp({}), _study(), Path("/tmp"))
    out = ft.dispatch("query_repo_api", {"repo": "geo", "id": "GSE123456"})
    assert any("GSE123nnn/GSE123456/suppl" in u for u in out["urls"])


def test_run_python_gated_off_by_default():
    ft = FetchTools(_FakeHttp({}), _study(), Path("/tmp"), allow_code_exec=False)
    out = ft.dispatch("run_python", {"code": "print(1)"})
    assert "disabled" in out["error"]


def test_fetch_valid_pdf_becomes_asset(tmp_path):
    url = "https://x/manuscript.pdf"
    ft = FetchTools(_FakeHttp({url: _PDF}), _study(), tmp_path)
    out = ft.dispatch("fetch_file", {"url": url, "expected_kind": "manuscript_pdf"})
    assert out["fetched"] and out["validated"]
    assert len(ft.collected) == 1
    a = ft.collected[0]
    assert a.asset_type == "article" and a.validated is True and a.local_path and a.checksum


def test_gated_html_is_rejected_not_collected(tmp_path):
    url = "https://publisher/doi/pdf/x"
    ft = FetchTools(_FakeHttp({url: _GATED}), _study(), tmp_path)
    out = ft.dispatch("fetch_file", {"url": url, "expected_kind": "manuscript_pdf"})
    assert out["fetched"] is True and out["validated"] is False
    assert out["access_status"] in ("requires_institution", "requires_authorization")
    assert ft.collected == []   # the validator kept it out of the inventory


def test_fetch_404_reported(tmp_path):
    ft = FetchTools(_FakeHttp({}), _study(), tmp_path)
    out = ft.dispatch("fetch_file", {"url": "https://x/missing.pdf", "expected_kind": "supplement"})
    assert out["fetched"] is False and out["reason"] == "http_404"
    assert ft.collected == []


def test_unknown_tool_is_data_not_exception(tmp_path):
    ft = FetchTools(_FakeHttp({}), _study(), tmp_path)
    assert "error" in ft.dispatch("nope", {})
    assert ft.calls and ft.calls[-1]["tool"] == "nope"


def test_recovered_roundtrip_readopts_validated_file(tmp_path):
    # A planner fetch, persisted, is re-adopted deterministically on a later run (no LLM needed).
    url = "https://x/manuscript.pdf"
    ft = FetchTools(_FakeHttp({url: _PDF}), _study(), tmp_path)
    ft.dispatch("fetch_file", {"url": url, "expected_kind": "manuscript_pdf"})
    persist_recovered(tmp_path, "study_1", ft.collected)
    assert (tmp_path / "study_1" / RECOVERED_FILENAME).exists()

    reloaded = load_recovered(tmp_path, "study_1")
    assert len(reloaded) == 1
    a = reloaded[0]
    assert a.asset_type == "article" and a.validated is True
    assert a.local_path and a.checksum and a.source == "llm"
    assert any(e.detail == "planner:replay" for e in a.evidence)


def test_recovered_drops_stale_or_missing_file(tmp_path):
    url = "https://x/manuscript.pdf"
    ft = FetchTools(_FakeHttp({url: _PDF}), _study(), tmp_path)
    ft.dispatch("fetch_file", {"url": url, "expected_kind": "manuscript_pdf"})
    persist_recovered(tmp_path, "study_1", ft.collected)
    # The downloaded file disappears (e.g. scratch purge) -> the record is silently dropped.
    Path(ft.collected[0].local_path).unlink()
    assert load_recovered(tmp_path, "study_1") == []


def test_recovered_noop_when_no_sidecar(tmp_path):
    assert load_recovered(tmp_path, "study_1") == []
    persist_recovered(tmp_path, "study_1", [])  # nothing to persist -> no file written
    assert not (tmp_path / "study_1" / RECOVERED_FILENAME).exists()


def test_oa_service_parsed(tmp_path):
    pmcid = "PMC9939256"
    oa_url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}"
    xml = ('<OA><records><record id="PMC9939256"><link format="tgz" '
           'href="ftp://ftp.ncbi.nlm.nih.gov/pub/pmc/oa_package/7a/cb/PMC9939256.tar.gz" />'
           '</record></records></OA>')
    ft = FetchTools(_FakeHttp({oa_url + "#text": xml}), _study(), tmp_path)
    out = ft.dispatch("query_pmc_oa_package", {"pmcid": pmcid})
    assert out.get("format") == "tgz" and out.get("href", "").startswith("ftp://")
