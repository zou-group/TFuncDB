"""Planner loop: drives self-validating tools to recover the manuscript (stubbed model + HTTP)."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

from retrieval_agent.assets.completeness import manuscript_gap
from retrieval_agent.assets.llm.planner import run_planner


class _FakeHttp:
    def __init__(self, files):
        self.files = files

    def head(self, url):
        return {"status": 200, "content_type": "application/xml", "content_length": 100,
                "resolved_url": url, "error": None}

    def download(self, url, dest):
        b = self.files.get(url)
        if b is None:
            return {"ok": False, "failure_reason": "http_404", "http_status": 404}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b)
        return {"ok": True, "local_path": str(dest), "file_size": len(b),
                "sha256": hashlib.sha256(b).hexdigest(), "http_status": 200,
                "mime_type": "application/xml"}

    def get_text(self, url, *, namespace="http", **kw):
        return self.files.get(url + "#text"), False


def _tool_use(name, tid, inp):
    return SimpleNamespace(type="tool_use", name=name, id=tid, input=inp)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def _resp(stop, blocks):
    return SimpleNamespace(content=blocks, stop_reason=stop, usage=None)


class _FakeClient:
    def __init__(self, responses, *, available=True):
        self.available = available
        self.stages = ["planner"]
        self.model = "claude-test"
        self._responses = list(responses)
        self.turns = 0
        self.last_turn_status = "ok"

    def tool_turn(self, system, messages, tools, max_tokens=8000):
        self.turns += 1
        if self._responses:
            item = self._responses.pop(0)
            # A queued (None, status) tuple simulates a tool_turn that returned None for a reason.
            if isinstance(item, tuple):
                resp, self.last_turn_status = item
                return resp
            self.last_turn_status = "ok"
            return item
        self.last_turn_status = "ok"
        return _resp("end_turn", [_text("done")])


def _study():
    return SimpleNamespace(study_id="study_1", doi="10.x/abc", pmid=None, pmcid="PMC1",
                           title="A study", landing_page_url=None, publisher_url=None, pdf_url=None)


_JATS = b'<?xml version="1.0"?><article><front><title>A study</title></front><body><p>x</p></body></article>'


def test_planner_recovers_manuscript_via_tool(tmp_path):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1/fullTextXML"
    http = _FakeHttp({url: _JATS})
    # Model: turn 1 fetches the open XML; turn 2 ends.
    client = _FakeClient([
        _resp("tool_use", [_tool_use("fetch_file", "tu1",
                                     {"url": url, "expected_kind": "manuscript_xml"})]),
    ])
    gaps = [manuscript_gap([])]   # manuscript missing
    out = run_planner(client, _study(), [], gaps, http, tmp_path, snippet_dir=tmp_path)
    assert len(out) == 1
    assert out[0].asset_type == "article" and out[0].validated is True
    # Provenance written with the trajectory.
    prov = json.loads((tmp_path / "llm_planner.json").read_text())
    assert prov["stage"] == "planner" and prov["recovered"]
    assert any(c["tool"] == "fetch_file" for c in prov["trajectory"])
    # Recovery is persisted so a later run re-adopts it without re-calling the LLM.
    from retrieval_agent.assets.llm.tools import RECOVERED_FILENAME, load_recovered
    assert (tmp_path / "study_1" / RECOVERED_FILENAME).exists()
    assert len(load_recovered(tmp_path, "study_1")) == 1


def test_planner_noop_when_client_unavailable(tmp_path):
    client = _FakeClient([], available=False)
    out = run_planner(client, _study(), [], [manuscript_gap([])], _FakeHttp({}), tmp_path)
    assert out == []
    assert client.turns == 0


def test_planner_stops_when_model_ends_turn(tmp_path):
    client = _FakeClient([_resp("end_turn", [_text("nothing open to fetch; remaining gated")])])
    out = run_planner(client, _study(), [], [manuscript_gap([])], _FakeHttp({}), tmp_path,
                      snippet_dir=tmp_path)
    assert out == []
    assert client.turns == 1   # one turn, then stopped (no tool_use)


def test_planner_reasons_through_transient_llm_error(tmp_path):
    """A transient error-None mid-plan is tolerated: the loop retries and still recovers the file."""
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1/fullTextXML"
    http = _FakeHttp({url: _JATS})
    client = _FakeClient([
        (None, "error"),                       # transient blip on turn 1 -> should NOT abort
        _resp("tool_use", [_tool_use("fetch_file", "tu1",
                                     {"url": url, "expected_kind": "manuscript_xml"})]),
    ])
    out = run_planner(client, _study(), [], [manuscript_gap([])], http, tmp_path,
                      snippet_dir=tmp_path)
    assert len(out) == 1 and out[0].validated is True   # recovered despite the transient error
    assert client.turns == 3   # blip retry + fetch turn + a final turn that ends naturally


def test_planner_stops_immediately_on_budget_none(tmp_path):
    """A budget/unavailable None is a hard stop — no retry, nothing recovered."""
    client = _FakeClient([(None, "budget"),
                          _resp("tool_use", [_tool_use("fetch_file", "tu1", {"url": "x",
                                                       "expected_kind": "manuscript_xml"})])])
    out = run_planner(client, _study(), [], [manuscript_gap([])], _FakeHttp({}), tmp_path,
                      snippet_dir=tmp_path)
    assert out == []
    assert client.turns == 1   # stopped on the budget None; never reached the fetch turn


def test_planner_gives_up_after_repeated_llm_errors(tmp_path):
    """Beyond max_llm_errors consecutive error-Nones, the loop gives up gracefully."""
    client = _FakeClient([(None, "error"), (None, "error"), (None, "error"), (None, "error")])
    out = run_planner(client, _study(), [], [manuscript_gap([])], _FakeHttp({}), tmp_path,
                      snippet_dir=tmp_path, max_llm_errors=2)
    assert out == []
    assert client.turns == 3   # initial + 2 tolerated retries, then stop
