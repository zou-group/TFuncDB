"""LLMClient: graceful skip, budgets, cache/replay, malformed-response degradation, provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from retrieval_agent.cache import Cache
from retrieval_agent.assets.llm.client import LLMClient, _is_transient
from retrieval_agent.assets.llm.schemas import AssetClassificationResult


class _StatusError(Exception):
    def __init__(self, status):
        super().__init__(f"http {status}")
        self.status_code = status


class _FakeMessages:
    """Raises the queued exceptions, then returns a canned response for the rest."""
    def __init__(self, script, resp):
        self.script = list(script)
        self.resp = resp
        self.calls = 0

    def create(self, **kw):
        self.calls += 1
        if self.script:
            exc = self.script.pop(0)
            raise exc
        return self.resp


class _FakeAnthropic:
    def __init__(self, messages):
        self.messages = messages


@dataclass
class _Usage:
    input_tokens: int = 100
    output_tokens: int = 50


def _client(cfg, tmp_path, **overrides):
    c = LLMClient(cfg)
    c._cache = Cache(tmp_path / "cache", enabled=True)
    c.enabled = True
    c.stages = ["classify"]
    for k, v in overrides.items():
        setattr(c, k, v)
    return c


def test_disabled_or_unready_returns_none(cfg, tmp_path):
    c = _client(cfg, tmp_path)
    c._sdk_ok = False  # SDK not installed
    c._key_present = False  # no API key
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x")
    assert out is None
    assert c.calls_run == 0  # nothing was called


def test_stage_not_enabled_is_noop(cfg, tmp_path):
    c = _client(cfg, tmp_path, stages=["recover"])  # classify not enabled
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x")
    assert out is None


def test_budget_exceeded_skips_without_calling(cfg, tmp_path):
    c = _client(cfg, tmp_path)
    c._sdk_ok = True
    c._key_present = True
    c.max_calls_per_run = 0  # already at ceiling

    def _boom(*a, **k):
        raise AssertionError("_invoke must not be called when budget is exhausted")

    c._invoke = _boom
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x")
    assert out is None
    assert c._budget_skipped is True


def test_malformed_response_degrades_to_none(cfg, tmp_path):
    c = _client(cfg, tmp_path)
    c._sdk_ok = True
    c._key_present = True
    c._invoke = lambda *a, **k: (None, "garbage", _Usage())  # parse failed
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x")
    assert out is None
    assert c.calls_run == 1  # the call was made and accounted, but yielded nothing usable


def test_cache_hit_replays_without_sdk_and_writes_provenance(cfg, tmp_path):
    c = _client(cfg, tmp_path)
    c._sdk_ok = False  # prove no live call is needed on replay
    c._key_present = False
    key = Cache.make_key(c.model, "v1", "ctx", "h", AssetClassificationResult.__name__)
    payload = AssetClassificationResult(items=[]).model_dump()
    c._cache.set("llm", key, {"parsed_response": payload, "raw_response": "{}",
                              "token_usage": {"input_tokens": 1, "output_tokens": 2}})

    snip = tmp_path / "snippets"
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x",
        snippet_dir=snip)
    assert isinstance(out, AssetClassificationResult)
    artifact = json.loads((snip / "llm_classify.json").read_text())
    assert artifact["cache_hit"] is True
    assert artifact["model"] == c.model
    assert artifact["request_hash"] == key


def test_successful_call_caches_and_marks_provenance_miss(cfg, tmp_path):
    c = _client(cfg, tmp_path)
    c._sdk_ok = True
    c._key_present = True
    parsed = AssetClassificationResult(items=[])
    c._invoke = lambda *a, **k: (parsed, parsed.model_dump_json(), _Usage(120, 40))

    snip = tmp_path / "snippets"
    out = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x",
        snippet_dir=snip)
    assert isinstance(out, AssetClassificationResult)
    assert c.calls_run == 1
    assert c.in_tokens_run == 120 and c.out_tokens_run == 40
    assert c.usd_run == pytest.approx(120 / 1e6 * 5.0 + 40 / 1e6 * 25.0)
    artifact = json.loads((snip / "llm_classify.json").read_text())
    assert artifact["cache_hit"] is False
    assert artifact["token_usage"]["total_tokens"] == 160

    # Second identical call is served from cache — no second _invoke.
    c._invoke = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should be cached"))
    again = c.complete_structured(
        stage="classify", prompt_version="v1", context_version="ctx", context_hash="h",
        system="s", user="u", schema=AssetClassificationResult, study_id="study_x")
    assert isinstance(again, AssetClassificationResult)
    assert c.calls_run == 1  # unchanged — replayed


def test_readiness_reports_budgets_and_stages(cfg):
    r = LLMClient(cfg).readiness()
    assert set(r) >= {"enabled", "sdk_installed", "api_key_present", "model", "stages", "budgets"}
    assert "max_usd_per_run" in r["budgets"]


# -- tool_turn resilience ------------------------------------------------------------
def _ready(cfg, tmp_path, **overrides):
    c = _client(cfg, tmp_path, **overrides)
    c._sdk_ok = True
    c._key_present = True
    c._sleep = lambda _s: None  # no real backoff sleeps in tests
    return c


def test_is_transient_classification():
    assert _is_transient(_StatusError(429)) is True
    assert _is_transient(_StatusError(503)) is True
    assert _is_transient(TimeoutError("timed out")) is True
    assert _is_transient(_StatusError(401)) is False      # auth — do not retry
    assert _is_transient(_StatusError(400)) is False      # bad request — do not retry
    assert _is_transient(ValueError("schema mismatch")) is False


def test_tool_turn_retries_transient_then_succeeds(cfg, tmp_path):
    resp = SimpleNamespace(content=[], stop_reason="end_turn", usage=_Usage(10, 5))
    fake = _FakeAnthropic(_FakeMessages([_StatusError(429), _StatusError(503)], resp))
    c = _ready(cfg, tmp_path, tool_turn_max_retries=4)
    c._ensure_client = lambda: fake
    out = c.tool_turn("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert out is resp
    assert fake.messages.calls == 3          # 2 transient failures + 1 success
    assert c.last_turn_status == "ok"
    assert c.calls_run == 1                   # only the successful call is accounted


def test_tool_turn_gives_up_after_max_retries(cfg, tmp_path):
    fake = _FakeAnthropic(_FakeMessages([_StatusError(529)] * 10, None))
    c = _ready(cfg, tmp_path, tool_turn_max_retries=2)
    c._ensure_client = lambda: fake
    out = c.tool_turn("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert out is None
    assert fake.messages.calls == 3          # 1 initial + 2 retries
    assert c.last_turn_status == "error"
    assert c.calls_run == 0


def test_tool_turn_non_transient_fails_fast(cfg, tmp_path):
    fake = _FakeAnthropic(_FakeMessages([_StatusError(401)], None))
    c = _ready(cfg, tmp_path, tool_turn_max_retries=4)
    c._ensure_client = lambda: fake
    out = c.tool_turn("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert out is None
    assert fake.messages.calls == 1          # no retries on auth error
    assert c.last_turn_status == "error"


def test_tool_turn_budget_stop_is_distinct_from_error(cfg, tmp_path):
    c = _ready(cfg, tmp_path, max_calls_per_run=0)  # already at ceiling
    c._ensure_client = lambda: (_ for _ in ()).throw(AssertionError("must not call SDK"))
    out = c.tool_turn("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert out is None
    assert c.last_turn_status == "budget"
