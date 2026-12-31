"""Offline tests for the LLM query-expansion wiring (no network)."""

from __future__ import annotations

from datetime import datetime, timezone

import discovery_agent.llm.runtime as runtime
from discovery_agent.cli import build_parser
from discovery_agent.llm.runtime import (
    api_key_present,
    build_client,
    expand_queries_if_enabled,
    query_expansion_enabled,
)
from discovery_agent.models import Query
from discovery_agent.query_planner import build_queries


def _gen_query() -> Query:
    return Query(
        query_id="llm_expansion:gen:abc1234567",
        family="llm_expansion",
        clauses=[["t cell", "lymphocyte"], ["crispr", "knockout"]],
        origin="generated",
        model="claude-opus-4-8",
        prompt_version="test",
        generated_at=datetime.now(timezone.utc),
        approved=False,
    )


def test_query_expansion_enabled_by_default(cfg):
    # Config default is on; override wins when provided.
    assert query_expansion_enabled(cfg, None) is True
    assert query_expansion_enabled(cfg, False) is False
    assert query_expansion_enabled(cfg, True) is True


def test_api_key_present(cfg, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert api_key_present(cfg) is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert api_key_present(cfg) is True


def test_build_client_uses_config(cfg):
    client = build_client(cfg)
    assert client.model == cfg.llm_model_config()["name"]
    assert client.prompt_version == cfg.llm_prompt_version


def test_disabled_override_skips(cfg, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert expand_queries_if_enabled(cfg, build_queries(cfg), override=False) == []


def test_missing_key_skips_gracefully(cfg, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # Enabled by config, but no key -> no-op, deterministic only.
    assert expand_queries_if_enabled(cfg, build_queries(cfg)) == []


def test_expansion_appends_generated(cfg, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setattr(runtime, "expand_queries", lambda **kw: [_gen_query()])
    out = expand_queries_if_enabled(cfg, build_queries(cfg))
    assert len(out) == 1
    assert out[0].origin == "generated"


def test_expansion_failure_is_swallowed(cfg, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")

    def boom(**kw):
        raise RuntimeError("api down")

    monkeypatch.setattr(runtime, "expand_queries", boom)
    # Must degrade to deterministic baseline, never raise.
    assert expand_queries_if_enabled(cfg, build_queries(cfg)) == []


def test_cli_llm_flags_parse():
    parser = build_parser()
    assert parser.parse_args(["run", "--smoke"]).llm_query_expansion is None
    assert parser.parse_args(["run", "--no-llm-query-expansion"]).llm_query_expansion is False
    assert parser.parse_args(["run", "--enable-llm-query-expansion"]).llm_query_expansion is True
