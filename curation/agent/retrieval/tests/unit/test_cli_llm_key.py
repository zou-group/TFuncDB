"""CLI prompts for the Anthropic key (hidden) only when LLM is enabled, interactive, and unset."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

from retrieval_agent.cli import _ensure_llm_key


def _cfg(enabled: bool):
    return SimpleNamespace(extraction={"assets": {"llm": {"enabled": enabled}}})


def _no_prompt(*a, **k):
    raise AssertionError("getpass must not be called")


def test_disabled_does_not_prompt(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("retrieval_agent.cli.getpass.getpass", _no_prompt)
    _ensure_llm_key(_cfg(False))
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_existing_env_key_not_overwritten(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-existing")
    monkeypatch.setattr("retrieval_agent.cli.getpass.getpass", _no_prompt)
    _ensure_llm_key(_cfg(True))
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-existing"


def test_non_interactive_skips(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("retrieval_agent.cli.getpass.getpass", _no_prompt)
    _ensure_llm_key(_cfg(True))
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_interactive_prompts_and_sets_for_run(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("retrieval_agent.cli.getpass.getpass", lambda *a, **k: "sk-prompted")
    _ensure_llm_key(_cfg(True))
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-prompted"


def test_empty_entry_leaves_key_unset(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("retrieval_agent.cli.getpass.getpass", lambda *a, **k: "   ")
    _ensure_llm_key(_cfg(True))
    assert "ANTHROPIC_API_KEY" not in os.environ
