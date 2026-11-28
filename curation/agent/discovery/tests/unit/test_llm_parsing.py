"""Tests for lenient JSON extraction from LLM responses."""

from __future__ import annotations

from discovery_agent.llm.parsing import extract_json


def test_plain_json_list():
    assert extract_json('[{"a": 1}]') == [{"a": 1}]


def test_json_code_fence():
    # The exact failure mode observed in production: ```json ... ``` wrapping.
    text = '```json\n[{"clauses": [["T cell"], ["CRISPR screen"]]}]\n```'
    assert extract_json(text) == [{"clauses": [["T cell"], ["CRISPR screen"]]}]


def test_bare_fence_without_lang():
    assert extract_json("```\n{\"x\": 2}\n```") == {"x": 2}


def test_prose_around_json():
    text = 'Here are the queries:\n[{"clauses": [["a"]]}]\nHope this helps!'
    assert extract_json(text) == [{"clauses": [["a"]]}]


def test_unparseable_returns_none():
    assert extract_json("no json here") is None
    assert extract_json("") is None
    assert extract_json(None) is None
