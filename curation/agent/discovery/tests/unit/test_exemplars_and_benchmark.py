"""Tests for in-context-learning exemplars and the multi-arm benchmark comparison."""

from __future__ import annotations

import json

from discovery_agent.cli import build_parser
from discovery_agent.compare import RunArtifacts, compare_arms, render_arms_markdown
from discovery_agent.llm.query_expansion import expand_queries
from discovery_agent.models import Query


def _cand(cid, score, qids, doi=None):
    return {"candidate_id": cid, "doi": doi, "pmid": None, "title": cid,
            "relevance_score": score, "priority": "high", "query_ids": qids, "sources": ["pubmed"]}


# ---- exemplars in config ----
def test_config_exposes_exemplar_titles(cfg):
    titles = cfg.exemplar_titles()
    assert titles, "expected exemplar_studies to be loaded from config"
    assert any("knock-in engineering of human T cells" in t for t in titles)


def test_exemplars_change_prompt_and_cache_key():
    # A fake client captures the user payload + cache_parts so we can assert ICL differs.
    captured = {}

    class FakeClient:
        model = "m"
        prompt_version = "v"

        def complete_json(self, system, user, cache_namespace, cache_parts):
            captured["user"] = user
            captured["cache_parts"] = cache_parts
            return {"text": "[]"}

    base = [Query(query_id="f:1", family="f", clauses=[["t cell"]])]
    expand_queries(base, {"tcell": ["t cell"]}, FakeClient(), exemplars=None)
    base_parts = captured["cache_parts"]
    assert "confirmed_relevant_study_titles" not in captured["user"]

    expand_queries(base, {"tcell": ["t cell"]}, FakeClient(),
                   exemplars=["A confirmed CRISPR T cell screen"])
    assert "confirmed_relevant_study_titles" in captured["user"]
    assert captured["cache_parts"] != base_parts  # ICL must not collide with base cache


# ---- multi-arm comparison ----
def _run(label, cands, gen_ids=(), tokens=0):
    queries = [{"query_id": q, "origin": "generated"} for q in gen_ids]
    events = [{"usage": {"calls": 1, "input_tokens": tokens, "output_tokens": tokens}}] if tokens else []
    return RunArtifacts(run_id=label, candidates=cands, queries=queries, llm_events=events)


def test_compare_arms_table():
    det = _run("deterministic", [_cand("a", 9, ["f:1"], doi="10.1/x")])
    llm = _run("llm",
               [_cand("a", 9, ["f:1"], doi="10.1/x"), _cand("b", 8, ["llm_expansion:g1"], doi="10.1/y")],
               gen_ids=["llm_expansion:g1"], tokens=100)
    icl = _run("llm_icl",
               [_cand("a", 9, ["f:1"], doi="10.1/x"),
                _cand("b", 8, ["llm_expansion:g1"], doi="10.1/y"),
                _cand("c", 7, ["llm_expansion:g2"], doi="10.1/z")],
               gen_ids=["llm_expansion:g1", "llm_expansion:g2"], tokens=200)
    gold = [{"doi:10.1/x"}, {"doi:10.1/y"}, {"doi:10.1/z"}]

    rep = compare_arms([("deterministic", det), ("llm", llm), ("llm_icl", icl)],
                       baseline_label="deterministic", top_n=25, gold=gold)
    arms = {r["label"]: r for r in rep["arms"]}
    assert arms["deterministic"]["net_new_vs_baseline"] == 0
    assert arms["llm"]["net_new_vs_baseline"] == 1
    assert arms["llm_icl"]["net_new_vs_baseline"] == 2
    assert arms["llm_icl"]["llm_only"] == 2
    assert arms["deterministic"]["recall"]["recall"] == 1 / 3
    assert arms["llm_icl"]["recall"]["recall"] == 1.0
    # recall@K + median rank present (no precision/F1).
    assert arms["llm_icl"]["recall"]["recall_at_n"] == 1.0
    assert arms["llm_icl"]["recall"]["median_rank"] is not None
    assert "precision_at_n" not in arms["llm_icl"]["recall"]

    md = render_arms_markdown(rep)
    assert "deterministic" in md and "llm_icl" in md and "R@25" in md and "median rank" in md


def test_cli_benchmark_parses():
    p = build_parser()
    a = p.parse_args(["benchmark", "--gold", "g.json", "--top-n", "25"])
    assert a.command == "benchmark" and a.top_n == 25
    a2 = p.parse_args(["benchmark", "--arms", "deterministic,llm"])
    assert a2.arms == ["deterministic", "llm"]


def test_rerank_arms_carry_model_and_fresh():
    from discovery_agent.cli import _ARM_OPTS, _RERANK_ARMS

    assert _RERANK_ARMS == ["deterministic", "llm", "llm_icl",
                            "llm_rerank_haiku", "llm_rerank_sonnet"]
    haiku = _ARM_OPTS["llm_rerank_haiku"]
    sonnet = _ARM_OPTS["llm_rerank_sonnet"]
    assert haiku["rerank_model"] == "claude-haiku-4-5"
    assert sonnet["rerank_model"] == "claude-sonnet-4-6"
    assert haiku["rerank_llm"] is True and haiku["rerank_fresh"] is True
    assert sonnet["rerank_llm"] is True and sonnet["rerank_fresh"] is True


def test_cli_rerank_bench_parses():
    p = build_parser()
    a = p.parse_args(["rerank-bench", "--gold", "g.json"])
    assert a.command == "rerank-bench" and a.arms is None
    a2 = p.parse_args(["rerank-bench", "--input-price", "5", "--output-price", "25"])
    assert a2.input_price == 5.0 and a2.output_price == 25.0
