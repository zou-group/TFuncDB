"""Tests for run comparison + LLM provenance metrics."""

from __future__ import annotations

import json

from discovery_agent.compare import (
    RunArtifacts,
    classify_llm_candidates,
    compare_runs,
    id_tags,
    load_gold,
    load_run,
    rank_top_n,
    recall_against_gold,
    render_compare_markdown,
    summarize_llm_cost,
    title_tag,
)


def _cand(cid, score, qids, priority="high", doi=None, pmid=None, title=None):
    return {
        "candidate_id": cid,
        "doi": doi,
        "pmid": pmid,
        "title": title or cid,
        "relevance_score": score,
        "priority": priority,
        "query_ids": qids,
        "sources": ["pubmed"],
    }


def test_id_tags_normalizes():
    assert id_tags(doi="https://doi.org/10.1126/Science.ABJ4008") == {"doi:10.1126/science.abj4008"}
    assert id_tags(pmid="PMID: 12345") == {"pmid:12345"}


def test_classify_llm_candidates():
    gen = {"llm_expansion:gen:1", "llm_expansion:gen:2"}
    cands = [
        _cand("a", 5, ["fam:abc"]),                       # baseline only
        _cand("b", 4, ["fam:abc", "llm_expansion:gen:1"]),  # assisted (both)
        _cand("c", 3, ["llm_expansion:gen:2"]),             # llm-only
    ]
    assisted, only = classify_llm_candidates(cands, gen)
    assert assisted == {"b", "c"}
    assert only == {"c"}


def test_rank_top_n_orders_by_score():
    cands = [_cand("a", 1.0, []), _cand("b", 9.0, []), _cand("c", 5.0, [])]
    assert [c["candidate_id"] for c in rank_top_n(cands, 2)] == ["b", "c"]


def test_recall_against_gold():
    gold = [{"doi:10.1/x"}, {"pmid:999"}]
    cands = [
        _cand("a", 9, [], doi="10.1/x"),     # gold hit, top
        _cand("b", 1, [], pmid="999"),       # gold hit, not top
        _cand("c", 8, [], doi="10.1/zzz"),   # not gold
    ]
    r = recall_against_gold(cands, gold, top_n=1)
    assert r["gold_total"] == 2
    assert r["found"] == 2
    assert r["found_in_top_n"] == 1
    assert r["recall"] == 1.0
    # one gold hit ranks #0 (top), the other deeper -> recall@1 = 1/2; median rank defined.
    assert r["recall_at_n"] == 0.5
    assert r["median_rank"] is not None
    assert "precision_at_n" not in r and "f1_at_n" not in r


def test_recall_matches_by_title_when_no_id():
    # Publisher-link gold rows have only a title; match must still work.
    gold = [{title_tag("CRISPR screen in CD8 T cells")}]
    cands = [_cand("a", 9, [], title="CRISPR screen in CD8 T cells")]
    r = recall_against_gold(cands, gold, top_n=10)
    assert r["found"] == 1 and r["recall"] == 1.0


def test_fuzzy_title_recovers_near_miss():
    gold = [{title_tag("Genome-wide CRISPR screens in primary human T cells reveal key regulators")}]
    # Candidate title differs only by trailing words / punctuation.
    cands = [_cand("a", 9, [], title="Genome-wide CRISPR Screens in Primary Human T Cells Reveal Key Regulators of Immune Function")]
    assert recall_against_gold(cands, gold, top_n=10)["found"] == 0           # exact: miss
    assert recall_against_gold(cands, gold, top_n=10, fuzzy_title=0.8)["found"] == 1  # fuzzy: hit


def test_study_with_two_ids_counts_once():
    # A single gold study carrying both a doi and a pmid must not be double-counted.
    gold = [{"doi:10.1/x", "pmid:42"}]
    cands = [_cand("a", 9, [], doi="10.1/x", pmid="42")]
    r = recall_against_gold(cands, gold, top_n=10)
    assert r["gold_total"] == 1 and r["found"] == 1


def test_summarize_llm_cost_uses_cumulative_max():
    events = [
        {"usage": {"calls": 1, "input_tokens": 100, "output_tokens": 50}, "cache_hit": False},
        {"usage": {"calls": 2, "input_tokens": 250, "output_tokens": 120}, "cache_hit": True},
    ]
    c = summarize_llm_cost(events, input_usd_per_mtok=10.0, output_usd_per_mtok=30.0)
    assert c["calls"] == 2 and c["input_tokens"] == 250 and c["output_tokens"] == 120
    assert c["cache_hits"] == 1 and c["n_events"] == 2
    assert c["estimated_usd"] == round(250 / 1e6 * 10 + 120 / 1e6 * 30, 4)


def test_summarize_llm_cost_sums_per_model_with_default_pricing():
    # Two clients in one run: Opus expansion + Haiku rerank. Totals must SUM the per-model
    # maxima (not take a single global max), and USD must use each model's own price.
    events = [
        {"model": "claude-opus-4-8", "usage": {"calls": 1, "input_tokens": 1_000_000, "output_tokens": 0}},
        {"model": "claude-opus-4-8", "usage": {"calls": 2, "input_tokens": 2_000_000, "output_tokens": 0}},
        {"model": "claude-haiku-4-5", "usage": {"calls": 1, "input_tokens": 1_000_000, "output_tokens": 1_000_000}},
    ]
    c = summarize_llm_cost(events)  # no flat override -> per-model default pricing
    assert c["input_tokens"] == 3_000_000 and c["output_tokens"] == 1_000_000
    assert c["calls"] == 3  # 2 (opus max) + 1 (haiku)
    # Opus: 2M in * $5 = $10; Haiku: 1M in * $1 + 1M out * $5 = $6 -> $16 total.
    assert c["estimated_usd"] == 16.0
    assert c["by_model"]["claude-opus-4-8"]["estimated_usd"] == 10.0
    assert c["by_model"]["claude-haiku-4-5"]["estimated_usd"] == 6.0


def test_compare_runs_end_to_end():
    queries_b = [
        {"query_id": "fam:abc", "origin": "curated"},
        {"query_id": "llm_expansion:gen:1", "origin": "generated"},
    ]
    run_a = RunArtifacts(
        run_id="A",
        candidates=[_cand("a", 9, ["fam:abc"], doi="10.1/x")],
        queries=[{"query_id": "fam:abc", "origin": "curated"}],
    )
    run_b = RunArtifacts(
        run_id="B",
        candidates=[
            _cand("a", 9, ["fam:abc"], doi="10.1/x"),
            _cand("z", 7, ["llm_expansion:gen:1"], doi="10.1/new"),  # llm-only, net-new
        ],
        queries=queries_b,
        llm_events=[{"usage": {"calls": 1, "input_tokens": 200, "output_tokens": 80}}],
    )
    gold = [{"doi:10.1/x"}, {"doi:10.1/new"}]
    rep = compare_runs(run_a, run_b, top_n=2, gold=gold)

    assert rep["coverage"]["a"]["n_candidates"] == 1
    assert rep["coverage"]["b"]["n_candidates"] == 2
    assert rep["net_new"]["count"] == 1
    assert rep["net_new"]["studies"][0]["candidate_id"] == "z"
    assert rep["llm_attribution"]["only"] == 1
    assert rep["recall"]["a"]["found"] == 1
    assert rep["recall"]["b"]["found"] == 2
    assert rep["cost"]["input_tokens"] == 200

    md = render_compare_markdown(rep)
    assert "LLM lift" in md and "Recall vs gold set" in md and "median rank" in md and "LLM cost" in md


def test_load_gold_from_dir_merges_same_paper(tmp_path):
    d = tmp_path / "screens"
    d.mkdir()
    # Two screens, same publication DOI -> must collapse to one gold study.
    (d / "s1.yaml").write_text('screen:\n  screen_publication_doi: "10.1126/science.abj4008"\n')
    (d / "s2.yaml").write_text('screen:\n  screen_publication_doi: "10.1126/science.abj4008"\n')
    gold = load_gold(d)
    assert len(gold) == 1
    assert "doi:10.1126/science.abj4008" in gold[0]


def test_load_gold_from_text_and_json(tmp_path):
    txt = tmp_path / "gold.txt"
    txt.write_text("10.1/abc\n12345\n")
    gold = load_gold(txt)
    assert {"doi:10.1/abc"} in gold and {"pmid:12345"} in gold and len(gold) == 2

    js = tmp_path / "gold.json"
    js.write_text('[{"pmid": "999", "title": "Some T cell screen"}]')
    gold2 = load_gold(js)
    assert len(gold2) == 1
    assert "pmid:999" in gold2[0] and title_tag("Some T cell screen") in gold2[0]


def test_load_run_reads_artifacts(tmp_path):
    out = tmp_path / "outputs"
    (out / "reports").mkdir(parents=True)
    (out / "candidates").mkdir(parents=True)
    (out / "reports" / "run_R.json").write_text(json.dumps({"run_id": "R", "n_candidates": 1}))
    (out / "reports" / "queries_R.json").write_text(json.dumps([
        {"query_id": "llm_expansion:gen:1", "origin": "generated"},
        {"query_id": "fam:x", "origin": "curated"},
    ]))
    (out / "candidates" / "candidates_R.jsonl").write_text(
        json.dumps(_cand("a", 5, ["fam:x"])) + "\n"
    )
    run = load_run(out, "R")
    assert run.meta["n_candidates"] == 1
    assert run.generated_query_ids == {"llm_expansion:gen:1"}
    assert len(run.candidates) == 1
