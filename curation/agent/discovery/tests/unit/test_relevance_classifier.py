"""Offline tests for the LLM relevance re-ranker (stubbed client, no network)."""

from __future__ import annotations

import json

from discovery_agent.cache import Cache
from discovery_agent.cli import build_parser
from discovery_agent.llm.calibration import CalibrationModel
from discovery_agent.llm.relevance_classify import (
    apply_calibrated_rank,
    classify_candidates,
    select_ambiguity_band,
)
from discovery_agent.models import CandidateStudy


class StubClient:
    model = "m"
    prompt_version = "v"

    def __init__(self, judgments):
        self._j = judgments
        self.calls = 0

    def complete_json(self, system, user, cache_namespace="llm", cache_parts=()):
        self.calls += 1
        return {"text": json.dumps(self._j)}


def test_classify_and_cache(tmp_path):
    items = [{"ref": "a", "title": "CRISPR screen in T cells", "abstract": "pooled screen"},
             {"ref": "b", "title": "Crystal structure of an enzyme", "abstract": "x"}]
    client = StubClient([
        {"ref": "a", "is_screen": True, "relevant": "yes", "confidence": 0.9},
        {"ref": "b", "is_screen": False, "relevant": "no", "confidence": 0.8},
    ])
    cache = Cache(tmp_path / "c", enabled=True)
    out = classify_candidates(items, client, cache=cache, batch_size=20)
    assert out["a"]["relevant"] == "yes" and out["b"]["relevant"] == "no"
    assert client.calls == 1
    # Second call: fully cached -> no new LLM call.
    classify_candidates(items, client, cache=cache, batch_size=20)
    assert client.calls == 1


def test_select_ambiguity_band_targets_uncertain_only():
    cands = [
        CandidateStudy(candidate_id="high", title="t", relevance_score=14.0),   # confident hit
        CandidateStudy(candidate_id="spotcheck", title="t", relevance_score=11.0),  # within high margin
        CandidateStudy(candidate_id="mid", title="t", relevance_score=7.0),     # ambiguous
        CandidateStudy(candidate_id="lowedge", title="t", relevance_score=4.5),  # within low margin
        CandidateStudy(candidate_id="low", title="t", relevance_score=1.0),     # near-certain miss
    ]
    band = select_ambiguity_band(cands, low=5.0, high=10.0, low_margin=1.0, high_margin=2.0)
    ids = {c.candidate_id for c in band}
    assert ids == {"spotcheck", "mid", "lowedge"}     # confident high + clear low skipped
    assert [c.candidate_id for c in band] == ["spotcheck", "mid", "lowedge"]  # score-desc order


def test_select_ambiguity_band_respects_cap():
    cands = [CandidateStudy(candidate_id=f"c{i}", title="t", relevance_score=7.0) for i in range(10)]
    band = select_ambiguity_band(cands, low=5.0, high=10.0, max_examined=3)
    assert len(band) == 3


def test_calibrated_rank_promotes_confirmed_keeps_high_unexamined():
    model = CalibrationModel(intercept=-1.386, w_det=0.277, w_confirm=3.0, w_reject=-4.0)
    cands = [
        CandidateStudy(candidate_id="high", title="t", relevance_score=12.0),   # unexamined, trusted
        CandidateStudy(candidate_id="mid_yes", title="t", relevance_score=8.0),  # confirmed
        CandidateStudy(candidate_id="mid_no", title="t", relevance_score=8.0),   # rejected
    ]
    judgments = {
        "mid_yes": {"relevant": "yes", "is_screen": True, "confidence": 0.9},
        "mid_no": {"relevant": "no", "is_screen": False, "confidence": 0.9},
    }
    confirmed, rejected = apply_calibrated_rank(cands, judgments, model)
    assert (confirmed, rejected) == (1, 1)
    # Confirmed mid (8 + confirm) outranks unexamined high (12, no LLM term); rejected sinks last.
    assert [c.candidate_id for c in cands] == ["mid_yes", "high", "mid_no"]
    # Deterministic scores are never mutated; every candidate gets a probability.
    assert cands[1].relevance_score == 12.0
    assert all(c.hit_probability is not None for c in cands)
    # The unexamined high paper carries no LLM verdict.
    high = next(c for c in cands if c.candidate_id == "high")
    assert high.llm_relevant is None and high.llm_is_screen is None


def test_uncertain_leaves_no_verdict_but_still_scored():
    model = CalibrationModel()
    c = CandidateStudy(candidate_id="x", title="t", relevance_score=8.0)
    confirmed, rejected = apply_calibrated_rank([c], {"x": {"relevant": "uncertain", "is_screen": False}}, model)
    assert (confirmed, rejected) == (0, 0)
    assert c.hit_probability is not None


def test_cli_rerank_flag():
    p = build_parser()
    assert p.parse_args(["run"]).rerank_llm is None
    assert p.parse_args(["run", "--rerank-llm"]).rerank_llm is True
    assert p.parse_args(["benchmark", "--rerank-llm"]).rerank_llm is True


def test_cli_calibrate_args():
    p = build_parser()
    a = p.parse_args(["calibrate", "run_x", "--gold", "g.json"])
    assert a.command == "calibrate" and a.run_id == "run_x"
