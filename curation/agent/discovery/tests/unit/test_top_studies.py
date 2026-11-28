"""Tests for top-N study selection (--top-studies)."""

from __future__ import annotations

from discovery_agent.cli import build_parser
from discovery_agent.models import CandidateStudy, RelevanceFeatures
from discovery_agent.orchestrator import summarize_top_studies


def _cand(cid: str, score: float, **feat) -> CandidateStudy:
    return CandidateStudy(
        candidate_id=cid,
        title=f"Study {cid}",
        relevance_score=score,
        priority="high" if score >= 5 else "medium" if score >= 2 else "low",
        relevance_features=RelevanceFeatures(**feat),
        sources=["pubmed"],
    )


def _ranked() -> list[CandidateStudy]:
    # Already in descending-score order, as score_all would return them.
    return [
        _cand("a", 8.0, tcell_terms=["T cell"], perturbation_terms=["CRISPR"], phenotype_terms=["proliferation"]),
        _cand("b", 5.0, tcell_terms=["CD8"], perturbation_terms=["knockout"]),
        _cand("c", 2.0, tcell_terms=["lymphocyte"]),
        _cand("d", 0.5),
    ]


def test_selects_requested_count():
    top = summarize_top_studies(_ranked(), 2)
    assert [s["candidate_id"] for s in top] == ["a", "b"]
    assert top[0]["rank"] == 1 and top[1]["rank"] == 2


def test_preserves_descending_confidence():
    top = summarize_top_studies(_ranked(), 4)
    confidences = [s["confidence"] for s in top]
    assert confidences == sorted(confidences, reverse=True)
    assert top[0]["confidence"] == 8.0


def test_carries_evidence_terms():
    top = summarize_top_studies(_ranked(), 1)
    assert top[0]["tcell_terms"] == ["T cell"]
    assert top[0]["perturbation_terms"] == ["CRISPR"]
    assert top[0]["phenotype_terms"] == ["proliferation"]


def test_n_larger_than_available_returns_all():
    assert len(summarize_top_studies(_ranked(), 99)) == 4


def test_none_or_zero_returns_empty():
    assert summarize_top_studies(_ranked(), None) == []
    assert summarize_top_studies(_ranked(), 0) == []


def test_cli_parses_top_studies_flag():
    parser = build_parser()
    assert parser.parse_args(["run", "--top-studies", "10"]).top_studies == 10
    assert parser.parse_args(["run", "-n", "5"]).top_studies == 5
    assert parser.parse_args(["run"]).top_studies is None
