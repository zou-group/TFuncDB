"""Tests for the calibrated P(hit) ranking model."""

from __future__ import annotations

import json

from discovery_agent.llm.calibration import (
    CalibrationModel,
    candidate_features,
    fit,
    load_model,
    predict,
    save_model,
    verdict,
)
from discovery_agent.models import CandidateStudy


def test_verdict_mapping():
    assert verdict({"relevant": "yes"}) is True
    assert verdict({"is_screen": True}) is True
    assert verdict({"relevant": "no"}) is False
    assert verdict({"relevant": "uncertain"}) is None
    assert verdict(None) is None


def test_default_probabilities_monotonic_and_calibrated():
    m = CalibrationModel()
    # Hand-set defaults: P(det=5)=0.5, P(det=10)=0.8 with no LLM term.
    assert abs(m.probability(5, 0, 0, 0) - 0.5) < 1e-3
    assert abs(m.probability(10, 0, 0, 0) - 0.8) < 1e-2
    # Confirm raises, reject lowers.
    assert m.probability(8, 1, 0, 1) > m.probability(8, 0, 0, 0) > m.probability(8, 0, 1, -1)


def test_candidate_features_unexamined_has_no_llm_term():
    c = CandidateStudy(candidate_id="x", title="t", relevance_score=9.0)
    det, confirm, reject, signed = candidate_features(c)
    assert (det, confirm, reject, signed) == (9.0, 0.0, 0.0, 0.0)
    c2 = CandidateStudy(candidate_id="y", title="t", relevance_score=6.0,
                        llm_relevant="yes", llm_is_screen=True, llm_confidence=0.8)
    assert candidate_features(c2) == (6.0, 1.0, 0.0, 0.8)


def test_fit_recovers_separable_signal():
    # det_score strongly separates classes; fit should give a positive det weight.
    rows, labels = [], []
    for s in (1.0, 2.0, 3.0, 4.0):
        rows.append((s, 0.0, 0.0, 0.0)); labels.append(0)
    for s in (11.0, 12.0, 13.0, 14.0):
        rows.append((s, 0.0, 0.0, 0.0)); labels.append(1)
    # Examined items: confirm -> positive, reject -> negative even at mid score.
    rows.append((7.0, 1.0, 0.0, 0.9)); labels.append(1)
    rows.append((7.0, 0.0, 1.0, -0.9)); labels.append(0)
    m = fit(rows, labels, iterations=2000, lr=0.1)
    assert m.w_det > 0
    assert m.w_confirm > m.w_reject
    # A high-score item scores above a low-score one.
    assert m.probability(13, 0, 0, 0) > m.probability(2, 0, 0, 0)


def test_save_and_load_round_trip(tmp_path):
    class _Cfg:
        base_dir = tmp_path
        llm = {"features": {"relevance_classifier": {
            "calibration": {"coefficients_path": "relevance_calibration.json",
                            "defaults": {"intercept": 0.0, "w_det": 1.0}}}}}

    # No file yet -> defaults from config.
    m0 = load_model(_Cfg())
    assert m0.w_det == 1.0 and m0.intercept == 0.0
    # Write a fitted model and reload it.
    (tmp_path / "config").mkdir()
    save_model(tmp_path / "config" / "relevance_calibration.json",
               CalibrationModel(intercept=-2.0, w_det=0.5, w_confirm=2.0))
    m1 = load_model(_Cfg())
    assert m1.intercept == -2.0 and m1.w_det == 0.5 and m1.w_confirm == 2.0
