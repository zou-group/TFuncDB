"""Transparent lexical relevance pre-scoring.

Screen-dominant and PRESENCE-based: the strongest evidence that a candidate is a target study
is that it is a genetic *screen*. T-cell context, perturbation modality, and phenotype are
flexible context scored once each (by presence), so a keyword-stuffed mechanistic paper can no
longer outrank a real screen by sheer term count. A malignancy/genetics route covers the
T-ALL/lymphoma sequencing subcluster, which has no "screen" word.
"""

from __future__ import annotations

import re

from .config import Config
from .models import CandidateStudy, RelevanceFeatures


def _matches(text: str, terms: list[str]) -> list[str]:
    """Return distinct terms (case-insensitive, word-ish boundaries) found in ``text``."""
    found = []
    for term in terms:
        pattern = re.escape(term.lower())
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", text):
            found.append(term)
    return found


def _concept(cfg: Config, name: str) -> list[str]:
    try:
        return cfg.concept_terms(name)
    except Exception:  # noqa: BLE001 - optional bucket
        return []


class RelevanceScorer:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.rules = cfg.relevance_rules
        self.w = self.rules["weights"]
        self.band = self.rules["ambiguity_band"]
        self.tcell_terms = _concept(cfg, "tcell")
        self.screen_terms = _concept(cfg, "screen")
        self.perturbation_terms = _concept(cfg, "perturbation")
        self.phenotype_terms = _concept(cfg, "phenotype")
        self.genetics_terms = _concept(cfg, "genetics")
        self.malignancy_terms = _concept(cfg, "malignancy")
        self.negative_terms = cfg.negative_signals()
        sts = self.rules.get("study_type_signals", {})
        self.genome_scale_signals = [s.lower() for s in sts.get("genome_scale", [])]
        self.data_signals = [s.lower() for s in sts.get("data_availability", [])]

    def score(self, candidate: CandidateStudy) -> CandidateStudy:
        text = candidate.searchable_text.lower()
        title = (candidate.title or "").lower()

        f = RelevanceFeatures(
            tcell_terms=_matches(text, self.tcell_terms),
            screen_terms=_matches(text, self.screen_terms),
            perturbation_terms=_matches(text, self.perturbation_terms),
            phenotype_terms=_matches(text, self.phenotype_terms),
            genetics_terms=_matches(text, self.genetics_terms),
            negative_terms=_matches(text, self.negative_terms),
        )
        f.screen_in_title = bool(_matches(title, self.screen_terms)) or "screen" in title
        f.genome_scale = any(s in text for s in self.genome_scale_signals)
        f.title_match = bool(_matches(title, self.tcell_terms) or _matches(title, self.screen_terms))
        f.data_availability = bool(
            candidate.accessions or any(s in text for s in self.data_signals)
        )
        malignancy_present = bool(_matches(text, self.malignancy_terms))
        in_domain = bool(f.tcell_terms) or malignancy_present

        w = self.w
        score = 0.0
        # --- Dominant discovery-method signal -------------------------------------
        if f.screen_terms or "screen" in text:
            score += w["screen_signal"]
            if f.screen_in_title:
                score += w["screen_title_bonus"]
            if f.genome_scale:
                score += w["genome_scale_bonus"]
        elif f.genetics_terms and malignancy_present:
            # Malignancy subcluster: mutation/sequencing discovery instead of a screen.
            score += w["genetics_signal"]

        # --- Flexible context (presence, once each) -------------------------------
        if f.tcell_terms:
            score += w["tcell_presence"]
        if f.perturbation_terms:
            score += w["perturbation_presence"]
        if f.phenotype_terms:
            score += w["phenotype_presence"]
        if f.data_availability:
            score += w["data_availability_bonus"]
        score += len(f.negative_terms) * w["negative_signal_penalty"]
        # Domain gate: a screen outside a T-cell / T-malignancy context is off-target.
        if not in_domain:
            score += w.get("off_domain_penalty", -6.0)

        candidate.relevance_features = f
        candidate.relevance_score = round(score, 3)
        candidate.needs_review = self.band["low"] <= score < self.band["high"]
        if score >= self.band["high"]:
            candidate.priority = "high"
        elif score >= self.band["low"]:
            candidate.priority = "medium"
        else:
            candidate.priority = "low"
        return candidate

    def score_all(self, candidates: list[CandidateStudy]) -> list[CandidateStudy]:
        scored = [self.score(c) for c in candidates]
        scored.sort(key=lambda c: (-c.relevance_score, c.candidate_id))
        return scored
