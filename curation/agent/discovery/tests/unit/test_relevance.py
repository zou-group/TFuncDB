from discovery_agent.models import CandidateStudy
from discovery_agent.relevance import RelevanceScorer


def test_strong_candidate_scores_high(cfg):
    scorer = RelevanceScorer(cfg)
    c = CandidateStudy(
        candidate_id="c1",
        title="Genome-wide CRISPR screen identifies regulators of CD8 T cell proliferation",
        abstract="A pooled CRISPR screen in primary T cells revealed genes controlling "
        "proliferation, cytotoxicity, and exhaustion.",
    )
    scorer.score(c)
    assert c.relevance_score > cfg.relevance_rules["ambiguity_band"]["high"]
    assert c.priority == "high"
    assert c.relevance_features.tcell_terms
    assert c.relevance_features.perturbation_terms


def test_irrelevant_candidate_scores_low(cfg):
    scorer = RelevanceScorer(cfg)
    c = CandidateStudy(
        candidate_id="c2",
        title="Structural analysis of a bacterial enzyme",
        abstract="We crystallized an enzyme from E. coli and solved its structure.",
    )
    scorer.score(c)
    assert c.priority == "low"


def test_negative_signal_penalizes(cfg):
    scorer = RelevanceScorer(cfg)
    c = CandidateStudy(
        candidate_id="c3",
        title="CRISPR screen in T cells",
        abstract="A CRISPR screen in T cells using a yeast two-hybrid validation in Drosophila.",
    )
    scorer.score(c)
    assert c.relevance_features.negative_terms


def test_score_all_ranks_descending(cfg):
    scorer = RelevanceScorer(cfg)
    cands = [
        CandidateStudy(candidate_id="low", title="kidney structure", abstract="nephron"),
        CandidateStudy(
            candidate_id="high",
            title="CRISPR screen in CD8 T cells",
            abstract="proliferation cytotoxicity exhaustion gene knockout",
        ),
    ]
    ranked = scorer.score_all(cands)
    assert ranked[0].candidate_id == "high"
