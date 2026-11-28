"""Pydantic data models for the discovery pipeline.

These models are the contract between stages. Source adapters emit :class:`RawRecord` and
:class:`NormalizedRecord`; deduplication merges normalized records into
:class:`CandidateStudy`; relevance scoring annotates candidates.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------------------
class Query(BaseModel):
    """A conceptual query: an AND of OR-groups (clauses).

    ``clauses`` is a list of synonym groups; the source adapter translates it into
    source-specific syntax. ``query_id`` is stable and derived from the conceptual content
    so the same plan always reproduces the same IDs.
    """

    query_id: str
    family: str
    clauses: list[list[str]]
    # "concept" = AND/OR of vocabulary clauses; "title" = direct exact-title lookup, where
    # ``clauses`` holds the single title string as [[title]].
    search_type: Literal["concept", "title"] = "concept"
    origin: Literal["curated", "generated"] = "curated"
    # Provenance for generated queries (curated queries leave these unset).
    prompt_version: Optional[str] = None
    model: Optional[str] = None
    generated_at: Optional[datetime] = None
    approved: bool = True
    vocabulary_version: Optional[str] = None


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------
class RawRecord(BaseModel):
    """Exactly what a source returned for one result, preserved verbatim."""

    source: str
    source_id: str
    query_id: str
    rank: Optional[int] = None
    retrieved_at: datetime = Field(default_factory=_utcnow)
    raw: dict[str, Any] = Field(default_factory=dict)


class NormalizedRecord(BaseModel):
    """Source-agnostic normalized metadata for one record."""

    source: str
    source_id: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    preprint_doi: Optional[str] = None
    title: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None
    abstract: Optional[str] = None
    url: Optional[str] = None
    accessions: list[str] = Field(default_factory=list)
    query_ids: list[str] = Field(default_factory=list)
    ranks: dict[str, int] = Field(default_factory=dict)  # query_id -> rank

    @property
    def record_id(self) -> str:
        return f"{self.source}:{self.source_id}"


# --------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------
class RelevanceFeatures(BaseModel):
    tcell_terms: list[str] = Field(default_factory=list)
    screen_terms: list[str] = Field(default_factory=list)
    perturbation_terms: list[str] = Field(default_factory=list)
    phenotype_terms: list[str] = Field(default_factory=list)
    genetics_terms: list[str] = Field(default_factory=list)
    negative_terms: list[str] = Field(default_factory=list)
    title_match: bool = False
    screen_in_title: bool = False
    genome_scale: bool = False
    data_availability: bool = False


class CandidateStudy(BaseModel):
    """A deduplicated, canonical study assembled from one or more normalized records."""

    candidate_id: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    preprint_doi: Optional[str] = None
    title: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None
    abstract: Optional[str] = None
    url: Optional[str] = None
    accessions: list[str] = Field(default_factory=list)

    # Provenance: which normalized records and queries/sources contributed.
    member_record_ids: list[str] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    query_ids: list[str] = Field(default_factory=list)

    # Relevance pre-scoring outputs.
    relevance_score: float = 0.0
    relevance_features: RelevanceFeatures = Field(default_factory=RelevanceFeatures)
    needs_review: bool = False
    priority: Literal["high", "medium", "low"] = "low"
    # Optional LLM relevance re-ranking signal (set only when the classifier stage runs).
    llm_relevant: Optional[str] = None
    llm_is_screen: Optional[bool] = None
    llm_confidence: Optional[float] = None
    # Calibrated P(hit) in [0,1] when the calibrated re-ranker runs; ranking key for that stage.
    # Unexamined candidates still get a probability (from det_score alone), so it is comparable
    # across examined and unexamined papers.
    hit_probability: Optional[float] = None

    @property
    def searchable_text(self) -> str:
        return " ".join(p for p in (self.title, self.abstract) if p)


# --------------------------------------------------------------------------------------
# Run metadata
# --------------------------------------------------------------------------------------
class RunMetadata(BaseModel):
    run_id: str
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: Optional[datetime] = None
    mode: str = "full"
    tool_version: str
    config_hash: str
    vocabulary_version: str
    sources: list[str] = Field(default_factory=list)
    n_queries: int = 0
    n_generated_queries: int = 0
    n_raw_records: int = 0
    n_normalized_records: int = 0
    n_candidates: int = 0
    # LLM relevance re-ranking stats (0 when the stage did not run).
    n_llm_judged: int = 0       # candidates the LLM actually read (the ambiguity band)
    n_llm_confirmed: int = 0    # judged as a T-cell screen
    n_llm_rejected: int = 0     # judged as not a target study
    # Top-N most-relevant studies (lightweight summaries), when --top-studies is requested.
    top_studies: list[dict[str, Any]] = Field(default_factory=list)
