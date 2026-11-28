"""Pydantic schemas for parsing/validating LLM outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class VocabSuggestion(BaseModel):
    term: str
    concept: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class GeneratedQuery(BaseModel):
    clauses: list[list[str]]
    rationale: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class RelevanceJudgment(BaseModel):
    relevant: Literal["true", "false", "uncertain"] | bool
    evidence_tcell: str = ""
    evidence_perturbation: str = ""
    evidence_phenotype: str = ""
    rationale: str = ""


class DedupJudgment(BaseModel):
    same_study: Literal["true", "false", "uncertain"] | bool
    relationship: str = ""
    rationale: str = ""
