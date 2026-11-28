"""Deterministic query planning.

Stage 1 (here) generates reproducible queries from curated vocabularies and the configured
query families. Stage 2 (LLM-assisted expansion) lives in ``llm/query_expansion.py`` and is
opt-in; it appends provenance-tagged generated queries to this baseline.
"""

from __future__ import annotations

import hashlib
from typing import Optional

from .config import Config
from .models import Query


def _query_id(family: str, clauses: list[list[str]]) -> str:
    """Stable ID derived from the conceptual content (order-insensitive within clauses)."""
    canonical = [sorted(t.lower() for t in clause) for clause in clauses]
    blob = family + "|" + "||".join(",".join(c) for c in canonical)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]
    return f"{family}:{digest}"


def _family_anchors(cfg: Config, family: dict) -> dict[str, list[str]]:
    """Resolve the anchor terms for each concept in a family.

    Uses the family's explicit per-concept lists if present, otherwise the plan-level
    ``anchors`` defaults.
    """
    default_anchors = cfg.query_plan.get("anchors", {})
    resolved: dict[str, list[str]] = {}
    for concept in family["concepts"]:
        explicit = family.get(f"{concept}_terms")
        if explicit:
            resolved[concept] = list(explicit)
        else:
            resolved[concept] = list(default_anchors.get(concept, []))
        if not resolved[concept]:
            # Fall back to the curated vocabulary if no anchors were configured.
            resolved[concept] = cfg.concept_terms(concept)[:4]
    return resolved


def build_queries(cfg: Config, max_queries: Optional[int] = None) -> list[Query]:
    """Build the deterministic baseline query set.

    Each family contributes the cross-product of its per-concept anchor terms: one query per
    combination, where each query is the AND of single-term clauses. (Richer OR-grouped
    clauses are produced by the optional LLM expansion stage.)
    """
    queries: list[Query] = []
    seen_ids: set[str] = set()

    for family in cfg.query_plan["families"]:
        anchors = _family_anchors(cfg, family)
        concepts = family["concepts"]

        # Cross-product across concepts; each picked term becomes a one-term clause.
        combos: list[list[str]] = [[]]
        for concept in concepts:
            combos = [combo + [term] for combo in combos for term in anchors[concept]]

        for combo in combos:
            clauses = [[term] for term in combo]
            qid = _query_id(family["id"], clauses)
            if qid in seen_ids:
                continue
            seen_ids.add(qid)
            queries.append(
                Query(
                    query_id=qid,
                    family=family["id"],
                    clauses=clauses,
                    origin="curated",
                    vocabulary_version=cfg.vocabulary_version,
                )
            )

    # Deterministic ordering: by family then query_id, so smoke-mode truncation is stable.
    queries.sort(key=lambda q: (q.family, q.query_id))
    if max_queries is not None:
        queries = queries[:max_queries]
    return queries
