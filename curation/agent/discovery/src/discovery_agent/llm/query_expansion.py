"""LLM-assisted query expansion (Stage 2 of query planning).

Opt-in. Produces provenance-tagged generated queries appended to the deterministic baseline,
capped by the configured query budget. Each generated query is cached, logged, and marked
``origin="generated"`` so it is distinguishable and reproducible.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Optional

from ..models import Query
from .client import LLMClient
from .parsing import extract_json
from .prompts import QUERY_EXPANSION_SYSTEM
from .schemas import GeneratedQuery


def _query_id(family: str, clauses: list[list[str]]) -> str:
    canonical = [sorted(t.lower() for t in clause) for clause in clauses]
    blob = family + "|" + "||".join(",".join(c) for c in canonical)
    return f"{family}:gen:{hashlib.sha1(blob.encode('utf-8')).hexdigest()[:10]}"


def expand_queries(
    baseline: list[Query],
    anchors: dict[str, list[str]],
    client: LLMClient,
    max_generated: int = 50,
    family: str = "llm_expansion",
    vocabulary_version: Optional[str] = None,
    exemplars: Optional[list[str]] = None,
) -> list[Query]:
    """Generate additional queries from the baseline + anchor vocabulary.

    When ``exemplars`` (titles of confirmed-relevant studies) are supplied, they are added to
    the prompt as in-context-learning examples so the model can mine real domain terminology
    and generalize. Their presence changes the prompt (and thus the cache key), so ICL and
    non-ICL expansions never collide. Returns only the *new* generated queries.
    """
    payload: dict = {
        "baseline_queries": [q.clauses for q in baseline[:20]],
        "anchors": anchors,
        "instructions": "Propose semantically-equivalent and broader query variants.",
    }
    if exemplars:
        payload["confirmed_relevant_study_titles"] = exemplars
        payload["instructions"] = (
            "These confirmed_relevant_study_titles are real positive examples of the studies "
            "we want to find. Learn the domain vocabulary, phenotypes, screen modalities, and "
            "phrasing from them, then propose semantically-equivalent and broader query "
            "variants that would retrieve similar studies. Do NOT just restate the examples."
        )
    user = json.dumps(payload, sort_keys=True)
    result = client.complete_json(
        system=QUERY_EXPANSION_SYSTEM,
        user=user,
        cache_namespace="llm_query_expansion",
        cache_parts=(vocabulary_version or "", family, "icl" if exemplars else "base"),
    )

    generated: list[Query] = []
    raw = extract_json(result.get("text"))
    if not isinstance(raw, list):
        return generated

    now = datetime.now(timezone.utc)
    for item in raw[:max_generated]:
        try:
            parsed = GeneratedQuery.model_validate(item)
        except Exception:  # noqa: BLE001 - skip malformed suggestions
            continue
        qid = _query_id(family, parsed.clauses)
        generated.append(
            Query(
                query_id=qid,
                family=family,
                clauses=parsed.clauses,
                origin="generated",
                prompt_version=client.prompt_version,
                model=client.model,
                generated_at=now,
                approved=False,  # generated queries require review before production use
                vocabulary_version=vocabulary_version,
            )
        )
    return generated


def vocabulary_expansion_stub() -> None:
    """Placeholder for LLM vocabulary expansion (see prompts.VOCABULARY_EXPANSION_SYSTEM)."""
    raise NotImplementedError("Vocabulary expansion is configured but not enabled in the MVP.")
