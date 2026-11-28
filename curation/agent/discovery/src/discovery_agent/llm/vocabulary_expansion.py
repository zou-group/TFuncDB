"""LLM-assisted vocabulary expansion (opt-in).

Proposes synonyms/related/emerging terms per concept. Outputs are written to
``outputs/reports/vocabulary_suggestions/`` (versioned, reviewable) and never merged into the
curated ``config/concepts.yaml`` automatically.
"""

from __future__ import annotations

import json
from typing import Optional

from .client import LLMClient
from .parsing import extract_json
from .prompts import VOCABULARY_EXPANSION_SYSTEM
from .schemas import VocabSuggestion


def suggest_terms(
    concept: str,
    existing_terms: list[str],
    client: LLMClient,
    vocabulary_version: Optional[str] = None,
) -> list[VocabSuggestion]:
    """Return LLM-proposed new terms for one concept bucket (deduplicated against existing)."""
    user = json.dumps(
        {"concept": concept, "existing_terms": existing_terms}, sort_keys=True
    )
    result = client.complete_json(
        system=VOCABULARY_EXPANSION_SYSTEM,
        user=user,
        cache_namespace="llm_vocab_expansion",
        cache_parts=(concept, vocabulary_version or ""),
    )
    suggestions: list[VocabSuggestion] = []
    raw = extract_json(result.get("text"))
    if not isinstance(raw, list):
        return suggestions
    existing_lower = {t.lower() for t in existing_terms}
    for item in raw:
        try:
            s = VocabSuggestion.model_validate(item)
        except Exception:  # noqa: BLE001
            continue
        if s.term.lower() not in existing_lower:
            suggestions.append(s)
    return suggestions
