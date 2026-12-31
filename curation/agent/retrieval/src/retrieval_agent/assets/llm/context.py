"""Deterministic, versioned context bundles for the LLM stages, plus the grounding guard.

A *context bundle* is the exact, reproducible input handed to an LLM stage: a bounded corpus
slice plus the structured items the stage reasons over. Bundles are hashed (``context_hash``)
so the cache key and provenance pin to byte-identical inputs — re-running a study makes zero
API calls and reproduces the same outputs.

The grounding guard enforces the anti-hallucination rule: an LLM may not introduce a URL,
accession, or quote that is not present in the supplied corpus. Matching is normalization-aware
(whitespace/punctuation/case folding, light OCR tolerance), not literal substring matching.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

CONTEXT_VERSION = "ctx-v1"


@dataclass
class ContextBundle:
    """One stage's reproducible input. ``payload`` is the structured, JSON-serializable body."""

    stage: str
    context_version: str = CONTEXT_VERSION
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def context_hash(self) -> str:
        import json
        blob = json.dumps(
            {"stage": self.stage, "v": self.context_version, "payload": self.payload},
            sort_keys=True, separators=(",", ":"), default=str,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def clip_corpus(text: str, max_chars: int) -> str:
    """Bound a corpus slice deterministically (head + tail keeps methods and availability)."""
    if not text or len(text) <= max_chars:
        return text or ""
    head = max_chars * 2 // 3
    tail = max_chars - head
    return text[:head] + "\n...[truncated]...\n" + text[-tail:]


# --------------------------------------------------------------------------------------
# Grounding guard
# --------------------------------------------------------------------------------------
# OCR / PDF homoglyph folding applied to identifiers before comparison.
_OCR_FOLD = str.maketrans({"l": "1", "I": "1", "|": "1", "O": "0", "o": "0"})
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _norm_text(s: str) -> str:
    """Lowercase and collapse all non-alphanumeric runs to a single space."""
    return _NON_ALNUM.sub(" ", (s or "").lower()).strip()


def _norm_ident(s: str) -> str:
    """Aggressive normalization for accession/URL grounding (drop all separators + OCR fold)."""
    return _NON_ALNUM.sub("", (s or "").lower()).translate(_OCR_FOLD)


def grounds_identifier(identifier: str, corpus: str) -> bool:
    """True if ``identifier`` (accession/URL) appears in ``corpus`` modulo normalization/OCR.

    Tolerates whitespace/punctuation splits ('GSE 12 3456'), case, and l/1, O/0 distortions.
    """
    if not identifier or not corpus:
        return False
    needle = _norm_ident(identifier)
    if len(needle) < 4:  # too short to ground safely
        return False
    return needle in _norm_ident(corpus)


def grounds_quote(quote: str, corpus: str, *, min_overlap: float = 0.6) -> bool:
    """True if a grounding quote is supported by the corpus.

    First tries a normalized-substring match; falls back to token-overlap (>= ``min_overlap``)
    so OCR noise or minor paraphrase of a short span still grounds. An empty quote grounds
    trivially (the model declared it relied on the candidate's own label/filename).
    """
    if not quote:
        return True
    nq = _norm_text(quote)
    nc = _norm_text(corpus)
    if not nq:
        return True
    if not nc:
        return False
    if nq in nc:
        return True
    q_tokens = [t for t in nq.split() if len(t) > 2]
    if not q_tokens:
        return nq in nc
    c_tokens = set(nc.split())
    hit = sum(1 for t in q_tokens if t in c_tokens)
    return (hit / len(q_tokens)) >= min_overlap
