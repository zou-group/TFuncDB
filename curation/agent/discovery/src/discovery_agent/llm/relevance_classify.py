"""LLM relevance re-ranking: read each top candidate's title+abstract and judge whether it is
a genetic screen in T cells, then adjust ranking.

Cost-controlled by design: only the lexical top-N candidates are classified, requests are
batched, every judgment is cached per candidate content (zero-cost replay), and the LLMClient
token budget bounds spend. Fully opt-in and fail-safe — any error or missing key leaves the
deterministic ranking untouched.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Optional

from ..cache import Cache
from ..logging_utils import JsonlLogger, get_logger
from .client import LLMBudgetExceeded, LLMClient
from .parsing import extract_json
from .prompts import SCREEN_RELEVANCE_SYSTEM

_NS = "llm_relevance"


def _content_hash(title: str, abstract: str, abstract_chars: int) -> str:
    blob = f"{(title or '').strip()}\n{(abstract or '')[:abstract_chars].strip()}"
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


def _chunks(seq: list, n: int) -> Iterable[list]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _classify_batch(
    batch: list[dict], client: LLMClient, exemplar_titles: list[str], abstract_chars: int
) -> dict[str, dict]:
    """One LLM call for a batch; returns {ref: judgment}. Empty dict on any failure."""
    user = json.dumps(
        {
            "calibration_positive_titles": exemplar_titles[:25],
            "papers": [
                {"ref": it["ref"], "title": it.get("title") or "",
                 "abstract": (it.get("abstract") or "")[:abstract_chars]}
                for it in batch
            ],
        },
        sort_keys=True,
    )
    result = client.complete_json(
        system=SCREEN_RELEVANCE_SYSTEM, user=user,
        cache_namespace="llm_relevance_batch",
    )
    raw = extract_json(result.get("text"))
    out: dict[str, dict] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("ref") is not None:
                out[str(item["ref"])] = item
    return out


def classify_candidates(
    items: list[dict],
    client: LLMClient,
    *,
    cache: Optional[Cache] = None,
    exemplar_titles: Optional[list[str]] = None,
    batch_size: int = 20,
    abstract_chars: int = 600,
) -> dict[str, dict]:
    """Return {candidate_id: judgment} for ``items`` ({ref,title,abstract}).

    Per-candidate cached on content so replays cost nothing; uncached items are classified in
    batches until the budget is hit (after which remaining items are left unjudged).
    """
    log = get_logger()
    exemplar_titles = exemplar_titles or []
    results: dict[str, dict] = {}
    uncached: list[dict] = []
    for it in items:
        key = None
        if cache is not None:
            key = cache.make_key(client.model, client.prompt_version, "screen_rel",
                                 _content_hash(it.get("title", ""), it.get("abstract", ""), abstract_chars))
            hit = cache.get(_NS, key)
            if hit is not None:
                results[it["ref"]] = hit
                continue
        it["_key"] = key
        uncached.append(it)

    for batch in _chunks(uncached, batch_size):
        try:
            judged = _classify_batch(batch, client, exemplar_titles, abstract_chars)
        except LLMBudgetExceeded:
            log.info("LLM relevance budget reached — leaving %d candidates unjudged.", len(uncached))
            break
        except Exception as exc:  # noqa: BLE001
            log.warning("LLM relevance batch failed (%s) — skipping batch.", exc)
            judged = {}
        for it in batch:
            j = judged.get(str(it["ref"]))
            if j is None:
                continue
            results[it["ref"]] = j
            if cache is not None and it.get("_key"):
                cache.set(_NS, it["_key"], j)
    return results


def select_ambiguity_band(
    candidates,
    *,
    low: float,
    high: float,
    low_margin: float = 1.0,
    high_margin: float = 2.0,
    max_examined: int = 200,
):
    """Pick the candidates worth an LLM read: the scorer's ambiguity band, widened by margins.

    Examining the *band* (not the global top-N) spends tokens only where the deterministic score
    is uncertain enough that reading the abstract can flip the decision. Confident high-band hits
    and near-certain low-band misses are skipped. Returned highest-score-first, capped.
    """
    lo = low - low_margin
    hi = high + high_margin
    band = [c for c in candidates if lo <= c.relevance_score < hi]
    band.sort(key=lambda c: (-c.relevance_score, c.candidate_id))
    return band[:max_examined]


def apply_calibrated_rank(candidates, judgments: dict[str, dict], model) -> tuple[int, int]:
    """Attach LLM verdicts, compute a calibrated P(hit) for *every* candidate, re-sort.

    Returns ``(n_confirmed, n_rejected)`` over the judged candidates. Unexamined candidates keep
    no LLM term, so they rank on calibrated deterministic score alone — comparable to examined
    ones. Deterministic scores are never mutated.
    """
    from .calibration import predict, verdict

    confirmed = rejected = 0
    for c in candidates:
        j = judgments.get(c.candidate_id)
        if j:
            c.llm_relevant = j.get("relevant")
            c.llm_is_screen = bool(j.get("is_screen"))
            conf = j.get("confidence")
            c.llm_confidence = float(conf) if isinstance(conf, (int, float)) else None
            v = verdict(j)
            if v is True:
                confirmed += 1
            elif v is False:
                rejected += 1
        c.hit_probability = round(predict(model, c), 6)
    candidates.sort(key=lambda c: (-(c.hit_probability or 0.0), c.candidate_id))
    return confirmed, rejected
