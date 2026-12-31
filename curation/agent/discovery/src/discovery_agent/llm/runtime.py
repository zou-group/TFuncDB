"""Runtime glue between the deterministic pipeline and the LLM layer.

This module owns the decision of *whether* to call the LLM and builds a configured
:class:`LLMClient` from the loaded config. It is deliberately fail-safe: any missing
dependency, missing API key, or runtime error degrades to a no-op so the deterministic
baseline always runs unchanged.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from ..cache import Cache
from ..config import Config
from ..logging_utils import JsonlLogger, get_logger
from ..models import Query
from .client import LLMClient
from .query_expansion import expand_queries
from .prompts import PROMPT_VERSION


def query_expansion_enabled(cfg: Config, override: Optional[bool] = None) -> bool:
    """Resolve whether LLM query expansion should run.

    ``override`` (from the CLI) wins when set; otherwise the config default is used.
    """
    if override is not None:
        return override
    return cfg.llm_feature_enabled("query_expansion")


def api_key_present(cfg: Config) -> bool:
    """True if the configured Anthropic API key env var is set and non-empty."""
    return bool(os.environ.get(cfg.llm_api_key_env, "").strip())


_UNSET = object()


def build_client(
    cfg: Config,
    cache: Optional[Cache] = None,
    decision_log: Optional[JsonlLogger] = None,
    model: Optional[str] = None,
    thinking: Any = _UNSET,
    effort: Any = _UNSET,
) -> LLMClient:
    """Construct an :class:`LLMClient` from the loaded LLM config (no network yet).

    ``model`` overrides the global ``model.name`` for a single stage (e.g. Haiku for the cheap
    relevance classification) while inheriting all other model settings. ``thinking``/``effort``
    likewise override per-stage — important because the ``effort`` parameter 400s on Haiku 4.5,
    and a simple JSON-classification stage needs neither thinking nor effort. Pass
    ``thinking=""`` / ``effort=""`` (or any non-``"adaptive"`` / falsy value) to omit them.
    """
    model_cfg = cfg.llm_model_config()
    budget = cfg.llm_budget()
    th = model_cfg.get("thinking", "adaptive") if thinking is _UNSET else thinking
    ef = model_cfg.get("effort", "medium") if effort is _UNSET else effort
    return LLMClient(
        model=str(model or model_cfg.get("name", "claude-opus-4-8")),
        api_key_env=str(model_cfg.get("api_key_env", "ANTHROPIC_API_KEY")),
        max_tokens=int(model_cfg.get("max_tokens", 4096)),
        thinking=str(th),
        effort=str(ef),
        prompt_version=cfg.llm_prompt_version or PROMPT_VERSION,
        cache=cache,
        decision_log=decision_log,
        max_tokens_budget=budget.get("max_query_expansion_tokens"),
    )


def rerank_with_llm_if_enabled(
    cfg: Config,
    candidates: list,
    *,
    cache: Optional[Cache] = None,
    decision_log: Optional[JsonlLogger] = None,
    override: Optional[bool] = None,
    model_override: Optional[str] = None,
    force_fresh: bool = False,
) -> tuple[list, dict]:
    """Calibrated LLM re-ranking of the relevance *ambiguity band*.

    Only candidates whose deterministic score is uncertain (the scorer's ambiguity band, widened
    by configured margins) are read by the LLM; the verdict then feeds a calibrated ``P(hit)``
    that re-ranks *all* candidates on one scale (see :mod:`.calibration`). Opt-in (config
    ``features.relevance_classifier.enabled`` or ``override``) and fail-safe: with no key / SDK /
    on error the deterministic ranking is returned unchanged.

    Returns ``(candidates, stats)`` where ``stats`` has ``judged``/``confirmed``/``rejected``.
    """
    from .calibration import load_model
    from .relevance_classify import (
        apply_calibrated_rank,
        classify_candidates,
        select_ambiguity_band,
    )

    log = get_logger()
    stats = {"judged": 0, "confirmed": 0, "rejected": 0}
    feat = (cfg.llm.get("features", {}) or {}).get("relevance_classifier", {}) or {}
    enabled = override if override is not None else bool(feat.get("enabled", False))
    if not enabled:
        return candidates, stats
    if not api_key_present(cfg):
        log.info("LLM rerank enabled but no %s set — keeping deterministic ranking.",
                 cfg.llm_api_key_env)
        return candidates, stats

    band_cfg = (cfg.relevance_rules.get("ambiguity_band", {}) or {})
    band = select_ambiguity_band(
        candidates,
        low=float(band_cfg.get("low", 5.0)),
        high=float(band_cfg.get("high", 10.0)),
        low_margin=float(feat.get("band_low_margin", 1.0)),
        high_margin=float(feat.get("band_high_margin", 2.0)),
        max_examined=int(feat.get("max_examined", 200)),
    )
    if not band:
        log.info("LLM rerank: no candidates in the ambiguity band — keeping deterministic ranking.")
        return candidates, stats

    items = [
        {"ref": c.candidate_id, "title": c.title or "", "abstract": getattr(c, "abstract", "") or ""}
        for c in band
    ]
    # force_fresh: bypass both cache layers so the LLM genuinely reads each title+abstract
    # (used for benchmarking — otherwise a replay is served from cache with no API call).
    llm_cache = None if force_fresh else cache
    model = model_override or feat.get("model") or None
    # Classification needs no thinking/effort; effort also 400s on Haiku 4.5. Config can
    # re-enable per stage, but the default omits both (cheaper + works on every model).
    th = feat.get("thinking", "")
    ef = feat.get("effort", "")
    try:
        client = build_client(cfg, cache=llm_cache, decision_log=decision_log, model=model,
                              thinking=th, effort=ef)
        judgments = classify_candidates(
            items, client, cache=llm_cache, exemplar_titles=cfg.exemplar_titles(),
            batch_size=int(feat.get("batch_size", 30)),
            abstract_chars=int(feat.get("abstract_chars", 600)),
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("LLM rerank failed (%s) — keeping deterministic ranking.", exc)
        return candidates, stats

    model = load_model(cfg)
    confirmed, rejected = apply_calibrated_rank(candidates, judgments, model)
    stats = {"judged": len(judgments), "confirmed": confirmed, "rejected": rejected}
    log.info("LLM rerank: examined %d ambiguity-band candidates (%d confirmed, %d rejected).",
             stats["judged"], confirmed, rejected)
    return candidates, stats


def _anchor_vocabulary(cfg: Config) -> dict[str, list[str]]:
    """Curated anchor terms per core concept, passed to the LLM as grounding context."""
    anchors: dict[str, list[str]] = {}
    for concept in ("tcell", "perturbation", "phenotype"):
        try:
            anchors[concept] = cfg.concept_terms(concept)
        except Exception:  # noqa: BLE001 - concept bucket optional/absent
            continue
    return anchors


def expand_queries_if_enabled(
    cfg: Config,
    baseline: list[Query],
    *,
    cache: Optional[Cache] = None,
    decision_log: Optional[JsonlLogger] = None,
    override: Optional[bool] = None,
    max_generated: Optional[int] = None,
    use_exemplars: bool = False,
) -> list[Query]:
    """Return LLM-generated queries to append to ``baseline`` (empty list if LLM is off/unavailable).

    When ``use_exemplars`` is set, confirmed-study titles from config are injected into the
    prompt as in-context-learning examples. Fail-safe: if expansion is disabled, no key is
    present, the SDK is missing, or the call errors, this returns ``[]`` and the caller
    proceeds with the deterministic baseline.
    """
    log = get_logger()
    if not query_expansion_enabled(cfg, override):
        return []
    if not api_key_present(cfg):
        log.info("LLM query expansion enabled but no %s set — skipping (deterministic only).",
                 cfg.llm_api_key_env)
        return []

    budget = cfg.llm_budget()
    cap = max_generated if max_generated is not None else int(budget.get("max_generated_queries", 50))
    exemplars = cfg.exemplar_titles() if use_exemplars else None
    if use_exemplars and not exemplars:
        log.info("ICL requested but no exemplar_studies configured — running plain LLM expansion.")

    try:
        client = build_client(cfg, cache=cache, decision_log=decision_log)
        generated = expand_queries(
            baseline=baseline,
            anchors=_anchor_vocabulary(cfg),
            client=client,
            max_generated=cap,
            vocabulary_version=cfg.vocabulary_version,
            exemplars=exemplars,
        )
    except Exception as exc:  # noqa: BLE001 - never let LLM failure abort a run
        log.warning("LLM query expansion failed (%s) — continuing with deterministic baseline.", exc)
        return []

    # Drop any generated query whose conceptual content duplicates the baseline.
    seen = {q.query_id for q in baseline}
    unique = [q for q in generated if q.query_id not in seen]
    log.info("LLM query expansion produced %d generated queries (%d new).",
             len(generated), len(unique))
    return unique
