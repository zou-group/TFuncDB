"""Stage A — LLM asset role classification (the pilot stage).

For each refinable candidate (a generic/unknown asset, not already a specific screen role), the
LLM proposes a controlled-vocabulary ``asset_type`` grounded in the article text. Each accepted
classification is emitted as an *advisory* ``ResearchAsset`` candidate that reuses the parent's
``asset_id`` (so it merges onto the original in ``merge_candidates``) and carries an
``AssetEvidence(source="llm")``. The deterministic precedence rule in ``dedup`` then decides
whether the refinement actually wins — it only upgrades generic, unvalidated incumbents.

One batched call per study classifies all refinable candidates at once (budget-friendly).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..models import ASSET_TYPES, AssetEvidence, ResearchAsset
from . import prompts
from .context import ContextBundle, clip_corpus, grounds_quote
from .schemas import AssetClassificationResult

# Roles that are already specific enough that the LLM should not be asked to relabel them.
_SPECIFIC_ROLES = frozenset({
    "screen_library", "guide_level_result", "gene_level_result", "sc_count_matrix",
    "guide_assignment", "cell_metadata", "raw_data_accession", "processed_data_accession",
    "sequencing_accession", "code_repository", "code_repo", "protocol_repository",
    "protocol_repo", "clinical_trial",
})

_MAX_CANDIDATES = 60  # bound the prompt; deterministic head selection


def _refinable(a: ResearchAsset) -> bool:
    return a.source != "llm" and a.asset_type not in _SPECIFIC_ROLES


def _descriptor(idx: int, a: ResearchAsset) -> str:
    bits = [f"label={a.label!r}" if a.label else "",
            f"title={a.title!r}" if a.title else "",
            f"file={a.normalized_filename or a.file_type!r}" if (a.normalized_filename or a.file_type) else "",
            f"url={a.url}" if a.url else "",
            f"current_type={a.asset_type}"]
    return f"{idx}: " + " | ".join(b for b in bits if b)


def classify_assets(
    client,
    study,
    candidates: list[ResearchAsset],
    corpus: str,
    section_text: str = "",
    snippet_dir: Optional[Path] = None,
) -> list[ResearchAsset]:
    """Return advisory LLM classification candidates (one per accepted refinement)."""
    if not client or not client.enabled or "classify" not in client.stages:
        return []

    targets = [a for a in candidates if _refinable(a)][:_MAX_CANDIDATES]
    if not targets:
        return []

    full_text = f"{corpus}\n{section_text}".strip()
    corpus_slice = clip_corpus(full_text, client.max_corpus_chars)
    descriptor_lines = "\n".join(_descriptor(i, a) for i, a in enumerate(targets))
    vocab = ", ".join(sorted(ASSET_TYPES))

    bundle = ContextBundle(stage="classify", payload={
        "model": client.model,
        "candidates": [_descriptor(i, a) for i, a in enumerate(targets)],
        "corpus": corpus_slice,
    })
    user = prompts.build_classify_user(vocab=vocab, corpus=corpus_slice, candidates=descriptor_lines)

    result = client.complete_structured(
        stage="classify",
        prompt_version=prompts.CLASSIFY_PROMPT_VERSION,
        context_version=bundle.context_version,
        context_hash=bundle.context_hash,
        system=prompts.CLASSIFY_SYSTEM,
        user=user,
        schema=AssetClassificationResult,
        study_id=study.study_id,
        snippet_dir=snippet_dir,
    )
    if result is None:
        return []

    out: list[ResearchAsset] = []
    for item in result.items:
        if item.index < 0 or item.index >= len(targets):
            continue
        atype = item.asset_type if item.asset_type in ASSET_TYPES else "unknown"
        if atype == "unknown":
            continue  # no useful refinement
        parent = targets[item.index]
        # Grounding guard: a non-empty quote must be supported by the source text.
        if not grounds_quote(item.grounding_quote, full_text):
            continue
        conf = max(0.0, min(0.95, float(item.confidence)))
        out.append(ResearchAsset(
            asset_id=parent.asset_id,                 # reuse parent id so it merges onto the original
            parent_article_id=parent.parent_article_id,
            label=parent.label, title=parent.title,
            asset_type=atype, source="llm",
            url=parent.url, file_type=parent.file_type, accession=parent.accession,
            access_status=parent.access_status,
            confidence=conf,
            evidence=[AssetEvidence(
                source="llm",
                detail=f"{client.model}:{prompts.CLASSIFY_PROMPT_VERSION}",
                locator="classify",
                snippet=(item.grounding_quote or item.rationale)[:300],
                confidence=conf,
            )],
            canonical_url=parent.canonical_url,
            normalized_label=parent.normalized_label,
            normalized_filename=parent.normalized_filename,
        ))
    return out
