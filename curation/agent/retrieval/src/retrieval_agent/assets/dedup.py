"""Candidate collection, deduplication, evidence merge, and confidence scoring.

This replaces the old "first resolver wins" behaviour. All resolvers contribute candidate
:class:`ResearchAsset` objects; :func:`merge_candidates` normalizes them, groups duplicates
across publisher / PMC / repository / preprint mirrors using several signals, merges their
evidence, picks the best download URL (keeping the rest as ``mirror_urls``), and scores
confidence from the merged evidence.
"""

from __future__ import annotations

import difflib
from typing import Iterable, Optional

from .models import ResearchAsset
from .normalize import canonical_url, filename_from_url, normalize_filename, normalize_label

# Per-source trust used both for confidence and for "best URL" selection.
_SOURCE_WEIGHT = {
    "jats": 0.95,
    "pmc_oa": 0.92,
    "crossref": 0.9,
    "publisher_api": 0.85,
    "publisher_registry": 0.8,
    "accession_miner": 0.8,
    # Direct repository file listings (resolved via the repo's own API) are authoritative.
    "zenodo": 0.88,
    "figshare": 0.85,
    "dryad": 0.85,
    # Pre-extracted open corpus (a PMC OA / NIHMS mirror); trusted, just below the live PMC API.
    "paperclip": 0.88,
    "data_availability": 0.75,
    "legacy_pipeline": 0.7,
    "landing_harvest": 0.6,
    "html": 0.55,
    "unpaywall": 0.7,
    "openalex": 0.65,
    # LLM evidence is advisory-only: the lowest non-unknown weight, so an LLM-only
    # candidate never out-ranks a deterministic resolver for best-URL or skeleton selection.
    "llm": 0.45,
    "unknown": 0.4,
}

# Order in which to prefer a download URL when several mirrors exist (best first). ``llm`` is
# deliberately absent: an advisory LLM candidate is forced to the worst rank in ``url_rank`` so it
# can never become the chosen download URL / record source over *any* deterministic resolver
# (including ones not listed here, e.g. unpaywall/openalex).
_URL_SOURCE_PRIORITY = [
    "jats", "pmc_oa", "publisher_api", "publisher_registry", "crossref",
    "zenodo", "figshare", "dryad", "paperclip", "accession_miner", "legacy_pipeline",
    "landing_harvest", "html", "unknown",
]

# Most-accessible-wins ordering (a file reachable on an open mirror IS open).
_ACCESS_PRIORITY = [
    "open", "requires_free_account", "requires_institution", "requires_authorization",
    "embargoed", "controlled_access", "not_found", "unknown",
]

# Prefer specific asset types over generic ones when a group disagrees.
_TYPE_SPECIFICITY = {
    "unknown": 0, "article": 1, "landing_page": 1, "supplement": 2,
    "source_data": 3, "extended_data": 3, "key_resources": 3,
}

# Generic/container types that an advisory LLM classification is allowed to refine.
_GENERIC_TYPES = frozenset({"unknown", "article", "landing_page", "supplement"})


def _type_rank(a: ResearchAsset) -> tuple[int, float]:
    """Rank by asset-type specificity, ties broken by source weight (higher is better)."""
    return (_TYPE_SPECIFICITY.get(a.asset_type, 5), _SOURCE_WEIGHT.get(a.source, 0.0))


def _resolve_asset_type(group: list[ResearchAsset], allow_llm_override: bool) -> str:
    """Pick the group's asset_type, honoring the LLM-precedence rule.

    Deterministic types are authoritative. An ``llm``-sourced type may only win when the
    best deterministic type is generic *and* not byte-validated — unless ``allow_llm_override``
    is set, in which case the LLM type competes on normal specificity terms.
    """
    llm_members = [a for a in group if a.source == "llm"]
    det_members = [a for a in group if a.source != "llm"]
    if not llm_members:
        return max(group, key=_type_rank).asset_type
    llm_type = max(llm_members, key=lambda a: a.confidence).asset_type
    if not det_members:
        return llm_type
    if allow_llm_override:
        return max(group, key=_type_rank).asset_type
    incumbent = max(det_members, key=_type_rank).asset_type
    incumbent_validated = any(a.validated is True for a in det_members)
    if llm_type and llm_type not in ("unknown", None) \
            and incumbent in _GENERIC_TYPES and not incumbent_validated:
        return llm_type
    return incumbent


def normalize_asset(asset: ResearchAsset) -> ResearchAsset:
    """Fill the normalized keys used for matching (idempotent)."""
    asset.canonical_url = asset.canonical_url or canonical_url(asset.url)
    asset.normalized_label = asset.normalized_label or normalize_label(asset.label)
    if not asset.normalized_filename:
        raw = filename_from_url(asset.url)
        # Only trust a filename as a dedup key if it has an extension. URLs that key the
        # file via a query param (e.g. PLOS ".../article/file?id=...s001") share the bare
        # basename "file" and must NOT be collapsed together.
        if raw and "." in raw:
            asset.normalized_filename = normalize_filename(raw)
    return asset


def _title_similar(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.92


def same_asset(a: ResearchAsset, b: ResearchAsset) -> bool:
    """Whether two candidates denote the same logical asset (any strong signal).

    Strong signals (any one suffices): identical checksum; identical accession; identical
    canonical URL; identical normalized filename; identical normalized label *and* compatible
    asset family. Title similarity only corroborates an already-shared filename/label.

    A refinement candidate (e.g. an advisory LLM classification) groups onto its parent by
    copying the parent's url / normalized label / normalized filename — not by id — so it merges
    through these same signals.
    """
    if a.checksum and b.checksum:
        return a.checksum == b.checksum  # bytes are authoritative either way
    if a.accession and b.accession:
        return a.accession.upper() == b.accession.upper()
    if a.canonical_url and b.canonical_url and a.canonical_url == b.canonical_url:
        return True
    if a.normalized_filename and b.normalized_filename and \
            a.normalized_filename == b.normalized_filename:
        return True
    if a.normalized_label and b.normalized_label and a.normalized_label == b.normalized_label:
        # Same label across mirrors (e.g. "Table S1" on PMC and on the publisher).
        return True
    if a.normalized_label and a.normalized_label == b.normalized_label and \
            _title_similar(a.title, b.title):
        return True
    return False


def confidence_from_evidence(asset: ResearchAsset) -> float:
    """Score confidence from merged evidence: best source + corroboration + validation."""
    if not asset.evidence:
        base = _SOURCE_WEIGHT.get(asset.source, 0.4)
    else:
        base = max(_SOURCE_WEIGHT.get(e.source, e.confidence) for e in asset.evidence)
    distinct_sources = {e.source for e in asset.evidence} or {asset.source}
    corroboration = 0.04 * (len(distinct_sources) - 1)
    score = base + corroboration
    if asset.validated is True:
        score += 0.05  # content-type/magic-byte validation is strong corroboration
    elif asset.validated is False:
        score = min(score, 0.4)  # we have a URL but the bytes are not what we expected
    if asset.checksum:
        score += 0.02
    return round(max(0.0, min(0.99, score)), 3)


def merge_candidates(
    candidates: Iterable[ResearchAsset],
    *,
    allow_llm_type_override: bool = False,
) -> list[ResearchAsset]:
    """Group, merge, and score candidate assets into a deduplicated list.

    ``allow_llm_type_override`` (config-driven) lets an advisory LLM asset_type compete on
    normal specificity terms; by default the LLM may only refine generic/unvalidated types.
    """
    normalized = [normalize_asset(c) for c in candidates]
    groups: list[list[ResearchAsset]] = []
    for cand in normalized:
        for group in groups:
            if any(same_asset(cand, member) for member in group):
                group.append(cand)
                break
        else:
            groups.append([cand])
    return [_merge_group(g, allow_llm_type_override) for g in groups]


def _merge_group(group: list[ResearchAsset], allow_llm_type_override: bool = False) -> ResearchAsset:
    if len(group) == 1:
        only = group[0]
        only.confidence = confidence_from_evidence(only)
        return only

    # Base record: prefer the highest source-weight candidate as the skeleton.
    base = max(group, key=lambda a: _SOURCE_WEIGHT.get(a.source, 0.0))

    # Best download URL across mirrors (by source priority, then having a file extension).
    def url_rank(a: ResearchAsset) -> tuple[int, int]:
        if a.source == "llm":
            sp = len(_URL_SOURCE_PRIORITY) + 1  # advisory: always worse than any deterministic source
        else:
            try:
                sp = _URL_SOURCE_PRIORITY.index(a.source)
            except ValueError:
                sp = len(_URL_SOURCE_PRIORITY)
        has_ext = 0 if (a.url and "." in (a.url.rsplit("/", 1)[-1])) else 1
        return (sp, has_ext)

    with_url = [a for a in group if a.url]
    best_url_asset = min(with_url, key=url_rank) if with_url else base
    primary_url = best_url_asset.url
    mirrors = []
    seen_urls = {canonical_url(primary_url)}
    for a in group:
        cu = canonical_url(a.url)
        if a.url and cu not in seen_urls:
            mirrors.append(a.url)
            seen_urls.add(cu)
    # Merge any pre-existing mirror lists.
    for a in group:
        for mu in a.mirror_urls:
            if canonical_url(mu) not in seen_urls:
                mirrors.append(mu)
                seen_urls.add(canonical_url(mu))

    # Most specific asset type wins; ties resolved by source weight. LLM-sourced types are
    # advisory and only refine generic/unvalidated incumbents (unless override is configured).
    asset_type = _resolve_asset_type(group, allow_llm_type_override)

    # Most accessible access status wins.
    def access_rank(status: str) -> int:
        try:
            return _ACCESS_PRIORITY.index(status)
        except ValueError:
            return len(_ACCESS_PRIORITY)

    access_status = min((a.access_status for a in group), key=access_rank)

    # Merge evidence (dedup identical entries by (source, locator, url)).
    merged_evidence = []
    ev_seen: set[tuple] = set()
    for a in group:
        for e in a.evidence:
            key = (e.source, e.locator, e.url, e.detail)
            if key not in ev_seen:
                ev_seen.add(key)
                merged_evidence.append(e)

    fetched = next((a for a in group if a.checksum), None)
    validated_vals = [a.validated for a in group if a.validated is not None]
    merged = ResearchAsset(
        asset_id=base.asset_id,
        parent_article_id=base.parent_article_id,
        label=_first(a.label for a in group),
        title=_first(a.title for a in group),
        asset_type=asset_type,
        url=primary_url,
        source=best_url_asset.source,
        version_id=_first(a.version_id for a in group),
        version_type=_first(a.version_type for a in group),
        file_type=_first(a.file_type for a in group),
        accession=_first(a.accession for a in group),
        access_status=access_status,
        license=_first(a.license for a in group),
        checksum=fetched.checksum if fetched else None,
        size_bytes=fetched.size_bytes if fetched else _first(a.size_bytes for a in group),
        local_path=fetched.local_path if fetched else None,
        evidence=merged_evidence,
        mirror_urls=mirrors,
        validated=(True if True in validated_vals else (False if validated_vals else None)),
        failure_reason=_first(a.failure_reason for a in group if a.validated is False),
        normalized_label=_first(a.normalized_label for a in group),
        normalized_filename=_first(a.normalized_filename for a in group),
        canonical_url=canonical_url(primary_url),
    )
    merged.confidence = confidence_from_evidence(merged)
    return merged


def _first(values: Iterable):
    for v in values:
        if v:
            return v
    return None
