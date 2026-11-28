"""Retrieval manifest assembly + status computation.

The manifest is the machine-readable output of the retrieval stage, consumed by downstream
extraction/curation. :func:`build_manifest` stitches the deduplicated assets, versions, data-
availability record, expected inventory, gaps, and screen-check into a :class:`RetrievalManifest`
and computes an overall ``status`` from the gaps + validation outcomes.
"""

from __future__ import annotations

from typing import Iterable, Optional

from .models import (
    ArticleVersion,
    AssetGap,
    DataAvailability,
    ExpectedInventory,
    ManifestStatus,
    ResearchAsset,
    RetrievalManifest,
)


def compute_status(
    assets: list[ResearchAsset],
    gaps: list[AssetGap],
    expected: ExpectedInventory,
    screen_check: Optional[dict],
    conflicts: Optional[list] = None,
) -> ManifestStatus:
    """Derive the overall retrieval status (see docs/DESIGN.md "retrieval statuses")."""
    if not assets:
        return "failed"
    validation_failures = sum(1 for a in assets if a.validated is False)
    label_gaps = [g for g in gaps if g.missing_label]
    high_gaps = [g for g in gaps if g.severity == "high"]
    type_gaps = [g for g in gaps if g.missing_asset_type]
    screen_warn = bool(screen_check and screen_check.get("warnings"))

    if validation_failures:
        # We have URLs that didn't validate to real files — a human should look.
        return "needs_manual_review"
    if high_gaps or label_gaps or screen_warn:
        return "partial"
    if type_gaps:
        return "likely_complete"
    # No gaps. If we never established an expectation, we can't claim completeness.
    if expected.expected_min_count is None and not expected.expected_labels:
        return "likely_complete"
    return "complete"


def build_manifest(
    *,
    article_id: str,
    doi: Optional[str] = None,
    pmid: Optional[str] = None,
    pmcid: Optional[str] = None,
    title: Optional[str] = None,
    assets: Iterable[ResearchAsset],
    versions: Iterable[ArticleVersion] = (),
    data_availability: Optional[DataAvailability] = None,
    expected_inventory: Optional[ExpectedInventory] = None,
    gaps: Iterable[AssetGap] = (),
    screen_check: Optional[dict] = None,
    extra_warnings: Iterable[str] = (),
) -> RetrievalManifest:
    assets = list(assets)
    gaps = list(gaps)
    expected = expected_inventory or ExpectedInventory()

    warnings: list[str] = list(extra_warnings)
    if screen_check:
        warnings.extend(screen_check.get("warnings", []))
    for c in expected.conflicts:
        warnings.append(f"expected-inventory conflict: {c}")
    # Surface controlled/embargoed assets explicitly (they are not failures, but matter).
    for a in assets:
        if a.access_status in ("controlled_access", "embargoed", "requires_authorization"):
            warnings.append(f"asset '{a.label or a.accession or a.url}' is {a.access_status}")

    status = compute_status(assets, gaps, expected, screen_check)

    # Strip the internal _label_sources bookkeeping entry from evidence_sources before output.
    clean_sources = [e for e in expected.evidence_sources if "_label_sources" not in e]
    expected_out = expected.model_copy(update={"evidence_sources": clean_sources})

    return RetrievalManifest(
        article_id=article_id, doi=doi, pmid=pmid, pmcid=pmcid, title=title,
        versions=list(versions), assets=assets, data_availability=data_availability,
        expected_inventory=expected_out, gaps=gaps, status=status,
        warnings=warnings, screen_check=screen_check,
    )
