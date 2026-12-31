"""Expected-inventory construction and gap detection.

Instead of a single expected *count*, we build an :class:`ExpectedInventory` of expected
*labels* and *asset types* from every available evidence source (Crossref components, JATS
``<supplementary-material>``, landing-page lists, PDF/article text mentions, captions, Data/
Code Availability, the accession miner). When sources disagree on how many items exist (e.g.
Crossref says 2 components but the HTML lists 6) we record the conflict and let the *richer*
source set ``expected_min_count`` — never assume the smaller source is complete.

Gap detection is then ``expected - fetched`` over normalized labels and asset types.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from .models import AssetGap, ExpectedInventory, ResearchAsset
from .normalize import normalize_label, parent_label

# Text mentions of supplementary items: "Table S1", "Supplementary Table 2", "Data S1",
# "Figure S3a", "Extended Data Fig 4", "Movie S2", "mmc3". A bare "Figure 3" (main figure,
# no "S") is intentionally NOT matched.
_MENTION_RE = re.compile(
    r"\b(?:"
    r"(?:supp(?:l(?:ementary|emental)?)?\.?\s+|extended\s+data\s+|source\s+data\s+)"
    r"(?:table|figure|fig\.?|data|movie|video|dataset|note|file|appendix)\s*s?\s*\d+[a-z]?"
    r"|(?:table|figure|fig\.?|data|movie|video|dataset|note|file|appendix)\s*s\s*\d+[a-z]?"
    r"|mmc\d+"
    r")\b",
    re.IGNORECASE,
)


def extract_label_mentions(text: str) -> set[str]:
    """Return the set of normalized supplement labels mentioned in ``text``.

    A figure-panel mention ("Extended Data Fig. 1a") counts as its whole figure ("extdatafigs1"):
    panels are never separate files.
    """
    out: set[str] = set()
    if not text:
        return out
    for m in _MENTION_RE.finditer(text):
        norm = normalize_label(m.group(0))
        if norm:
            out.add(parent_label(norm) or norm)
    return out


# A figure caption at the start of a line ("Extended Data Fig. 3 | ...", "## Extended Data Fig. 6 |",
# "Supplementary Figure 2. ...", "Figure S4: ..."). A caption in a retrieved document means the
# figure itself is in that document: Nature-family papers print every Extended Data figure in the
# article PDF and never offer them as separate files.
_CAPTION_RE = re.compile(
    r"^[\s#>*_]*(?:"
    r"(?P<ext>extended\s+data\s+fig(?:ure)?\.?\s*)"
    r"|(?:supp(?:l(?:ementary|emental)?)?\.?\s+fig(?:ure)?\.?\s*s?\s*)"
    r"|(?:fig(?:ure)?\.?\s*s\s*)"
    r")(?P<num>\d+)\s*[|:.]",
    re.IGNORECASE | re.MULTILINE,
)


def embedded_figure_labels(text: str) -> set[str]:
    """Normalized labels of supplementary / Extended Data figures whose caption appears in ``text``."""
    out: set[str] = set()
    for m in _CAPTION_RE.finditer(text or ""):
        stem = "extdatafigs" if m.group("ext") else "figs"
        out.add(f"{stem}{int(m.group('num'))}")
    return out


@dataclass
class Contribution:
    """One evidence source's view of what should exist."""

    source: str
    labels: set[str] = field(default_factory=set)
    asset_types: set[str] = field(default_factory=set)
    count: Optional[int] = None
    weight: float = 0.5  # how authoritative this source is for completeness


# How much we trust each source to *enumerate* the full set (for conflict resolution).
_SOURCE_WEIGHT = {
    "jats": 0.95,
    "landing_harvest": 0.8,
    "html": 0.75,
    "publisher_registry": 0.8,
    "crossref": 0.6,  # Crossref components are notoriously incomplete
    "pdf_text": 0.7,
    "caption": 0.85,
    "data_availability": 0.7,
    "accession_miner": 0.7,
}


def build_expected_inventory(contributions: Iterable[Contribution]) -> ExpectedInventory:
    """Merge per-source contributions into one ExpectedInventory, recording conflicts."""
    contributions = list(contributions)
    ei = ExpectedInventory()
    label_sources: dict[str, set[str]] = {}

    counts_by_source: dict[str, int] = {}
    for c in contributions:
        ei.expected_labels |= c.labels
        ei.expected_asset_types |= c.asset_types
        for lbl in c.labels:
            label_sources.setdefault(lbl, set()).add(c.source)
        effective_count = c.count if c.count is not None else (len(c.labels) or None)
        if effective_count:
            counts_by_source[c.source] = max(counts_by_source.get(c.source, 0), effective_count)
        ei.evidence_sources.append({
            "source": c.source, "n_labels": len(c.labels),
            "asset_types": sorted(c.asset_types), "count": effective_count,
        })

    # expected_min_count: the maximum across sources OR the number of distinct labels —
    # whichever is larger (richer source wins; the union of labels can exceed any single count).
    candidate_counts = list(counts_by_source.values()) + [len(ei.expected_labels)]
    ei.expected_min_count = max(candidate_counts) if any(candidate_counts) else None

    # Record count conflicts (sources disagreeing materially on cardinality).
    if counts_by_source:
        richest = max(counts_by_source.values())
        for source, count in counts_by_source.items():
            if count < richest:
                ei.conflicts.append({
                    "type": "count_mismatch", "source": source, "count": count,
                    "richer_count": richest,
                    "resolution": f"used richer source count={richest}",
                })
    # Attach the label->sources map for gap severity.
    ei.evidence_sources.append({"_label_sources": {k: sorted(v) for k, v in label_sources.items()}})
    return ei


# Asset roles whose VALUE is the file bytes (a supplement workbook, a figure image, a table).
# For these a bare download URL is NOT "having it" — we need the validated bytes on disk, otherwise
# a discovered-but-unfetched supplement would silently pass the completeness check as present.
# Pointer roles (accessions / repository deposits) are excluded: a URL/accession IS the deliverable.
_BYTES_REQUIRED_TYPES = frozenset({
    "supplement", "source_data", "extended_data", "key_resources", "methods", "figure", "table",
})


def _fetched_signatures(assets: Iterable[ResearchAsset]) -> tuple[set[str], set[str]]:
    """Normalized labels and asset types that were actually resolved/validated."""
    labels: set[str] = set()
    types: set[str] = set()
    for a in assets:
        # Count an asset as "have it" if it was validated, or — for pointer roles only (accessions/
        # repos) — it carries an accession or a download URL. A byte-valued role (supplement/figure/
        # table) only counts once its bytes are validated on disk; a bare URL leaves it a real gap.
        if a.asset_type in _BYTES_REQUIRED_TYPES:
            have = a.validated is True
        else:
            have = a.validated is True or a.accession is not None or bool(a.url)
        if not have:
            continue
        nl = a.normalized_label or normalize_label(a.label)
        if nl:
            labels.add(nl)
        if a.asset_type:
            types.add(a.asset_type)
    return labels, types


def compute_gaps(expected: ExpectedInventory, assets: Iterable[ResearchAsset],
                 embedded_labels: Iterable[str] = ()) -> list[AssetGap]:
    """Return the gaps: expected labels/asset-types not present among ``assets``.

    ``embedded_labels`` are figures printed inside a retrieved document (see
    :func:`embedded_figure_labels`); they count as present. A panel label is present when its
    whole figure is.
    """
    assets = list(assets)
    fetched_labels, fetched_types = _fetched_signatures(assets)
    have = fetched_labels | set(embedded_labels)
    label_sources = _label_sources(expected)

    gaps: list[AssetGap] = []
    for label in sorted(expected.expected_labels - have):
        if parent_label(label) in have:
            continue
        srcs = label_sources.get(label, [])
        # Strong sources (JATS tag / caption) missing a labelled item is high severity.
        severity = "high" if any(s in ("jats", "caption") for s in srcs) else "medium"
        gaps.append(AssetGap(
            missing_label=label, evidence_source=",".join(srcs) or "text_mention",
            severity=severity, detail=f"expected supplement '{label}' was not retrieved",
        ))
    for atype in sorted(expected.expected_asset_types - fetched_types):
        gaps.append(AssetGap(
            missing_asset_type=atype, evidence_source="expected_inventory",
            severity="medium", detail=f"no asset of type '{atype}' was retrieved",
        ))
    return gaps


def _label_sources(expected: ExpectedInventory) -> dict[str, list[str]]:
    for entry in expected.evidence_sources:
        if "_label_sources" in entry:
            return entry["_label_sources"]
    return {}


def manuscript_present(assets: Iterable[ResearchAsset]) -> bool:
    """Whether the article's full text (the ``article`` role) was fetched + validated to a file.

    Only the manuscript body counts — an ``article``-typed asset (PDF or JATS XML map to this role)
    that is validated with a local file. A supplement PDF, a landing page, or an unfetched pointer
    does not. This is the check the per-source expected inventory misses: a run can look "complete"
    on supplements while the paper itself was never retrieved.
    """
    for a in assets:
        if a.asset_type == "article" and a.validated is True and a.local_path:
            return True
    return False


def manuscript_gap(assets: Iterable[ResearchAsset]) -> Optional[AssetGap]:
    """Return a high-severity gap when no manuscript full text was retrieved, else ``None``."""
    assets = list(assets)
    if manuscript_present(assets):
        return None
    return AssetGap(
        missing_asset_type="article", evidence_source="manuscript_check", severity="high",
        detail="manuscript full text (PDF or JATS XML) was not retrieved/validated",
    )


# A screen paper that retrieved well yields tens of MB at minimum (the manuscript PDF alone is
# usually >1 MB, and any supplementary results workbook dwarfs it). NK-007 landed 8 files totalling
# 0.2 MB against a ~110 MB median across its cohort and nothing flagged it — the label-based gap
# check passes when the *expected inventory* is itself empty, which is exactly what happens when
# discovery failed early. This is the volume backstop for that case (audit L9).
_MIN_VALIDATED_BYTES = 2 * 1024 * 1024
_MIN_VALIDATED_FILES = 2


def retrieval_floor_gap(assets: Iterable[ResearchAsset]) -> Optional[AssetGap]:
    """Return a gap when a study retrieved implausibly little, else ``None``.

    Deliberately volume-based and independent of the expected inventory: it catches the failure
    mode where discovery produced nothing to expect, so ``expected - fetched`` is empty and the run
    reports complete while the directory is nearly bare.
    """
    n_files = 0
    total = 0
    for a in assets:
        if a.validated is True and a.local_path:
            n_files += 1
            total += int(a.size_bytes or 0)
    if n_files >= _MIN_VALIDATED_FILES and total >= _MIN_VALIDATED_BYTES:
        return None
    return AssetGap(
        missing_asset_type="any", evidence_source="retrieval_floor", severity="high",
        detail=(f"only {n_files} validated file(s) totalling {total:,} bytes were retrieved "
                f"(floor: {_MIN_VALIDATED_FILES} files / {_MIN_VALIDATED_BYTES:,} bytes) — "
                "retrieval probably failed early rather than the study being small"),
    )
