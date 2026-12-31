"""Normalized data models for paper-associated research assets.

These are the cross-stage contracts for the asset layer (the generalization of the
old ``SupplementAsset`` into a ``ResearchAsset``):

- ``ArticleVersion``   one resolvable version of a work (published/preprint/...).
- ``AssetEvidence``    one piece of provenance supporting an asset claim.
- ``ResearchAsset``    a normalized, deduplicated, evidence-backed asset.
- ``DataAvailability`` structured Data/Code/Resource-availability extraction.
- ``ExpectedInventory``the union of what *should* exist, with conflicts recorded.
- ``AssetGap``         one missing/under-resolved expected item.
- ``RetrievalManifest``the machine-readable output of the retrieval stage.

Controlled vocabularies live here so every producer/consumer agrees on the terms.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------------------
# Controlled vocabularies
# --------------------------------------------------------------------------------------
# Asset types are a controlled vocabulary, not an exhaustive enum on the field (so the
# pipeline never crashes on an unforeseen type); membership is validated against this set
# during normalization and reported as a warning rather than an error.
ASSET_TYPES: frozenset[str] = frozenset({
    "supplement",
    "source_data",
    "extended_data",
    "key_resources",
    "methods_protocol",
    "screen_library",
    "guide_level_result",
    "gene_level_result",
    "sc_count_matrix",
    "guide_assignment",
    "cell_metadata",
    "sequencing_accession",
    "raw_data_accession",
    "processed_data_accession",
    "processed_data_repo",
    "code_repo",
    "code_repository",
    "protocol_repo",
    "protocol_repository",
    "clinical_trial",
    "preprint_version",
    "correction",
    "article",
    "figure",
    "landing_page",
    "unknown",
})

VersionType = Literal[
    "published",
    "accepted_manuscript",
    "author_manuscript",
    "preprint",
    "corrected_article",
    "unknown",
]

# Per-asset access status (richer than the article-level AccessStatus in models.py).
AssetAccessStatus = Literal[
    "open",
    "requires_institution",
    "requires_free_account",
    "requires_authorization",
    "controlled_access",
    "embargoed",
    "not_found",
    "unknown",
]

# Source/resolver that produced an asset or a piece of evidence.
#
# ``llm`` is **advisory only**: an LLM resolver proposes candidates, but an LLM-sourced
# claim is never authoritative by itself. It must be corroborated (another resolver agrees)
# or validated (bytes / HEAD / accession resolve) by deterministic logic before it is
# trusted as a real asset. It carries the lowest source weight in dedup so it can never
# out-rank a deterministic resolver during merge or best-URL selection.
AssetSource = Literal[
    "pmc_oa",
    "crossref",
    "publisher_api",
    "publisher_registry",
    "html",
    "jats",
    "data_availability",
    "accession_miner",
    "landing_harvest",
    "legacy_pipeline",
    "unpaywall",
    "openalex",
    "preprint",
    "zenodo",
    "figshare",
    "dryad",
    # Pre-ingested open full-text corpus (paperclip): authoritative for figures/supplement
    # inventory it has already extracted from PMC OA / NIHMS bulk sources.
    "paperclip",
    "llm",
    "manual",
    "unknown",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------------------
# Versions
# --------------------------------------------------------------------------------------
class ArticleVersion(BaseModel):
    """One resolvable version of the work.

    Assets are tagged with the ``version_id`` they came from; the resolver must not
    silently merge preprint-only assets into the published record.
    """

    version_id: str
    version_type: VersionType = "unknown"
    version_source: str = "unknown"  # publisher, PMC, bioRxiv, medRxiv, institutional_repository
    version_doi: Optional[str] = None
    version_url: Optional[str] = None
    version_date: Optional[str] = None
    # DOI/identifier of the canonical work this version represents, if cross-linked.
    is_same_work_as: Optional[str] = None


# --------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------
class AssetEvidence(BaseModel):
    """One piece of provenance supporting an asset (or an expected-asset claim).

    ``locator`` points at *where* the evidence was found: an XML element path, a CSS
    selector, a Crossref relation key, a regex name, a text offset, etc.
    """

    source: str  # one of AssetSource (kept str so unknown sources don't crash)
    detail: Optional[str] = None
    locator: Optional[str] = None
    url: Optional[str] = None
    snippet: Optional[str] = None
    confidence: float = 0.5


# --------------------------------------------------------------------------------------
# Research asset
# --------------------------------------------------------------------------------------
class ResearchAsset(BaseModel):
    """A normalized, deduplicated, evidence-backed paper-associated asset."""

    asset_id: str
    parent_article_id: str
    label: Optional[str] = None  # e.g. "Table S1", "Data S2", "Source Data Fig. 3"
    title: Optional[str] = None
    asset_type: str = "unknown"  # controlled vocab (ASSET_TYPES)

    url: Optional[str] = None
    source: str = "unknown"  # primary source/resolver (AssetSource)
    version_id: Optional[str] = None
    version_type: Optional[str] = None  # denormalized from the ArticleVersion for convenience

    file_type: Optional[str] = None  # pdf, xlsx, csv, zip, html, accession, repository, ...
    accession: Optional[str] = None  # for accession/repository assets
    access_status: str = "unknown"  # AssetAccessStatus
    license: Optional[str] = None

    checksum: Optional[str] = None
    size_bytes: Optional[int] = None
    local_path: Optional[str] = None

    confidence: float = 0.5
    evidence: list[AssetEvidence] = Field(default_factory=list)
    mirror_urls: list[str] = Field(default_factory=list)

    # Validation outcome (set by the validator).
    validated: Optional[bool] = None
    failure_reason: Optional[str] = None

    # Normalized keys used for dedup / completeness matching (filled by normalization).
    normalized_label: Optional[str] = None
    normalized_filename: Optional[str] = None
    canonical_url: Optional[str] = None


# --------------------------------------------------------------------------------------
# Data / Code / Resource availability
# --------------------------------------------------------------------------------------
class DataAvailability(BaseModel):
    """Structured extraction of Data/Code/Resource-availability statements."""

    raw_data_repository: list[str] = Field(default_factory=list)
    processed_data_repository: list[str] = Field(default_factory=list)
    code_repository: list[str] = Field(default_factory=list)
    custom_database_url: list[str] = Field(default_factory=list)
    accession_ids: list[str] = Field(default_factory=list)
    availability_conditions: list[str] = Field(default_factory=list)
    embargo_or_restriction: Optional[str] = None
    contact_author_required: bool = False
    evidence: list[AssetEvidence] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# Expected inventory + gaps
# --------------------------------------------------------------------------------------
class ExpectedInventory(BaseModel):
    """The union of what *should* be present, derived from multiple evidence sources.

    Built by :mod:`retrieval_agent.assets.completeness`. When sources disagree (e.g.
    Crossref says 2 components, the HTML lists 6 supplements) the conflict is recorded
    and the richer source wins.
    """

    expected_min_count: Optional[int] = None
    expected_labels: set[str] = Field(default_factory=set)
    expected_asset_types: set[str] = Field(default_factory=set)
    evidence_sources: list[dict[str, Any]] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)


class AssetGap(BaseModel):
    """One missing or under-resolved expected item."""

    missing_label: Optional[str] = None
    missing_asset_type: Optional[str] = None
    evidence_source: Optional[str] = None
    severity: Literal["low", "medium", "high"] = "medium"
    detail: Optional[str] = None


# --------------------------------------------------------------------------------------
# Retrieval manifest
# --------------------------------------------------------------------------------------
ManifestStatus = Literal[
    "complete",
    "likely_complete",
    "partial",
    "needs_manual_review",
    "failed",
]


class RetrievalManifest(BaseModel):
    """The machine-readable output of the retrieval stage (consumed downstream)."""

    article_id: str
    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    title: Optional[str] = None
    retrieval_time: datetime = Field(default_factory=_utcnow)

    versions: list[ArticleVersion] = Field(default_factory=list)
    assets: list[ResearchAsset] = Field(default_factory=list)
    data_availability: Optional[DataAvailability] = None
    expected_inventory: ExpectedInventory = Field(default_factory=ExpectedInventory)
    gaps: list[AssetGap] = Field(default_factory=list)

    status: ManifestStatus = "needs_manual_review"
    warnings: list[str] = Field(default_factory=list)

    # Domain (screen) completeness summary, when applicable.
    screen_check: Optional[dict[str, Any]] = None

    # Pointer to the agent-native full text built for downstream metadata extraction:
    # {source, title, n_sections, char_count, document_path, markdown_path}.
    full_text: Optional[dict[str, Any]] = None

    def model_dump_jsonable(self) -> dict[str, Any]:
        """``model_dump`` with sets coerced to sorted lists for stable JSON output."""
        data = self.model_dump(mode="json")
        ei = data.get("expected_inventory") or {}
        for key in ("expected_labels", "expected_asset_types"):
            if isinstance(ei.get(key), (set, list)):
                ei[key] = sorted(ei[key])
        return data


# --------------------------------------------------------------------------------------
# Agent-native full text (for the downstream metadata-extraction agent)
# --------------------------------------------------------------------------------------
class AgentSection(BaseModel):
    heading: str = ""
    level: int = 1
    text: str = ""


class AgentDocument(BaseModel):
    """A clean, sectioned, structured view of the manuscript full text.

    Built JATS-first (falling back to the Docling markdown of the PDF). This is the canonical
    input the downstream metadata-extraction agent reads — not the raw Docling markdown with its
    opaque artifact IDs.
    """

    study_id: str
    source: Literal["jats", "docling", "none"] = "none"
    source_path: Optional[str] = None
    title: Optional[str] = None
    abstract: Optional[str] = None
    sections: list[AgentSection] = Field(default_factory=list)
    figures: list[dict[str, Any]] = Field(default_factory=list)   # {label, caption}
    tables: list[dict[str, Any]] = Field(default_factory=list)     # {label, caption}
    methods: Optional[str] = None
    data_availability: Optional[str] = None
    code_availability: Optional[str] = None
    accessions: list[str] = Field(default_factory=list)
    char_count: int = 0
