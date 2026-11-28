"""Pydantic data models — the cross-stage contracts for the retrieval pipeline.

Stage flow and ownership:

- ``RetrievalRequest``      study intake records the seed.
- ``CanonicalStudyRecord``  study resolution unifies identifiers + canonical links.
- ``ArtifactRecord``        artifact enumeration; one study has many artifacts.
- ``LicenseRecord``         licensing assessment; attached to each artifact.
- ``FetchedFile``           fetch; an artifact has zero or one fetched file.
- ``StructuredTextArtifact``Docling conversion; a fetched file has zero or one.
- ``StudyInventory``        the study-level rollup written to ``inventory/{study_id}.json``.
- ``RetrievalRunMetadata``  per-run provenance.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

# The ten artifact classes from the schema. Adapters must classify every artifact as one.
ArtifactKind = Literal[
    "landing_page",
    "article",
    "preprint",
    "pdf",
    "supplement",
    "source_data",
    "repository_record",
    "repository_file",
    "accession_link",
    "archive_bundle",
]

# Kinds that represent a concrete downloadable file (as opposed to a page or a pointer).
FETCHABLE_KINDS: frozenset[str] = frozenset(
    {"pdf", "supplement", "source_data", "repository_file", "archive_bundle"}
)

SeedType = Literal["doi", "pmid", "pmcid", "title", "study_json"]
AccessStatus = Literal["open", "restricted", "paywalled", "unknown"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# --------------------------------------------------------------------------------------
# Intake
# --------------------------------------------------------------------------------------
class RetrievalRequest(BaseModel):
    """A single retrieval request created from an input seed (Step 1: study intake)."""

    request_id: str
    input_type: SeedType
    input_value: str
    requested_at: datetime = Field(default_factory=_utcnow)
    # Populated when the seed arrived via a discovery handoff record.
    upstream_provenance: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Canonical study identity
# --------------------------------------------------------------------------------------
class CanonicalStudyRecord(BaseModel):
    """The unified identity graph for the one requested study (Step 2)."""

    study_id: str
    best_canonical_identifier: str

    doi: Optional[str] = None
    pmid: Optional[str] = None
    pmcid: Optional[str] = None
    preprint_doi: Optional[str] = None

    title: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    journal: Optional[str] = None

    landing_page_url: Optional[str] = None
    publisher_url: Optional[str] = None
    pdf_url: Optional[str] = None
    repository_links: list[str] = Field(default_factory=list)
    accessions: list[str] = Field(default_factory=list)

    # Per-field provenance: field name -> resolver that supplied it (e.g. {"pmcid": "ncbi_idconv"}).
    identifier_sources: dict[str, str] = Field(default_factory=dict)
    # Open-access / license signal observed during resolution, if any.
    is_open_access: Optional[bool] = None


# --------------------------------------------------------------------------------------
# Licensing
# --------------------------------------------------------------------------------------
class LicenseRecord(BaseModel):
    """Access + reuse assessment for one artifact (Step 4)."""

    access_status: AccessStatus = "unknown"
    license_name: Optional[str] = None
    license_url: Optional[str] = None
    download_allowed: Optional[bool] = None
    text_extraction_allowed: Optional[bool] = None
    notes: Optional[str] = None


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------
class ArtifactRecord(BaseModel):
    """One enumerated artifact for the study (Step 3)."""

    artifact_id: str
    study_id: str
    kind: ArtifactKind
    label: Optional[str] = None
    url: Optional[str] = None
    normalized_url: Optional[str] = None

    source_adapter: str
    discovered_via: Optional[str] = None
    # For children unpacked from an archive bundle.
    parent_artifact_id: Optional[str] = None

    # Raw license/access hints supplied by the enumerating adapter; the licensing assessor
    # turns these into the final ``license`` record.
    license_name_hint: Optional[str] = None
    license_url_hint: Optional[str] = None
    access_hint: Optional[str] = None

    license: LicenseRecord = Field(default_factory=LicenseRecord)
    notes: Optional[str] = None

    @property
    def fetchable(self) -> bool:
        """Whether this kind denotes a downloadable file (vs. a page or pointer)."""
        return self.kind in FETCHABLE_KINDS


# --------------------------------------------------------------------------------------
# Fetched files
# --------------------------------------------------------------------------------------
class FetchedFile(BaseModel):
    """The result of attempting to download one artifact (Steps 5-7).

    A file is kept in the inventory even when the attempt failed or was disallowed, so the
    audit trail is complete. ``file_id``/``sha256``/``local_path`` are only set when bytes
    were actually written.
    """

    artifact_id: str
    file_id: Optional[str] = None  # "file_" + sha256(bytes)[:16]; only for fetched bytes.
    # "deduplicated" = a mirror of another artifact we already fetched (same logical asset or same
    # bytes); recorded for the audit trail but not downloaded a second time.
    fetch_status: Literal["fetched", "failed", "restricted", "skipped", "deduplicated"]

    requested_url: Optional[str] = None
    resolved_url: Optional[str] = None
    http_status: Optional[int] = None
    failure_reason: Optional[str] = None
    fetched_at: datetime = Field(default_factory=_utcnow)

    mime_type: Optional[str] = None
    file_size: Optional[int] = None
    local_path: Optional[str] = None
    sha256: Optional[str] = None

    # File normalization (Step 7).
    inferred_type: Optional[str] = None
    normalized_filename: Optional[str] = None
    is_archive: bool = False


# --------------------------------------------------------------------------------------
# Structured text (Docling)
# --------------------------------------------------------------------------------------
class StructuredTextArtifact(BaseModel):
    """Docling conversion output for one fetched PDF (Step 8)."""

    artifact_id: str
    file_id: Optional[str] = None
    status: Literal["converted", "failed", "skipped"]

    markdown_path: Optional[str] = None
    docling_json_path: Optional[str] = None
    assets_dir: Optional[str] = None
    # Derived visuals extracted from the PDF, each with a checksum for auditability.
    # image_assets: [{filename, path, sha256, bytes}]; table_assets: [{filename, path, sha256, format}].
    image_assets: list[dict[str, Any]] = Field(default_factory=list)
    table_assets: list[dict[str, Any]] = Field(default_factory=list)
    converter: str = "docling"
    docling_version: Optional[str] = None
    converted_at: datetime = Field(default_factory=_utcnow)
    n_chars: Optional[int] = None
    n_captions: Optional[int] = None  # figure/table caption lines detected in the text
    failure_reason: Optional[str] = None


# --------------------------------------------------------------------------------------
# Run metadata + rollup
# --------------------------------------------------------------------------------------
class RetrievalRunMetadata(BaseModel):
    run_id: str
    request: RetrievalRequest
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: Optional[datetime] = None
    mode: str = "full"
    tool_version: str
    config_hash: str

    adapters: list[str] = Field(default_factory=list)
    n_artifacts: int = 0
    n_fetched: int = 0
    n_failed: int = 0
    n_restricted: int = 0
    n_converted: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class StudyInventory(BaseModel):
    """The canonical study-level rollup (Step 9)."""

    study: CanonicalStudyRecord
    artifacts: list[ArtifactRecord] = Field(default_factory=list)
    files: list[FetchedFile] = Field(default_factory=list)
    structured_text: list[StructuredTextArtifact] = Field(default_factory=list)
    # Unresolved identifiers, failed fetches, and other audit gaps.
    gaps: list[str] = Field(default_factory=list)
    run: Optional[RetrievalRunMetadata] = None
