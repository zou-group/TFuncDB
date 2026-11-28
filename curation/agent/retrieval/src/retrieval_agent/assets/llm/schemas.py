"""Pydantic structured-output schemas for the LLM resolver stages.

Every LLM call returns one of these. ``LLMClient`` validates the model response against the
relevant schema before any value is used; a malformed or schema-violating response degrades to
empty output (``None``) rather than aborting the run. The semantic ``asset_type`` vocabulary is
checked separately against :data:`retrieval_agent.assets.models.ASSET_TYPES` so an out-of-vocab
value is coerced to ``"unknown"`` instead of raising.

These are deliberately small and constraint-light so they compile cleanly under the Messages API
structured-output feature (no min/max, no string-length constraints).
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------------------
# Stage A — asset role classification
# --------------------------------------------------------------------------------------
class AssetClassificationItem(BaseModel):
    """One candidate's refined role, grounded in a quote from the supplied corpus."""

    index: int = Field(description="Index of the candidate in the supplied list.")
    asset_type: str = Field(description="Best role from the controlled vocabulary.")
    confidence: float = Field(description="0.0-1.0 confidence in this classification.")
    rationale: str = Field(description="One-sentence justification.")
    grounding_quote: str = Field(
        description="A short verbatim span from the provided text that supports this role; "
        "empty string if the role is inferred from the label/filename alone.")


class AssetClassificationResult(BaseModel):
    """Stage A batched result — one classification per candidate index."""

    items: List[AssetClassificationItem] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# Stage B — data-availability extraction
# --------------------------------------------------------------------------------------
class DataAvailabilityLLMResult(BaseModel):
    """Stage B — structured reading of the availability statements (additive to the regex parser)."""

    raw_data_repository: List[str] = Field(default_factory=list)
    processed_data_repository: List[str] = Field(default_factory=list)
    code_repository: List[str] = Field(default_factory=list)
    custom_database_url: List[str] = Field(default_factory=list)
    accession_ids: List[str] = Field(default_factory=list)
    availability_conditions: List[str] = Field(default_factory=list)
    embargo_or_restriction: Optional[str] = None
    contact_author_required: bool = False
    grounding_quote: str = ""


# --------------------------------------------------------------------------------------
# Stage C — accession / repository recovery
# --------------------------------------------------------------------------------------
class RecoveredAssetItem(BaseModel):
    accession_or_url: str = Field(description="The recovered accession id or repository URL.")
    repository_family: str = Field(description="e.g. geo, sra, ena, zenodo, github, other.")
    asset_type: str = Field(description="Best role from the controlled vocabulary.")
    grounding_quote: str = Field(description="Verbatim span containing the identifier.")
    confidence: float = 0.5


class RecoveredAssetResult(BaseModel):
    """Stage C — identifiers the deterministic miner missed (each must ground in the corpus)."""

    items: List[RecoveredAssetItem] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# Stage D — expected-inventory / completeness reasoning
# --------------------------------------------------------------------------------------
class ClaimedItem(BaseModel):
    label: Optional[str] = None
    asset_type: Optional[str] = None
    grounding_quote: str = ""


class ExpectedInventoryLLMResult(BaseModel):
    """Stage D — what the paper *claims* to provide (soft expectations only)."""

    claimed_items: List[ClaimedItem] = Field(default_factory=list)
    inferred_modalities: List[str] = Field(default_factory=list)
    confidence: float = 0.5


# --------------------------------------------------------------------------------------
# Stage D (audit) — curation completeness reconciliation
# --------------------------------------------------------------------------------------
class CurationAuditItem(BaseModel):
    """One residual gap adjudicated against the files actually present in the curated tree."""

    gap_label: str = Field(description="The gap label being adjudicated (echo it back verbatim).")
    verdict: str = Field(
        description="One of: present (it IS there, often a sub-panel/bundled in a file we have), "
        "misnamed (present but the curated file should be renamed to the journal's label), "
        "misplaced (present but in the wrong category folder), missing (genuinely not fetched).")
    matched_file: str = Field(
        default="", description="When present/misnamed/misplaced: the curated filename it "
        "corresponds to (copy it exactly from the supplied curated list). Empty when missing.")
    correct_label: str = Field(
        default="", description="When misnamed: the journal's exact webpage label for the file.")
    correct_category: str = Field(
        default="", description="When misplaced: the target category folder (e.g. 3_data).")
    rationale: str = Field(default="", description="One short sentence.")


class CurationAuditResult(BaseModel):
    """Stage D (audit) — one verdict per residual gap."""

    items: List[CurationAuditItem] = Field(default_factory=list)
