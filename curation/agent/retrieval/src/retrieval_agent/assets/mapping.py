"""Map the legacy ``ArtifactRecord`` / ``FetchedFile`` pipeline output into ``ResearchAsset``
candidates so the asset layer consumes everything the existing adapters already found.

This keeps the proven enumeration/fetch pipeline intact while feeding its results into the new
candidate-collection + dedup + manifest machinery as one resolver among several.
"""

from __future__ import annotations

from typing import Optional

from ..checksums import classify_accession
from ..models import ArtifactRecord, CanonicalStudyRecord, FetchedFile, StructuredTextArtifact
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url, normalize_filename, normalize_label

_KIND_TO_ASSET_TYPE = {
    "landing_page": "landing_page",
    "article": "article",
    "preprint": "preprint_version",
    "pdf": "article",
    "supplement": "supplement",
    "source_data": "source_data",
    "repository_record": "processed_data_accession",
    "repository_file": "supplement",
    "accession_link": "raw_data_accession",
    "archive_bundle": "supplement",
}

_ADAPTER_TO_SOURCE = {
    "pubmed_central": "pmc_oa",
    "publisher": "publisher_api",
    "geo": "accession_miner",
    "sra": "accession_miner",
    "inventory": "legacy_pipeline",
}

_ACCESS_MAP = {
    "open": "open",
    "restricted": "requires_institution",
    "paywalled": "requires_institution",
    "unknown": "unknown",
}


def _source_for(art: ArtifactRecord) -> str:
    if (art.discovered_via or "").startswith("elsevier"):
        return "publisher_registry"
    return _ADAPTER_TO_SOURCE.get(art.source_adapter, "legacy_pipeline")


def _asset_type_for(art: ArtifactRecord) -> str:
    base = _KIND_TO_ASSET_TYPE.get(art.kind, "unknown")
    if art.kind == "accession_link":
        fam = classify_accession((art.label or "").split()[-1] if art.label else "") or ""
        if fam == "geo":
            return "processed_data_accession"
    return base


def map_legacy(
    study: CanonicalStudyRecord,
    artifacts: list[ArtifactRecord],
    files: list[FetchedFile],
    structured: Optional[list[StructuredTextArtifact]] = None,
) -> list[ResearchAsset]:
    files_by_artifact: dict[str, FetchedFile] = {f.artifact_id: f for f in files}
    article_id = study.study_id
    out: list[ResearchAsset] = []

    for art in artifacts:
        asset_type = _asset_type_for(art)
        source = _source_for(art)
        f = files_by_artifact.get(art.artifact_id)
        cu = canonical_url(art.url)
        key = cu or art.label or art.artifact_id
        access = _ACCESS_MAP.get(art.license.access_status, "unknown")

        ev = AssetEvidence(
            source=source, detail=f"{art.kind} via {art.source_adapter}",
            locator=art.artifact_id, url=art.url, confidence=0.7,
        )
        asset = ResearchAsset(
            asset_id=asset_id_for(article_id, asset_type, key),
            parent_article_id=article_id,
            label=art.label, title=None, asset_type=asset_type,
            url=art.url, source=source,
            file_type=(f.inferred_type if f else None),
            access_status=access, license=art.license.license_name,
            checksum=(f.sha256 if f and f.sha256 else None),
            size_bytes=(f.file_size if f else None),
            local_path=(f.local_path if f and f.fetch_status == "fetched" else None),
            evidence=[ev],
            normalized_label=normalize_label(art.label),
            normalized_filename=(normalize_filename(f.normalized_filename) if f else None),
            canonical_url=cu,
        )
        # Carry a fetch failure forward as a not-yet-validated signal (the validator refines).
        if f and f.fetch_status in ("failed", "restricted"):
            asset.access_status = "requires_institution" if f.fetch_status == "restricted" else access
        out.append(asset)
    return out
