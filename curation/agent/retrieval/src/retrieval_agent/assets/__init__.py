"""Paper-associated research-asset layer.

This subpackage generalizes the original "supplement" pipeline into a normalized
``ResearchAsset`` model plus the resolvers, dedup/evidence-merge, validation,
completeness, and manifest machinery described in the asset-extension spec.

The legacy ``ArtifactRecord``/``FetchedFile`` pipeline still runs unchanged; this
layer consumes its output (via :mod:`retrieval_agent.assets.mapping`) alongside new
resolvers (accession mining, JATS parsing, landing-page harvest, data-availability
parsing), then merges everything into a deduplicated, validated, evidence-backed
``RetrievalManifest``.
"""

from __future__ import annotations

from .models import (
    ArticleVersion,
    AssetEvidence,
    DataAvailability,
    ExpectedInventory,
    ResearchAsset,
    RetrievalManifest,
    AssetGap,
)

__all__ = [
    "ArticleVersion",
    "AssetEvidence",
    "DataAvailability",
    "ExpectedInventory",
    "ResearchAsset",
    "RetrievalManifest",
    "AssetGap",
]
