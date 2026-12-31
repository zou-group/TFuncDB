"""Structured failure artifacts for active learning.

When a resolver fails or completeness gaps are detected, we emit a small YAML artifact per
problem capturing exactly what was seen (publisher, doi, candidate links, snippet paths,
failure reason). These are designed to be triaged into new PublisherRegistry entries or golden
fixtures — see docs/DESIGN.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field

from .models import RetrievalManifest


class FailureArtifact(BaseModel):
    publisher: Optional[str] = None
    doi: Optional[str] = None
    url: Optional[str] = None
    missing_label: Optional[str] = None
    missing_asset_type: Optional[str] = None
    resolver_failed: Optional[str] = None
    candidate_links_seen: list[str] = Field(default_factory=list)
    html_snippet_path: Optional[str] = None
    xml_snippet_path: Optional[str] = None
    failure_reason: Optional[str] = None
    severity: str = "medium"
    suggested_registry_update: Optional[Any] = None


def build_failure_artifacts(
    manifest: RetrievalManifest,
    *,
    publisher: Optional[str] = None,
    candidate_links: Optional[list[str]] = None,
    html_snippet_path: Optional[str] = None,
    xml_snippet_path: Optional[str] = None,
    resolver_failures: Optional[list[dict]] = None,
) -> list[FailureArtifact]:
    """Build failure artifacts from a manifest's gaps + validation failures + resolver errors."""
    candidate_links = candidate_links or []
    artifacts: list[FailureArtifact] = []

    # One per gap (missing expected label / asset type).
    for gap in manifest.gaps:
        artifacts.append(FailureArtifact(
            publisher=publisher, doi=manifest.doi,
            missing_label=gap.missing_label, missing_asset_type=gap.missing_asset_type,
            resolver_failed=gap.evidence_source,
            candidate_links_seen=candidate_links,
            html_snippet_path=html_snippet_path, xml_snippet_path=xml_snippet_path,
            failure_reason=gap.detail, severity=gap.severity,
        ))

    # One per asset that resolved to a URL but failed validation (e.g. login/CAPTCHA page).
    for a in manifest.assets:
        if a.validated is False:
            artifacts.append(FailureArtifact(
                publisher=publisher, doi=manifest.doi, url=a.url,
                missing_label=a.label, resolver_failed=a.source,
                candidate_links_seen=([a.url] + a.mirror_urls) if a.url else a.mirror_urls,
                html_snippet_path=html_snippet_path,
                failure_reason=a.failure_reason or "validation_failed", severity="high",
            ))

    # Explicit resolver errors passed in by the waterfall.
    for rf in (resolver_failures or []):
        artifacts.append(FailureArtifact(
            publisher=publisher, doi=manifest.doi, url=rf.get("url"),
            resolver_failed=rf.get("resolver"), failure_reason=rf.get("error"),
            candidate_links_seen=candidate_links, severity="medium",
        ))
    return artifacts


def write_failure_artifacts(artifacts: list[FailureArtifact], out_dir: str | Path,
                            article_id: str) -> list[Path]:
    """Write each failure artifact as a YAML file under ``out_dir``. Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for i, art in enumerate(artifacts):
        path = out / f"{article_id}_failure_{i:03d}.yaml"
        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(art.model_dump(), fh, sort_keys=False, default_flow_style=False)
        written.append(path)
    return written
