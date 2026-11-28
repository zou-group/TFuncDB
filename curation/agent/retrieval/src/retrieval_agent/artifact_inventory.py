"""Step 3: artifact enumeration.

Runs every enabled adapter that ``applies`` to the resolved study, collects their artifacts,
and de-duplicates by (kind, normalized_url) so the same asset reported by two adapters becomes
one record (keeping the richest license/access hints).
"""

from __future__ import annotations

from .adapters import load_adapter
from .adapters.base import HttpClient
from .checksums import make_artifact
from .config import Config
from .logging_utils import JsonlLogger
from .models import ArtifactRecord, CanonicalStudyRecord


class ArtifactInventory:
    def __init__(self, cfg: Config, http: HttpClient, log: JsonlLogger) -> None:
        self.cfg = cfg
        self.http = http
        self.log = log

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        artifacts: list[ArtifactRecord] = []

        # Always seed a landing-page artifact so even a paywalled study has a record.
        if study.landing_page_url:
            artifacts.append(
                make_artifact(
                    study_id=study.study_id, kind="landing_page", source_adapter="inventory",
                    url=study.landing_page_url, label="Study landing page",
                    discovered_via="resolution", access_hint="landing_page",
                )
            )

        for name in self.cfg.enabled_sources():
            adapter = load_adapter(name, self.cfg, self.http, self.log)
            try:
                if not adapter.applies(study):
                    self.log.log(event="adapter_not_applicable", adapter=name, study_id=study.study_id)
                    continue
                found = adapter.enumerate(study)
            except Exception as exc:  # noqa: BLE001 - one adapter must not abort enumeration
                self.log.log(event="adapter_error", adapter=name, study_id=study.study_id, error=str(exc))
                continue
            self.log.log(event="adapter_enumerated", adapter=name, study_id=study.study_id,
                         n_artifacts=len(found))
            artifacts.extend(found)

        deduped = _dedup(artifacts)
        self.log.log(event="inventory_assembled", study_id=study.study_id,
                     n_raw=len(artifacts), n_artifacts=len(deduped))
        return deduped


def _dedup(artifacts: list[ArtifactRecord]) -> list[ArtifactRecord]:
    """Collapse artifacts that share a (kind, normalized_url); keep the first, enrich hints."""
    out: list[ArtifactRecord] = []
    index: dict[tuple[str, str], ArtifactRecord] = {}
    for art in artifacts:
        if not art.normalized_url:
            out.append(art)
            continue
        key = (art.kind, art.normalized_url)
        existing = index.get(key)
        if existing is None:
            index[key] = art
            out.append(art)
            continue
        # Enrich the kept record with any hints the duplicate carries.
        existing.license_name_hint = existing.license_name_hint or art.license_name_hint
        existing.license_url_hint = existing.license_url_hint or art.license_url_hint
        if existing.access_hint in (None, "landing_page", "unknown") and art.access_hint:
            existing.access_hint = art.access_hint
        existing.notes = existing.notes or art.notes
    return out
