"""Step 4: access and licensing assessment.

Turns each artifact's adapter-supplied hints (an ``access_hint`` such as ``pmc_oa`` plus an
optional license name/URL) into a concrete :class:`LicenseRecord`, using the deterministic
rules in ``config/licensing_rules.yaml``. Inaccessible artifacts are never dropped — they get
an explicit status so the inventory stays complete and auditable.
"""

from __future__ import annotations

from typing import Any, Optional

from .config import Config
from .models import ArtifactRecord, CanonicalStudyRecord, LicenseRecord


class LicenseAssessor:
    def __init__(self, cfg: Config) -> None:
        rules = cfg.licensing_rules
        self.default_access = rules.get("default_access_status", "unknown")
        self.default_download = rules.get("default_download_allowed")
        self.default_text = rules.get("default_text_extraction_allowed")
        self.access_hints: dict[str, Any] = rules.get("access_hints", {})
        self.licenses: list[dict[str, Any]] = rules.get("licenses", [])

    def assess(self, artifact: ArtifactRecord, study: CanonicalStudyRecord) -> LicenseRecord:
        access = self.default_access
        download = self.default_download
        text = self.default_text
        name = artifact.license_name_hint
        url = artifact.license_url_hint
        notes: list[str] = []

        # 1. Apply the access hint the adapter attached (open archive, paywall, etc.).
        hint = artifact.access_hint
        if hint:
            rule = self.access_hints.get(hint)
            if rule:
                access = rule.get("access_status", access)
                download = rule.get("download_allowed", download)
                text = rule.get("text_extraction_allowed", text)
                if rule.get("note"):
                    notes.append(rule["note"])
            else:
                notes.append(f"unmapped access_hint: {hint}")

        # 2. Apply a license rule if the artifact's license name/URL matches one.
        lic = self._match_license(name, url)
        if lic:
            name = lic.get("name", name)
            url = url or lic.get("url")
            access = lic.get("access_status", access)
            download = lic.get("download_allowed", download)
            text = lic.get("text_extraction_allowed", text)

        # 3. Study-level open-access signal can upgrade an unknown landing/article.
        if study.is_open_access and access == "unknown" and artifact.kind in ("article", "pdf"):
            access = "open"
            notes.append("study marked open access by Europe PMC")

        if access == "unknown":
            notes.append("access status could not be determined")

        return LicenseRecord(
            access_status=access,
            license_name=name,
            license_url=url,
            download_allowed=download,
            text_extraction_allowed=text,
            notes="; ".join(notes) or None,
        )

    def _match_license(self, name: Optional[str], url: Optional[str]) -> Optional[dict[str, Any]]:
        hay = " ".join(p for p in (name, url) if p).lower()
        if not hay:
            return None
        for rule in self.licenses:
            for token in rule.get("match", []):
                if str(token).lower() in hay:
                    return rule
        return None
