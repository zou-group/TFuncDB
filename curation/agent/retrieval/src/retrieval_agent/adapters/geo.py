"""GEO (Gene Expression Omnibus) accession adapter.

For GEO accessions linked to the study, this constructs the canonical record page and (for
series) the deterministic supplementary FTP locations. GEO is a public archive, so artifacts
are recorded as open. Constructed supplementary URLs are not network-verified here; that is the
fetcher's job, and a non-existent file is recorded with an explicit failure status.
"""

from __future__ import annotations

import re

from ..checksums import classify_accession, make_artifact
from ..models import ArtifactRecord, CanonicalStudyRecord
from .base import Adapter

_NUM_RE = re.compile(r"\d+")


class GEOAdapter(Adapter):
    def _geo_accessions(self, study: CanonicalStudyRecord) -> list[str]:
        return [a for a in study.accessions if classify_accession(a) == "geo"]

    def applies(self, study: CanonicalStudyRecord) -> bool:
        return bool(self._geo_accessions(study))

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        record_base = self.source_cfg.get(
            "record_base_url", "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
        )
        ftp_base = self.source_cfg.get("ftp_base_url", "https://ftp.ncbi.nlm.nih.gov/geo").rstrip("/")
        artifacts: list[ArtifactRecord] = []

        def add(kind, url, label, **kw):
            artifacts.append(
                make_artifact(
                    study_id=study.study_id, kind=kind, source_adapter=self.name,
                    url=url, label=label, discovered_via="geo", access_hint="geo_open", **kw,
                )
            )

        for acc in self._geo_accessions(study):
            acc = acc.upper()
            add("repository_record", f"{record_base}?acc={acc}", f"GEO record {acc}")
            add("accession_link", f"{record_base}?acc={acc}", f"GEO accession {acc}")
            if acc.startswith("GSE"):
                stub = self._series_stub(acc)
                suppl_dir = f"{ftp_base}/series/{stub}/{acc}/suppl/"
                add("repository_record", suppl_dir, f"GEO {acc} supplementary directory")
                add(
                    "repository_file", f"{suppl_dir}{acc}_RAW.tar", f"GEO {acc} RAW supplementary archive",
                    notes="Deterministically constructed; existence verified at fetch time.",
                )
        return artifacts

    @staticmethod
    def _series_stub(acc: str) -> str:
        """GSE119450 -> GSE119nnn (last three digits masked, per GEO's FTP layout)."""
        m = _NUM_RE.search(acc)
        if not m:
            return acc
        num = m.group(0)
        masked = (num[:-3] + "nnn") if len(num) > 3 else "nnn"
        return f"GSE{masked}"
