"""SRA / BioProject / BioSample accession adapter.

Sequence archives are recorded as accession links: their *metadata* pages are open, but the
sequence data itself is retrieved with the SRA toolkit (``prefetch`` / ``fasterq-dump``) rather
than via a single file URL. This adapter therefore enumerates record pointers and marks them as
not directly download-allowed, with a note on how the data is obtained.
"""

from __future__ import annotations

from ..checksums import classify_accession, make_artifact
from ..models import ArtifactRecord, CanonicalStudyRecord
from .base import Adapter

_FAMILY_TO_NOTE = {
    "sra": "Sequence data via SRA toolkit (prefetch/fasterq-dump), not a direct file URL.",
    "bioproject": "Project umbrella record; enumerate linked runs to retrieve sequence data.",
    "biosample": "Sample metadata record; sequence data lives under linked SRA runs.",
}


class SRAAdapter(Adapter):
    def _accessions(self, study: CanonicalStudyRecord) -> list[tuple[str, str]]:
        out = []
        for acc in study.accessions:
            fam = classify_accession(acc)
            if fam in ("sra", "bioproject", "biosample"):
                out.append((acc.upper(), fam))
        return out

    def applies(self, study: CanonicalStudyRecord) -> bool:
        return bool(self._accessions(study))

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        sra_base = self.source_cfg.get("record_base_url", "https://www.ncbi.nlm.nih.gov/sra")
        bp_base = self.source_cfg.get("bioproject_base_url", "https://www.ncbi.nlm.nih.gov/bioproject")
        biosample_base = self.source_cfg.get(
            "biosample_base_url", "https://www.ncbi.nlm.nih.gov/biosample"
        )
        base_for = {"sra": sra_base, "bioproject": bp_base, "biosample": biosample_base}
        artifacts: list[ArtifactRecord] = []
        for acc, fam in self._accessions(study):
            base = base_for[fam].rstrip("/")
            artifacts.append(
                make_artifact(
                    study_id=study.study_id, kind="accession_link", source_adapter=self.name,
                    url=f"{base}/?term={acc}", label=f"{fam.upper()} {acc}",
                    discovered_via="sra", access_hint="sra_metadata",
                    notes=_FAMILY_TO_NOTE.get(fam),
                )
            )
        return artifacts
