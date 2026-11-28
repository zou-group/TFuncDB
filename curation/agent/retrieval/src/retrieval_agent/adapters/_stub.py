"""Shared base for Phase-2 adapters that are wired but not yet implemented.

A stub adapter declares *when* it would apply (so the architecture is ready) but enumerates
nothing yet, logging a skip so the gap is auditable rather than silent.
"""

from __future__ import annotations

from ..models import ArtifactRecord, CanonicalStudyRecord
from .base import Adapter


class StubAdapter(Adapter):
    #: Subclasses set this to a hostname/identifier fragment that signals applicability.
    repo_hint: str = ""

    def applies(self, study: CanonicalStudyRecord) -> bool:
        hint = self.repo_hint.lower()
        if not hint:
            return False
        haystacks = [study.doi or "", *(study.repository_links or [])]
        return any(hint in h.lower() for h in haystacks)

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        self.log.log(
            event="adapter_skip",
            adapter=self.name,
            study_id=study.study_id,
            reason="phase2_stub_not_implemented",
        )
        return []
