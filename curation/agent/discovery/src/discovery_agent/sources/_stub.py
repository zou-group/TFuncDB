"""Shared base for Phase-2 source stubs.

These implement the :class:`Source` interface so the orchestrator can treat every source
uniformly, but raise :class:`NotImplementedError` when actually invoked. This is the seam the
spec calls for: the architecture supports adding these later without changing the pipeline.
"""

from __future__ import annotations

from ..models import NormalizedRecord, Query, RawRecord
from .base import Source


class StubSource(Source):
    """A not-yet-implemented adapter. Disabled by default in sources.yaml."""

    def build_query_string(self, query: Query) -> str:  # pragma: no cover - trivial
        return " AND ".join("(" + " OR ".join(clause) + ")" for clause in query.clauses)

    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        raise NotImplementedError(
            f"Source {self.name!r} is a Phase-2 stub and is not yet implemented."
        )

    def normalize(self, raw: RawRecord) -> NormalizedRecord:  # pragma: no cover
        raise NotImplementedError(
            f"Source {self.name!r} is a Phase-2 stub and is not yet implemented."
        )
