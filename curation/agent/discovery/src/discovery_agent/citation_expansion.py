"""Citation-graph expansion (Phase-2 placeholder).

Given seed/candidate studies, this stage will pull forward/backward citations from a citation
graph (OpenAlex or Semantic Scholar) to surface related studies. Implemented behind the same
deterministic, cached, logged contract as the source adapters; not wired into the MVP/smoke
path.
"""

from __future__ import annotations

from .models import CandidateStudy


def expand_citations(candidates: list[CandidateStudy]) -> list[CandidateStudy]:
    """Return additional candidate studies discovered via citation links.

    Phase-2: not yet implemented. Returns an empty list so callers can integrate the stage
    without behavior changes.
    """
    return []
