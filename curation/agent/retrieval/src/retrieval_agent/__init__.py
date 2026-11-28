"""Retrieval agent: study-level artifact resolution and source inventory builder.

Operates on an already-known study (DOI/PMID/PMCID/title or discovery handoff) and produces a
complete, auditable inventory of its retrievable artifacts. It does *not* perform broad
candidate discovery, relevance ranking, or downstream screen/effect-size curation.
"""

__version__ = "0.1.0"
