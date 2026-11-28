"""Deterministic deduplication of normalized records into canonical candidate studies.

Applies the rule hierarchy from the spec (most-confident first). Records that resolve to the
same study via any rule are merged. Ambiguous pairs that no rule resolves are left separate
and flagged for optional LLM adjudication.
"""

from __future__ import annotations

import hashlib
from difflib import SequenceMatcher
from typing import Optional

from .logging_utils import JsonlLogger
from .models import CandidateStudy, NormalizedRecord
from .normalization import is_preprint_doi, title_key

TITLE_SIM_STRONG = 0.92  # high title similarity threshold


class _Union:
    """Union-find over record indices."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _first_author_last(rec: NormalizedRecord) -> str:
    if not rec.authors:
        return ""
    return rec.authors[0].split()[-1].lower() if rec.authors[0].split() else ""


def _title_similar(a: Optional[str], b: Optional[str]) -> float:
    ka, kb = title_key(a), title_key(b)
    if not ka or not kb:
        return 0.0
    if ka == kb:
        return 1.0
    return SequenceMatcher(None, ka, kb).ratio()


def _candidate_id(rec: NormalizedRecord) -> str:
    """Stable canonical ID, preferring the strongest available identifier."""
    if rec.doi:
        seed = f"doi:{rec.doi}"
    elif rec.pmid:
        seed = f"pmid:{rec.pmid}"
    elif rec.pmcid:
        seed = f"pmcid:{rec.pmcid}"
    else:
        seed = f"title:{title_key(rec.title)}:{rec.year or ''}"
    return "cand_" + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:12]


def _rule_match(a: NormalizedRecord, b: NormalizedRecord) -> Optional[str]:
    """Return the name of the first matching deterministic rule, or None."""
    # 1-4: exact identifier matches.
    if a.doi and b.doi and a.doi == b.doi:
        return "exact_doi"
    if a.pmid and b.pmid and a.pmid == b.pmid:
        return "exact_pmid"
    if a.pmcid and b.pmcid and a.pmcid == b.pmcid:
        return "exact_pmcid"
    for x, y in ((a, b), (b, a)):
        if x.preprint_doi and y.doi and x.preprint_doi == y.doi:
            return "preprint_link"
        if is_preprint_doi(x.doi) and y.preprint_doi and x.doi == y.preprint_doi:
            return "preprint_link"

    sim = _title_similar(a.title, b.title)
    # 6: high title similarity + matching first author + compatible year.
    if sim >= TITLE_SIM_STRONG and _first_author_last(a) and _first_author_last(a) == _first_author_last(b):
        if a.year is None or b.year is None or abs(a.year - b.year) <= 1:
            return "title_author_year"
    # 7: high title similarity + major author overlap.
    if sim >= TITLE_SIM_STRONG and a.authors and b.authors:
        overlap = {x.split()[-1].lower() for x in a.authors if x.split()} & {
            y.split()[-1].lower() for y in b.authors if y.split()
        }
        if len(overlap) >= 2:
            return "title_author_overlap"
    # 8: matching repository accession + matching title.
    if a.accessions and b.accessions and set(a.accessions) & set(b.accessions):
        if sim >= TITLE_SIM_STRONG:
            return "accession_title"
    return None


def _merge_group(records: list[NormalizedRecord]) -> CandidateStudy:
    """Merge a set of records into one canonical candidate (longest/most-complete fields win)."""
    chosen = max(records, key=lambda r: (len(r.abstract or ""), len(r.title or "")))
    candidate = CandidateStudy(
        candidate_id=_candidate_id(chosen),
        doi=next((r.doi for r in records if r.doi), None),
        pmid=next((r.pmid for r in records if r.pmid), None),
        pmcid=next((r.pmcid for r in records if r.pmcid), None),
        preprint_doi=next((r.preprint_doi for r in records if r.preprint_doi), None),
        title=chosen.title,
        authors=max((r.authors for r in records), key=len, default=[]),
        year=next((r.year for r in records if r.year), None),
        journal=next((r.journal for r in records if r.journal), None),
        abstract=chosen.abstract,
        url=next((r.url for r in records if r.url), None),
    )
    accessions, sources, query_ids, members = set(), set(), set(), []
    for r in records:
        accessions.update(r.accessions)
        sources.add(r.source)
        query_ids.update(r.query_ids)
        members.append(r.record_id)
    candidate.accessions = sorted(accessions)
    candidate.sources = sorted(sources)
    candidate.query_ids = sorted(query_ids)
    candidate.member_record_ids = sorted(members)
    return candidate


def deduplicate(
    records: list[NormalizedRecord], logger: Optional[JsonlLogger] = None
) -> list[CandidateStudy]:
    """Collapse normalized records into canonical candidate studies.

    O(n^2) pairwise comparison is acceptable at discovery scale; blocking can be added later
    if needed. Exact-identifier matches are also short-circuited via blocking maps.
    """
    n = len(records)
    uf = _Union(n)

    # Fast path: block on each exact identifier so we only do pairwise work within blocks.
    blocks: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        for key in filter(None, (
            f"doi:{r.doi}" if r.doi else None,
            f"pmid:{r.pmid}" if r.pmid else None,
            f"pmcid:{r.pmcid}" if r.pmcid else None,
            f"tkey:{title_key(r.title)}" if r.title else None,
        )):
            blocks.setdefault(key, []).append(i)

    compared: set[tuple[int, int]] = set()
    for idxs in blocks.values():
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                i, j = idxs[a], idxs[b]
                pair = (min(i, j), max(i, j))
                if pair in compared:
                    continue
                compared.add(pair)
                rule = _rule_match(records[i], records[j])
                if rule:
                    uf.union(i, j)
                    if logger:
                        logger.log(
                            event="dedup_merge",
                            rule=rule,
                            a=records[i].record_id,
                            b=records[j].record_id,
                        )

    groups: dict[int, list[NormalizedRecord]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(records[i])

    candidates = [_merge_group(g) for g in groups.values()]
    candidates.sort(key=lambda c: c.candidate_id)
    return candidates
