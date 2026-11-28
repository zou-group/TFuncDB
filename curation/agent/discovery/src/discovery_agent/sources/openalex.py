"""OpenAlex adapter (https://api.openalex.org).

Broad, full-text-indexed coverage of published *and* preprint literature with relevance
ranking and no API key required. Complements PubMed/EuropePMC: OpenAlex indexes works the
others miss (preprints, additional venues) and ranks by relevance.

Query model: OpenAlex ``search`` does a relevance search over title/abstract/fulltext. Our
conceptual AND-of-OR query is approximated by joining one representative (quoted) phrase per
clause — space-separated phrases are ANDed by the search engine. Results come back
relevance-ranked, so canonical papers surface within the per-query window.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from ..models import NormalizedRecord, Query, RawRecord
from ..normalization import (
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_title,
    normalize_year,
)
from .base import Source


def _reconstruct_abstract(inv: Optional[dict]) -> Optional[str]:
    """Rebuild plain text from OpenAlex's ``abstract_inverted_index`` ({word: [positions]})."""
    if not inv:
        return None
    positions: dict[int, str] = {}
    for word, locs in inv.items():
        for p in locs:
            positions[p] = word
    return " ".join(positions[i] for i in sorted(positions)) or None


class OpenAlexSource(Source):
    def build_query_string(self, query: Query) -> str:
        if query.search_type == "title":
            return query.clauses[0][0]
        # One representative phrase per clause; quote multiword phrases so they match as units.
        parts = []
        for clause in query.clauses:
            if clause:
                term = clause[0]
                parts.append(f'"{term}"' if " " in term else term)
        return " ".join(parts)

    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        term = self.build_query_string(query)
        # OpenAlex is relevance-ranked, so the first page is plenty; cap to one page to keep the
        # request count low and stay well under the rate limit.
        max_records = min(int(max_records), int(self.source_cfg.get("max_records", 200)))
        per_page = min(int(self.source_cfg.get("page_size", 200)), 200)
        cache_key = self.cache.make_key(self.name, "search", term, max_records, query.search_type)

        def fetch() -> dict[str, Any]:
            url = f"{self.source_cfg['base_url']}/works"
            mailto = os.environ.get(self.source_cfg.get("mailto_env", ""), "")
            search_field = "title.search" if query.search_type == "title" else "default.search"
            results: list[dict] = []
            cursor = "*"
            total: Optional[int] = None
            while len(results) < max_records and cursor:
                params = {
                    "filter": f"{search_field}:{term}",
                    "per-page": min(per_page, max_records - len(results)),
                    "cursor": cursor,
                }
                if mailto:
                    params["mailto"] = mailto
                resp = self._request("GET", url, params=params)
                data = resp.json()
                page = data.get("results", [])
                results.extend(page)
                total = data.get("meta", {}).get("count", total)
                cursor = data.get("meta", {}).get("next_cursor")
                if not page:
                    break
            return {"results": results[:max_records], "count": total}

        payload, hit = self._cached_json("openalex", cache_key, fetch)
        self.search_log.log(
            event="search", source=self.name, query_id=query.query_id, query_text=term,
            result_count=len(payload["results"]), total_available=payload.get("count"),
            cache_hit=hit,
        )

        records: list[RawRecord] = []
        for rank, item in enumerate(payload["results"]):
            source_id = (item.get("id") or "").rsplit("/", 1)[-1] or f"openalex-{rank}"
            records.append(RawRecord(
                source=self.name, source_id=source_id, query_id=query.query_id,
                rank=rank, raw=item,
            ))
        return records

    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        r = raw.raw
        ids = r.get("ids", {}) or {}
        authors = [
            a["author"]["display_name"]
            for a in r.get("authorships", []) or []
            if a.get("author") and a["author"].get("display_name")
        ]
        return NormalizedRecord(
            source=self.name,
            source_id=raw.source_id,
            doi=normalize_doi(r.get("doi") or ids.get("doi")),
            pmid=normalize_pmid(ids.get("pmid")),
            pmcid=normalize_pmcid(ids.get("pmcid")),
            title=normalize_title(r.get("display_name") or r.get("title")),
            authors=authors,
            year=normalize_year(r.get("publication_year")),
            journal=((r.get("primary_location") or {}).get("source") or {}).get("display_name"),
            abstract=_reconstruct_abstract(r.get("abstract_inverted_index")),
            url=r.get("id"),
            query_ids=[raw.query_id],
            ranks={raw.query_id: raw.rank} if raw.rank is not None else {},
        )
