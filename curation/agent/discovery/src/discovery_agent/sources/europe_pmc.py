"""Europe PMC adapter via the REST search API (resultType=core for abstracts/metadata)."""

from __future__ import annotations

from typing import Any

from ..models import NormalizedRecord, Query, RawRecord
from ..normalization import (
    normalize_doi,
    normalize_pmcid,
    normalize_pmid,
    normalize_title,
    normalize_year,
)
from .base import Source


class EuropePMCSource(Source):
    def build_query_string(self, query: Query) -> str:
        if query.search_type == "title":
            return f'TITLE:"{query.clauses[0][0]}"'
        field = self.source_cfg.get("field", "")
        clause_strings = []
        for clause in query.clauses:
            terms = []
            for term in clause:
                value = f'"{term}"' if " " in term else term
                terms.append(f"{field}:{value}" if field else value)
            clause_strings.append("(" + " OR ".join(terms) + ")")
        return " AND ".join(clause_strings)

    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        term = self.build_query_string(query)
        # Europe PMC allows pageSize up to 1000 in a single request; fetch up to max_records so
        # the per-query cap actually takes effect (was hard-limited to 100). Default sort is
        # relevance.
        page_size = min(int(max_records), 1000)
        cache_key = self.cache.make_key(self.name, "search", term, max_records)

        def fetch() -> dict[str, Any]:
            params = {
                "query": term,
                "format": "json",
                "pageSize": page_size,
                "resultType": "core",
            }
            url = f"{self.source_cfg['base_url']}/search"
            resp = self._request("GET", url, params=params)
            data = resp.json()
            results = data.get("resultList", {}).get("result", [])[:max_records]
            return {"results": results, "hitCount": data.get("hitCount")}

        payload, hit = self._cached_json("europe_pmc", cache_key, fetch)
        self.search_log.log(
            event="search",
            source=self.name,
            query_id=query.query_id,
            query_text=term,
            result_count=len(payload["results"]),
            total_available=payload.get("hitCount"),
            cache_hit=hit,
        )

        records: list[RawRecord] = []
        for rank, item in enumerate(payload["results"]):
            source_id = item.get("id") or item.get("doi") or f"epmc-{rank}"
            records.append(
                RawRecord(
                    source=self.name,
                    source_id=str(source_id),
                    query_id=query.query_id,
                    rank=rank,
                    raw=item,
                )
            )
        return records

    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        r = raw.raw
        authors = []
        for au in r.get("authorList", {}).get("author", []) if isinstance(r.get("authorList"), dict) else []:
            full = au.get("fullName") or au.get("lastName")
            if full:
                authors.append(full)
        if not authors and r.get("authorString"):
            authors = [a.strip() for a in r["authorString"].rstrip(".").split(",") if a.strip()]

        accessions: list[str] = []
        acc = r.get("dbCrossReferenceList", {})
        if isinstance(acc, dict):
            for db in acc.get("dbCrossReference", []):
                for info in db.get("dbCrossReferenceInfo", []) if isinstance(db, dict) else []:
                    if info.get("info1"):
                        accessions.append(str(info["info1"]))

        return NormalizedRecord(
            source=self.name,
            source_id=raw.source_id,
            doi=normalize_doi(r.get("doi")),
            pmid=normalize_pmid(r.get("pmid")),
            pmcid=normalize_pmcid(r.get("pmcid")),
            title=normalize_title(r.get("title")),
            authors=authors,
            year=normalize_year(r.get("pubYear")),
            journal=(r.get("journalInfo", {}) or {}).get("journal", {}).get("title")
            or r.get("journalTitle"),
            abstract=r.get("abstractText"),
            url=f"https://europepmc.org/article/{r.get('source', 'MED')}/{r.get('id', '')}",
            accessions=accessions,
            query_ids=[raw.query_id],
            ranks={raw.query_id: raw.rank} if raw.rank is not None else {},
        )
