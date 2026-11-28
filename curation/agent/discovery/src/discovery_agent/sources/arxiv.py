"""arXiv adapter via the arXiv Atom API (https://export.arxiv.org/api/query).

Supports both concept search (ti/abs field queries) and direct title lookup. Responses are
Atom XML, parsed for title, abstract, authors, year, DOI, and arXiv id.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Optional

from ..models import NormalizedRecord, Query, RawRecord
from ..normalization import normalize_doi, normalize_title, normalize_year
from .base import Source

_ATOM = "{http://www.w3.org/2005/Atom}"
_ARXIV = "{http://arxiv.org/schemas/atom}"


class ArxivSource(Source):
    def build_query_string(self, query: Query) -> str:
        if query.search_type == "title":
            return f'ti:"{query.clauses[0][0]}"'
        clause_strings = []
        for clause in query.clauses:
            terms = []
            for term in clause:
                value = f'"{term}"' if " " in term else term
                terms.append(f"(ti:{value} OR abs:{value})")
            clause_strings.append("(" + " OR ".join(terms) + ")")
        return " AND ".join(clause_strings)

    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        search_query = self.build_query_string(query)
        page_size = min(int(self.source_cfg.get("page_size", 50)), max_records)
        cache_key = self.cache.make_key(self.name, "search", search_query, max_records)

        def fetch() -> dict[str, Any]:
            params = {
                "search_query": search_query,
                "start": 0,
                "max_results": page_size,
            }
            url = f"{self.source_cfg['base_url']}/query"
            resp = self._request("GET", url, params=params)
            entries = _parse_feed(resp.text)
            return {"entries": entries[:max_records]}

        payload, hit = self._cached_json("arxiv", cache_key, fetch)
        self.search_log.log(
            event="search",
            source=self.name,
            query_id=query.query_id,
            query_text=search_query,
            result_count=len(payload["entries"]),
            cache_hit=hit,
        )

        records: list[RawRecord] = []
        for rank, entry in enumerate(payload["entries"]):
            records.append(
                RawRecord(
                    source=self.name,
                    source_id=entry.get("arxiv_id", f"arxiv-{rank}"),
                    query_id=query.query_id,
                    rank=rank,
                    raw=entry,
                )
            )
        return records

    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        r = raw.raw
        arxiv_id = r.get("arxiv_id", raw.source_id)
        base_id = arxiv_id.split("v")[0] if arxiv_id else arxiv_id
        return NormalizedRecord(
            source=self.name,
            source_id=arxiv_id,
            doi=normalize_doi(r.get("doi")),
            preprint_doi=normalize_doi(f"10.48550/arXiv.{base_id}") if base_id else None,
            title=normalize_title(r.get("title")),
            authors=list(r.get("authors", [])),
            year=normalize_year(r.get("published")),
            journal=r.get("journal_ref") or "arXiv",
            abstract=r.get("summary"),
            url=r.get("url") or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None),
            query_ids=[raw.query_id],
            ranks={raw.query_id: raw.rank} if raw.rank is not None else {},
        )


def _text(node: Optional[ET.Element]) -> Optional[str]:
    if node is None:
        return None
    return " ".join(node.text.split()) if node.text else None


def _parse_feed(xml_text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out

    for entry in root.findall(f"{_ATOM}entry"):
        id_url = _text(entry.find(f"{_ATOM}id")) or ""
        arxiv_id = id_url.rstrip("/").split("/abs/")[-1] if "/abs/" in id_url else id_url.rsplit("/", 1)[-1]
        authors = [
            _text(a.find(f"{_ATOM}name"))
            for a in entry.findall(f"{_ATOM}author")
            if _text(a.find(f"{_ATOM}name"))
        ]
        out.append(
            {
                "arxiv_id": arxiv_id,
                "title": _text(entry.find(f"{_ATOM}title")),
                "summary": _text(entry.find(f"{_ATOM}summary")),
                "authors": authors,
                "published": _text(entry.find(f"{_ATOM}published")),
                "doi": _text(entry.find(f"{_ARXIV}doi")),
                "journal_ref": _text(entry.find(f"{_ARXIV}journal_ref")),
                "url": id_url or None,
            }
        )
    return out
