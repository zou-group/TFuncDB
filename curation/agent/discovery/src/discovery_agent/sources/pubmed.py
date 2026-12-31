"""PubMed adapter via NCBI E-utilities (esearch + efetch).

Two-step: esearch returns PMIDs for a query; efetch returns full records (XML) which we parse
for title, abstract, authors, year, journal, DOI, and PMCID.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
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


class PubMedSource(Source):
    def build_query_string(self, query: Query) -> str:
        if query.search_type == "title":
            # Pass the title unquoted and restrict the whole term to the Title field via the
            # esearch `field` parameter (see _esearch). An embedded "...[Title]" phrase tag or
            # a quoted phrase triggers PubMed's "phrase not found" warning and returns nothing.
            return query.clauses[0][0]
        field = self.source_cfg.get("field_tag", "")
        clause_strings = []
        for clause in query.clauses:
            terms = []
            for term in clause:
                quoted = f'"{term}"' if " " in term else term
                terms.append(f"{quoted}{field}" if field else quoted)
            clause_strings.append("(" + " OR ".join(terms) + ")")
        return " AND ".join(clause_strings)

    def _common_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"db": "pubmed"}
        api_key = os.environ.get(self.source_cfg.get("api_key_env", ""), "")
        if api_key:
            params["api_key"] = api_key
        email = os.environ.get(self.source_cfg.get("email_env", ""), "")
        if email:
            params["email"] = email
        params["tool"] = self.source_cfg.get("tool_name", "discovery-agent")
        return params

    def _esearch(self, term: str, max_records: int, field: Optional[str] = None) -> dict[str, Any]:
        # retmax up to max_records in one call (esearch allows large retmax). Crucially, sort by
        # relevance — the API default is "most recent", which truncates older canonical papers
        # out of the per-query window and silently caps recall.
        retmax = min(int(max_records), 10000)
        params = self._common_params()
        params.update({"term": term, "retmode": "json", "retmax": retmax, "retstart": 0})
        if query_sort := (None if field == "title" else self.source_cfg.get("sort", "relevance")):
            params["sort"] = query_sort
        if field:
            params["field"] = field
        url = f"{self.source_cfg['base_url']}/esearch.fcgi"
        resp = self._request("GET", url, params=params)
        return resp.json()

    def _efetch(self, pmids: list[str]) -> str:
        # POST (not GET) so large id batches don't blow the URL length limit.
        params = self._common_params()
        params.update({"retmode": "xml"})
        url = f"{self.source_cfg['base_url']}/efetch.fcgi"
        resp = self._request("POST", url, params=params, data={"id": ",".join(pmids)})
        return resp.text

    def search(self, query: Query, max_records: int) -> list[RawRecord]:
        term = self.build_query_string(query)
        field = "title" if query.search_type == "title" else None
        cache_key = self.cache.make_key(self.name, "search", term, max_records, field)
        batch_size = int(self.source_cfg.get("efetch_batch", 200))

        def fetch_search() -> dict[str, Any]:
            data = self._esearch(term, max_records, field=field)
            ids = data.get("esearchresult", {}).get("idlist", [])[:max_records]
            count = data.get("esearchresult", {}).get("count", "0")
            articles: dict[str, Any] = {}
            for i in range(0, len(ids), batch_size):  # batched efetch to respect URL/id limits
                articles.update(_parse_articles(self._efetch(ids[i:i + batch_size])))
            return {"ids": ids, "count": count, "articles": articles}

        payload, hit = self._cached_json("pubmed", cache_key, fetch_search)
        self.search_log.log(
            event="search",
            source=self.name,
            query_id=query.query_id,
            query_text=term,
            result_count=len(payload["ids"]),
            total_available=payload.get("count"),
            cache_hit=hit,
        )

        parsed = payload.get("articles") or {}
        records: list[RawRecord] = []
        for rank, pmid in enumerate(payload["ids"]):
            records.append(
                RawRecord(
                    source=self.name,
                    source_id=pmid,
                    query_id=query.query_id,
                    rank=rank,
                    raw=parsed.get(pmid, {"pmid": pmid}),
                )
            )
        return records

    def normalize(self, raw: RawRecord) -> NormalizedRecord:
        r = raw.raw
        return NormalizedRecord(
            source=self.name,
            source_id=raw.source_id,
            pmid=normalize_pmid(r.get("pmid") or raw.source_id),
            doi=normalize_doi(r.get("doi")),
            pmcid=normalize_pmcid(r.get("pmcid")),
            title=normalize_title(r.get("title")),
            authors=list(r.get("authors", [])),
            year=normalize_year(r.get("year")),
            journal=r.get("journal"),
            abstract=r.get("abstract"),
            url=f"https://pubmed.ncbi.nlm.nih.gov/{raw.source_id}/",
            query_ids=[raw.query_id],
            ranks={raw.query_id: raw.rank} if raw.rank is not None else {},
        )


def _text(node: Optional[ET.Element]) -> Optional[str]:
    if node is None:
        return None
    return "".join(node.itertext()).strip() or None


def _parse_articles(xml_text: str) -> dict[str, dict[str, Any]]:
    """Parse an efetch PubmedArticleSet into {pmid: fields}."""
    out: dict[str, dict[str, Any]] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out

    for article in root.findall(".//PubmedArticle"):
        medline = article.find(".//MedlineCitation")
        if medline is None:
            continue
        pmid_node = medline.find("PMID")
        pmid = _text(pmid_node)
        if not pmid:
            continue

        art = medline.find("Article")
        title = _text(art.find("ArticleTitle")) if art is not None else None

        # Abstract may be split into multiple AbstractText sections.
        abstract_parts = []
        if art is not None:
            for at in art.findall(".//Abstract/AbstractText"):
                label = at.get("Label")
                txt = _text(at)
                if txt:
                    abstract_parts.append(f"{label}: {txt}" if label else txt)
        abstract = " ".join(abstract_parts) or None

        authors = []
        if art is not None:
            for au in art.findall(".//AuthorList/Author"):
                last = _text(au.find("LastName"))
                initials = _text(au.find("Initials"))
                collective = _text(au.find("CollectiveName"))
                if last:
                    authors.append(f"{last} {initials}".strip() if initials else last)
                elif collective:
                    authors.append(collective)

        year = None
        if art is not None:
            year = _text(art.find(".//Journal/JournalIssue/PubDate/Year")) or _text(
                art.find(".//Journal/JournalIssue/PubDate/MedlineDate")
            )
        journal = _text(art.find(".//Journal/Title")) if art is not None else None

        doi = pmcid = None
        for aid in article.findall(".//ArticleIdList/ArticleId"):
            id_type = aid.get("IdType")
            if id_type == "doi":
                doi = _text(aid)
            elif id_type == "pmc":
                pmcid = _text(aid)

        out[pmid] = {
            "pmid": pmid,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "year": year,
            "journal": journal,
            "doi": doi,
            "pmcid": pmcid,
        }
    return out
