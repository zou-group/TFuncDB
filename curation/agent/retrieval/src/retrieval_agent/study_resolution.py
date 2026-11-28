"""Step 2: canonical study resolution.

Given a seed (DOI/PMID/PMCID/title or a discovery handoff record), build the best identity
graph for the *one* requested study by combining targeted, identifier-keyed lookups:

- NCBI ID Converter  (DOI <-> PMID <-> PMCID),
- Europe PMC core record (title/authors/year/journal, full-text URLs, open-access + license,
  and cross-referenced database accessions).

This is deliberately narrow — it resolves identity for a known study, not broad discovery.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .checksums import classify_accession, study_id_for
from .config import Config
from .logging_utils import JsonlLogger
from .models import CanonicalStudyRecord, RetrievalRequest
from .adapters.base import HttpClient

_DOI_PREFIX_RE = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)", re.IGNORECASE)
_PMCID_RE = re.compile(r"PMC\d+", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d+")


def _norm_doi(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    doi = _DOI_PREFIX_RE.sub("", value.strip()).lower().rstrip(".")
    return doi or None


def _norm_pmid(value: Any) -> Optional[str]:
    if value is None:
        return None
    m = _DIGITS_RE.search(str(value))
    return m.group(0) if m else None


def _norm_pmcid(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    m = _PMCID_RE.search(str(value))
    if not m:
        return None
    return "PMC" + re.sub(r"\D", "", m.group(0))


class StudyResolver:
    def __init__(self, cfg: Config, http: HttpClient, log: JsonlLogger) -> None:
        self.cfg = cfg
        self.http = http
        self.log = log

    def resolve(self, request: RetrievalRequest) -> CanonicalStudyRecord:
        doi = pmid = pmcid = preprint_doi = title = None
        accessions: list[str] = []
        sources: dict[str, str] = {}

        # 1. Seed the graph from the request.
        if request.input_type == "doi":
            doi = _norm_doi(request.input_value)
            sources["doi"] = "seed"
        elif request.input_type == "pmid":
            pmid = _norm_pmid(request.input_value)
            sources["pmid"] = "seed"
        elif request.input_type == "pmcid":
            pmcid = _norm_pmcid(request.input_value)
            sources["pmcid"] = "seed"
        elif request.input_type == "title":
            title = request.input_value.strip()
            sources["title"] = "seed"
        elif request.input_type == "study_json":
            seed = request.upstream_provenance or {}
            doi = _norm_doi(seed.get("doi"))
            pmid = _norm_pmid(seed.get("pmid"))
            pmcid = _norm_pmcid(seed.get("pmcid"))
            preprint_doi = _norm_doi(seed.get("preprint_doi"))
            title = (seed.get("title") or "").strip() or None
            accessions = list(seed.get("accessions", []) or [])
            for k, v in (("doi", doi), ("pmid", pmid), ("pmcid", pmcid), ("title", title)):
                if v:
                    sources[k] = "discovery_handoff"

        # 2. Title-only: resolve to identifiers via a targeted Europe PMC title lookup.
        if title and not (doi or pmid or pmcid):
            rec = self._epmc_record(f'TITLE:"{title}"')
            if rec:
                doi = doi or _norm_doi(rec.get("doi"))
                pmid = pmid or _norm_pmid(rec.get("pmid"))
                pmcid = pmcid or _norm_pmcid(rec.get("pmcid"))
                for k in ("doi", "pmid", "pmcid"):
                    if locals().get(k):
                        sources.setdefault(k, "europe_pmc_title")

        # 3. ID converter: fill the missing members of {doi, pmid, pmcid}.
        conv = self._idconv(doi or pmcid or pmid)
        if conv:
            if not doi and conv.get("doi"):
                doi, sources["doi"] = _norm_doi(conv["doi"]), "ncbi_idconv"
            if not pmid and conv.get("pmid"):
                pmid, sources["pmid"] = _norm_pmid(conv["pmid"]), "ncbi_idconv"
            if not pmcid and conv.get("pmcid"):
                pmcid, sources["pmcid"] = _norm_pmcid(conv["pmcid"]), "ncbi_idconv"

        # 4. Europe PMC core record for metadata, full-text URLs, license, accessions.
        query = None
        if doi:
            query = f'DOI:"{doi}"'
        elif pmcid:
            query = f"PMCID:{pmcid}"
        elif pmid:
            query = f"EXT_ID:{pmid} AND SRC:MED"
        rec = self._epmc_record(query) if query else None

        title2 = year = journal = None
        authors: list[str] = []
        landing_page_url = publisher_url = pdf_url = None
        is_open_access = None
        if rec:
            title2 = (rec.get("title") or "").strip() or None
            year = _to_int(rec.get("pubYear"))
            journal = ((rec.get("journalInfo") or {}).get("journal") or {}).get("title")
            authors = _split_authors(rec.get("authorString"))
            is_open_access = (rec.get("isOpenAccess") == "Y")
            landing_page_url, pdf_url = _epmc_fulltext_urls(rec)
            accessions = _merge(accessions, _epmc_accessions(rec))
            if title2 and not title:
                sources["title"] = "europe_pmc"

        # 4b. Targeted PMID->GEO accession links (elink pubmed->gds). Europe PMC's cross-refs
        # are often incomplete; elink reliably surfaces a study's deposited GEO series.
        if pmid:
            geo_accs = self._elink_geo(pmid)
            if geo_accs:
                accessions = _merge(accessions, geo_accs)
                for a in geo_accs:
                    sources.setdefault(f"accession:{a}", "ncbi_elink")

        # 5. Assemble canonical links + identity.
        title = title or title2
        if doi and not landing_page_url:
            landing_page_url = f"https://doi.org/{doi}"
        if doi:
            publisher_url = f"https://doi.org/{doi}"

        best = doi or pmcid or pmid or (re.sub(r"[^a-z0-9]+", "", title.lower()) if title else "")
        if not best:
            best = f"{request.input_type}:{request.input_value}"
        study_id = study_id_for(best)

        accessions = _clean_accessions(accessions)
        repo_links = [a for a in accessions]

        study = CanonicalStudyRecord(
            study_id=study_id,
            best_canonical_identifier=best,
            doi=doi, pmid=pmid, pmcid=pmcid, preprint_doi=preprint_doi,
            title=title, authors=authors, year=year, journal=journal,
            landing_page_url=landing_page_url, publisher_url=publisher_url, pdf_url=pdf_url,
            repository_links=repo_links, accessions=accessions,
            identifier_sources=sources, is_open_access=is_open_access,
        )
        self.log.log(
            event="study_resolved", study_id=study_id, doi=doi, pmid=pmid, pmcid=pmcid,
            n_accessions=len(accessions), open_access=is_open_access,
        )
        return study

    # -- external lookups ----------------------------------------------------------
    def _idconv(self, ident: Optional[str]) -> Optional[dict[str, Any]]:
        if not ident:
            return None
        rcfg = self.cfg.resolvers().get("ncbi_idconv", {})
        base = rcfg.get("base_url", "https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/")
        params = {"ids": ident, "format": "json", "tool": rcfg.get("tool_name", "retrieval-agent")}
        data, hit = self.http.get_json(base, params=params, namespace="idconv")
        if not isinstance(data, dict):
            return None
        records = data.get("records") or []
        if not records:
            return None
        rec = records[0]
        if rec.get("errmsg") or rec.get("status") == "error":
            self.log.log(event="idconv_error", ident=ident, errmsg=rec.get("errmsg"))
            return None
        return rec

    def _elink_geo(self, pmid: str) -> list[str]:
        """Resolve GEO series accessions linked to a PMID via elink (pubmed->gds) + esummary."""
        rcfg = self.cfg.resolvers().get("ncbi_eutils", {})
        base = rcfg.get("base_url", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils").rstrip("/")
        link_params = {"dbfrom": "pubmed", "db": "gds", "id": pmid, "retmode": "json"}
        data, _ = self.http.get_json(f"{base}/elink.fcgi", params=link_params, namespace="eutils_elink")
        uids: list[str] = []
        if isinstance(data, dict):
            for linkset in data.get("linksets", []) or []:
                for ldb in linkset.get("linksetdbs", []) or []:
                    if ldb.get("dbto") == "gds":
                        uids.extend(str(u) for u in (ldb.get("links") or []))
        if not uids:
            return []
        sum_params = {"db": "gds", "id": ",".join(uids[:20]), "retmode": "json"}
        summ, _ = self.http.get_json(f"{base}/esummary.fcgi", params=sum_params, namespace="eutils_esummary")
        accs: list[str] = []
        if isinstance(summ, dict):
            result = summ.get("result", {})
            for uid in result.get("uids", []) or []:
                acc = (result.get(uid) or {}).get("accession")
                if acc:
                    accs.append(str(acc))
        return accs

    def _epmc_record(self, query: Optional[str]) -> Optional[dict[str, Any]]:
        if not query:
            return None
        rcfg = self.cfg.resolvers().get("europe_pmc", {})
        base = rcfg.get("base_url", "https://www.ebi.ac.uk/europepmc/webservices/rest").rstrip("/")
        params = {"query": query, "format": "json", "resultType": "core", "pageSize": 1}
        data, hit = self.http.get_json(f"{base}/search", params=params, namespace="europe_pmc")
        if not isinstance(data, dict):
            return None
        results = (data.get("resultList") or {}).get("result") or []
        return results[0] if results else None


# --------------------------------------------------------------------------------------
# Europe PMC record helpers
# --------------------------------------------------------------------------------------
def _to_int(value: Any) -> Optional[int]:
    try:
        return int(str(value)[:4])
    except (TypeError, ValueError):
        return None


def _split_authors(author_string: Optional[str]) -> list[str]:
    if not author_string:
        return []
    return [a.strip().rstrip(".") for a in author_string.split(",") if a.strip()]


def _epmc_fulltext_urls(rec: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Pull a landing-page URL and a PDF URL from a Europe PMC ``fullTextUrlList``."""
    landing = pdf = None
    for entry in ((rec.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
        style = (entry.get("documentStyle") or "").lower()
        url = entry.get("url")
        if not url:
            continue
        if style == "pdf" and not pdf:
            pdf = url
        elif style in ("html", "doi") and not landing:
            landing = url
    return landing, pdf


def _epmc_accessions(rec: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for xref in ((rec.get("dbCrossReferenceList") or {}).get("dbCrossReference") or []):
        info = xref.get("dbCrossReferenceInfo") or []
        for item in info:
            acc = item.get("info1") or item.get("info2")
            if acc:
                out.append(str(acc).strip())
    return out


def _merge(a: list[str], b: list[str]) -> list[str]:
    return list(a) + [x for x in b if x not in a]


def _clean_accessions(accessions: list[str]) -> list[str]:
    """Keep only recognizable, de-duplicated accessions (uppercased)."""
    seen: dict[str, None] = {}
    for acc in accessions:
        acc = (acc or "").strip().upper()
        if acc and classify_accession(acc):
            seen.setdefault(acc, None)
    return list(seen.keys())
