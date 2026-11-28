"""Agent-native fetch tools for the retrieval planner.

These wrap the deterministic network + validation layer as a small set of verbs the LLM planner
calls when the deterministic waterfall leaves a gap (e.g. the manuscript was never fetched). They
are *agent-native*: typed JSON schemas, clear "call this when…" descriptions, structured results
the model reasons over, idempotent, and safe.

The contract that keeps the planner honest: **the validator decides truth, not the model.**
``fetch_file`` downloads bytes and runs the same magic-byte/HTML-interstitial validation as the
deterministic fetcher; a gated PDF that returns an HTML page comes back ``validated=False,
access_status=...`` and is *not* added to the inventory. The model can ask to fetch anything, but
only validated bytes become assets.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Optional

from ...checksums import sha1_hex
from ..accession_miner import AccessionRepositoryMiner
from ..models import AssetEvidence, ResearchAsset
from ..normalize import asset_id_for, canonical_url, filename_from_url
from ..validation import validate_file

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_WS_RE = re.compile(r"\s+")


def _strip_markup(text: str) -> str:
    """HTML/XML -> readable prose: drop scripts/styles + tags, unescape entities, collapse space."""
    t = _SCRIPT_RE.sub(" ", text or "")
    t = _TAG_RE.sub(" ", t)
    return _WS_RE.sub(" ", html.unescape(t)).strip()

# Map the planner's declared intent to an asset_type for anything that validates.
_KIND_TYPE = {
    "manuscript_pdf": "article", "manuscript_xml": "article", "manuscript_html": "article",
    "supplement": "supplement", "source_data": "source_data", "data": "processed_data_repo",
}

# Sidecar listing what the (uncached) planner recovered, so a later run re-adopts those files
# deterministically — closing the gap before the planner fires and keeping replays cost-free.
RECOVERED_FILENAME = "planner_recovered.json"


def _make_asset(study_id: str, url: str, atype: str, label: str, local_path,
                res, detail: str) -> ResearchAsset:
    """Build a validated planner asset from a validation result (shared by fetch + replay)."""
    cu = canonical_url(url)
    return ResearchAsset(
        asset_id=asset_id_for(study_id, atype, cu or url),
        parent_article_id=study_id, label=label, asset_type=atype, url=url,
        source="llm", file_type=res.detected_type, access_status="open",
        checksum=res.checksum, size_bytes=res.size_bytes, local_path=str(local_path),
        validated=True, confidence=0.6, canonical_url=cu,
        evidence=[AssetEvidence(source="llm", detail=detail, locator="planner", url=url,
                                confidence=0.6)],
    )


def persist_recovered(raw_root, study_id: str, assets: list[ResearchAsset]) -> None:
    """Record planner-recovered file assets so a later run re-adopts them without re-calling the LLM."""
    recs = [{"asset_type": a.asset_type, "url": a.url, "label": a.label, "local_path": a.local_path}
            for a in assets if a.local_path and a.url]
    if not recs:
        return
    path = Path(raw_root) / study_id / RECOVERED_FILENAME
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema": 1, "study_id": study_id, "assets": recs}, indent=2),
                        encoding="utf-8")
    except OSError:
        pass


def load_recovered(raw_root, study_id: str) -> list[ResearchAsset]:
    """Re-adopt previously planner-recovered files as deterministic candidates (re-validated).

    Stale entries (file gone, truncated, or no longer passing validation) are silently dropped, so
    this never resurrects a deleted or corrupt download.
    """
    path = Path(raw_root) / study_id / RECOVERED_FILENAME
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out: list[ResearchAsset] = []
    for rec in data.get("assets", []):
        lp, url = rec.get("local_path"), rec.get("url")
        if not lp or not url:
            continue
        p = Path(lp)
        if not (p.exists() and p.stat().st_size > 0):
            continue
        res = validate_file(p)
        if not res.validated:
            continue
        out.append(_make_asset(study_id, url, rec.get("asset_type") or "unknown",
                               rec.get("label") or p.name, p, res, "planner:replay"))
    return out


def tool_schemas(allow_code_exec: bool = False) -> list[dict]:
    """Anthropic tool definitions exposed to the planner.

    ``allow_code_exec`` appends the (gated, default-off) run_python tool.
    """
    schemas = [
        {
            "name": "head_url",
            "description": "Probe a URL without downloading the body (HTTP HEAD, with a ranged-GET "
                           "fallback). Call this to cheaply check whether a candidate full-text / "
                           "supplement URL exists and what content-type it serves, before fetching.",
            "input_schema": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "Absolute http(s) URL."}},
                "required": ["url"],
            },
        },
        {
            "name": "fetch_file",
            "description": "Download a URL and VALIDATE the bytes (magic bytes + interstitial/login "
                           "detection). Call this to actually retrieve the manuscript full text "
                           "(PDF or JATS XML) or a missing supplement. A result with validated=false "
                           "means the bytes were not a real file (e.g. a gated HTML page) and nothing "
                           "was added — try a different route. Only validated files enter the inventory.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "expected_kind": {
                        "type": "string",
                        "enum": ["manuscript_pdf", "manuscript_xml", "manuscript_html",
                                 "supplement", "source_data", "data"],
                        "description": "What you believe this URL is.",
                    },
                },
                "required": ["url", "expected_kind"],
            },
        },
        {
            "name": "query_pmc_oa_package",
            "description": "Look up the authoritative PMC Open Access package link for a PMCID via "
                           "NCBI's OA service. Use when an article is in PMC and you need the real "
                           "(often ftp) package href instead of guessing a path.",
            "input_schema": {
                "type": "object",
                "properties": {"pmcid": {"type": "string", "description": "e.g. PMC9939256"}},
                "required": ["pmcid"],
            },
        },
        {
            "name": "harvest_landing_page",
            "description": "Fetch an article/repository landing page and extract candidate file links "
                           "(PDFs, supplements, data) from its HTML. Use to discover download URLs you "
                           "don't already have, then head_url / fetch_file the promising ones.",
            "input_schema": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
        {
            "name": "read_source",
            "description": "Fetch a landing page / JATS / data-availability page and return its "
                           "CLEANED PROSE (tags stripped, truncated) so you can READ and reason about "
                           "where the files actually live — not just the links. Use this when the "
                           "publisher/repository is unfamiliar or a route is gated and you need to "
                           "understand the page (e.g. a Data Availability statement naming a repo).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "kind": {"type": "string", "enum": ["auto", "html", "jats", "data_availability"],
                             "description": "Hint for what you expect (optional)."},
                },
                "required": ["url"],
            },
        },
        {
            "name": "mine_accessions_in_text",
            "description": "Scan a block of text you have read for data/code accessions and "
                           "repositories (GEO/SRA/PRJNA/ENA/ArrayExpress/EGA/PXD/Zenodo/Figshare/"
                           "Dryad/GitHub/...), returning each as a structured target with its "
                           "canonical repository URL. Use on prose from read_source (e.g. 'deposited "
                           "in the ENA under PRJEB12345') to turn it into something you can fetch.",
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
        {
            "name": "query_repo_api",
            "description": "Resolve a data deposit / accession to concrete downloadable file URLs via "
                           "the repository's API: Zenodo or Figshare (by record id), or GEO/SRA/ENA "
                           "(by accession). Returns a file list (name + url) you can then fetch_file. "
                           "Use when you have an accession/deposit id but not the file URLs.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string",
                             "enum": ["zenodo", "figshare", "geo", "sra", "ena"]},
                    "id": {"type": "string", "description": "Record id or accession (e.g. 7062819, "
                                                            "GSE12345, PRJEB12345)."},
                },
                "required": ["repo", "id"],
            },
        },
    ]
    if allow_code_exec:
        schemas.append({
            "name": "run_python",
            "description": "Run a short Python snippet in a restricted sandbox to access or transform "
                           "data that no other tool can reach (bespoke scraping/parsing). Returns "
                           "stdout/stderr. Files it writes are still validated before becoming assets.",
            "input_schema": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        })
    return schemas


class FetchTools:
    """Stateful executor: dispatches tool calls and accumulates validated assets in ``collected``."""

    def __init__(self, http, study, raw_root: Path, harvester=None, log=None,
                 miner=None, cfg=None, allow_code_exec: bool = False) -> None:
        self.http = http
        self.study = study
        self.raw_root = Path(raw_root)
        self.harvester = harvester
        self.log = log
        self.miner = miner
        self.cfg = cfg
        self.allow_code_exec = allow_code_exec
        self.collected: list[ResearchAsset] = []
        self.calls: list[dict] = []  # trajectory for provenance

    # -- dispatch ------------------------------------------------------------------
    def dispatch(self, name: str, tool_input: dict) -> dict:
        try:
            fn = getattr(self, f"_t_{name}", None)
            out = fn(**(tool_input or {})) if fn is not None else {"error": f"unknown tool: {name}"}
        except Exception as exc:  # noqa: BLE001 - tool errors are data, never fatal
            out = {"error": str(exc)}
        self.calls.append({"tool": name, "input": tool_input, "result": out})
        return out

    # -- tools ---------------------------------------------------------------------
    def _t_head_url(self, url: str) -> dict:
        meta = self.http.head(url)
        return {"status": meta.get("status"), "content_type": meta.get("content_type"),
                "content_length": meta.get("content_length"),
                "resolved_url": meta.get("resolved_url"), "error": meta.get("error")}

    def _t_fetch_file(self, url: str, expected_kind: str) -> dict:
        return self._do_fetch(url, expected_kind, headers=None, tag="planner:fetch")

    def _do_fetch(self, url: str, expected_kind: str, headers=None, tag="planner:fetch") -> dict:
        """Download + validate + (on success) record an asset. Validation is ground truth."""
        name = filename_from_url(url) or f"{sha1_hex(url)[:10]}.bin"
        dest = self.raw_root / self.study.study_id / f"planner_{sha1_hex(url)[:8]}__{name}"
        if dest.exists() and dest.stat().st_size > 0:
            res = validate_file(dest)
        else:
            dl = self.http.download(url, dest, headers=headers) if headers else self.http.download(url, dest)
            if not dl.get("ok"):
                return {"fetched": False, "validated": False,
                        "http_status": dl.get("http_status"),
                        "reason": dl.get("failure_reason"), "resolved_url": dl.get("resolved_url")}
            res = validate_file(dest, content_type=dl.get("mime_type"))
        if not res.validated:
            # Real HTTP response, but not a usable file (gated page, captcha, empty, etc.).
            dest.unlink(missing_ok=True)
            return {"fetched": True, "validated": False, "detected_type": res.detected_type,
                    "access_status": res.access_status, "reason": res.failure_reason}
        atype = _KIND_TYPE.get(expected_kind, "unknown")
        asset = _make_asset(self.study.study_id, url, atype, name, dest, res,
                            f"{tag}:{expected_kind}")
        self.collected.append(asset)
        return {"fetched": True, "validated": True, "detected_type": res.detected_type,
                "size_bytes": res.size_bytes, "added_asset_type": atype}

    def _t_read_source(self, url: str, kind: str = "auto") -> dict:
        text, _ = self.http.get_text(url, namespace="planner_read")
        if not text:
            return {"chars": 0, "text": "", "note": "no content"}
        cleaned = _strip_markup(text)
        limit = 8000
        return {"chars": len(cleaned), "truncated": len(cleaned) > limit, "text": cleaned[:limit]}

    def _t_mine_accessions_in_text(self, text: str) -> dict:
        miner = self.miner or AccessionRepositoryMiner()
        hits = miner.mine_text(text or "", source="planner_read", locator="planner")
        seen: set = set()
        out: list = []
        for h in hits:
            acc = h.get("accession")
            if acc and acc not in seen:
                seen.add(acc)
                out.append({"accession": acc, "repository": h.get("family") or h.get("spec"),
                            "url": h.get("url"), "asset_type": h.get("asset_type")})
        return {"accessions": out[:50]}

    def _t_query_repo_api(self, repo: str, id: str) -> dict:
        repo = (repo or "").lower()
        if repo == "zenodo":
            return self._repo_json(f"https://zenodo.org/api/records/{id}", "zenodo",
                                   lambda d: [{"name": f.get("key"),
                                               "url": (f.get("links") or {}).get("self"),
                                               "size": f.get("size")} for f in d.get("files", [])])
        if repo == "figshare":
            return self._repo_json(f"https://api.figshare.com/v2/articles/{id}", "figshare",
                                   lambda d: [{"name": f.get("name"), "url": f.get("download_url"),
                                               "size": f.get("size")} for f in d.get("files", [])])
        if repo == "geo":
            pref = id[:-3] + "nnn" if len(id) > 3 else id
            return {"repo": "geo", "accession": id, "files": [], "urls": [
                f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={id}",
                f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{id}/suppl/"]}
        if repo == "ena":
            return {"repo": "ena", "accession": id, "files": [], "urls": [
                f"https://www.ebi.ac.uk/ena/browser/api/xml/{id}",
                f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession={id}"
                "&result=read_run&fields=fastq_ftp&format=tsv"]}
        if repo == "sra":
            return {"repo": "sra", "accession": id, "files": [], "urls": [
                f"https://www.ncbi.nlm.nih.gov/sra/?term={id}",
                f"https://trace.ncbi.nlm.nih.gov/Traces/sra-reads-be/fastq?acc={id}"]}
        return {"error": f"unsupported repo: {repo}"}

    def _repo_json(self, api_url: str, repo: str, files_fn) -> dict:
        data, _ = self.http.get_json(api_url, namespace=f"{repo}_api")
        if not data:
            return {"repo": repo, "error": "no response", "files": []}
        files = [f for f in files_fn(data) if f.get("url")]
        return {"repo": repo, "files": files[:50]}

    def _t_run_python(self, code: str) -> dict:
        # Gated scaffold: the full restricted sandbox is a follow-up. When code-exec is disabled
        # the tool is not even registered, so reaching here means it was explicitly enabled.
        if not self.allow_code_exec:
            return {"error": "code execution is disabled (assets.llm.allow_code_exec=false)"}
        return {"error": "run_python sandbox not yet implemented; use the deterministic fetch tools"}

    def _t_query_pmc_oa_package(self, pmcid: str) -> dict:
        import re
        url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}"
        text, _ = self.http.get_text(url, namespace="pmc_oa_service")
        if not text:
            return {"error": "no response from OA service"}
        # The two attributes can come in either order; read each by name, so an https link is
        # not mistaken for the format (the previous positional match swapped them).
        link = re.search(r'<link\b[^>]*>', text)
        fmt = re.search(r'\bformat="([^"]+)"', link.group(0)) if link else None
        href = re.search(r'\bhref="([^"]+)"', link.group(0)) if link else None
        if not (fmt and href):
            err = re.search(r'<error[^>]*>([^<]+)</error>', text)
            return {"error": err.group(1) if err else "no OA package link found"}
        return {"format": fmt.group(1), "href": href.group(1)}

    def _t_harvest_landing_page(self, url: str) -> dict:
        if self.harvester is None:
            return {"error": "harvester unavailable"}
        html, _ = self.http.get_text(url, namespace="landing_html")
        if not html:
            return {"links": [], "note": "no html"}
        assets = self.harvester.harvest(html, self.study.study_id, base_url=url)
        links = [{"url": a.url, "label": a.label, "type": a.asset_type}
                 for a in assets if a.url][:25]
        return {"links": links}


def tool_result_block(tool_use_id: str, result: Any) -> dict:
    return {"type": "tool_result", "tool_use_id": tool_use_id,
            "content": json.dumps(result, default=str)}
