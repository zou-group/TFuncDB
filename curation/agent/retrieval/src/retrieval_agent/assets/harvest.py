"""Generic landing-page extraction (fallback resolver).

Many publishers render their supplement list client-side, so a static link scrape misses
files that are present in the page's embedded data. This harvester inspects, in addition to
``<a>`` links:

- ``<meta name="citation_*">`` (Highwire/Google-Scholar tags),
- ``<link rel="...">`` alternates,
- ``<script type="application/ld+json">`` (schema.org Dataset/encoding/distribution),
- ``__NEXT_DATA__`` / ``window.__INITIAL_STATE__`` / Redux JSON blobs,
- generic ``<script type="application/json">`` islands.

It runs *only as a fallback* after metadata/XML/API resolvers. An optional headless-browser
renderer (``render_with_headless``) sits behind a config flag and is off by default because it
is slow and heavy; when disabled or unavailable the static path still catches embedded JSON.
"""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from typing import Any, Iterator, Optional
from urllib.parse import urljoin

from .accession_miner import AccessionRepositoryMiner
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url, filename_from_url

# Extensions that mark a downloadable supplement / data file.
_SUPP_EXT = ("xlsx", "xls", "csv", "tsv", "txt", "zip", "tar", "gz", "tgz", "pdf",
             "docx", "doc", "pptx", "h5", "h5ad", "mtx", "rds", "fasta", "fastq")
_SUPP_EXT_RE = re.compile(r"\.(" + "|".join(_SUPP_EXT) + r")(?:$|\?|#)", re.IGNORECASE)
# "supp(?!ort)": a publisher's "Contact us" link (support.nature.com) is not a supplement.
_SUPP_HINT_RE = re.compile(r"(supp(?!ort)|supplement|source[\s_-]?data|dataset|media/|/bin/)",
                           re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\"'<>\\]+", re.IGNORECASE)

# Known JSON-island assignment patterns inside <script>.
_JSON_BLOB_RES = (
    re.compile(r"__NEXT_DATA__\s*=\s*({.*?})\s*</script>", re.DOTALL),
    re.compile(r"window\.__INITIAL_STATE__\s*=\s*({.*?});", re.DOTALL),
    re.compile(r"window\.__PRELOADED_STATE__\s*=\s*({.*?});", re.DOTALL),
    re.compile(r"window\.__APOLLO_STATE__\s*=\s*({.*?});", re.DOTALL),
)


class _PageParser(HTMLParser):
    """Collect metas, links, anchors, and script bodies (with their type attr)."""

    def __init__(self) -> None:
        super().__init__()
        self.metas: list[dict[str, str]] = []
        self.links: list[dict[str, str]] = []   # rel/type/href
        self.anchors: list[tuple[str, str]] = []  # (href, text)
        self.scripts: list[tuple[str, list[str]]] = []  # (type, [chunks])
        self._cur_script_type: Optional[str] = None
        self._script_chunks: list[str] = []
        self._a_href: Optional[str] = None
        self._a_text: list[str] = []

    def handle_starttag(self, tag, attrs):
        d = {k: (v or "") for k, v in attrs}
        if tag == "meta" and d.get("name", "").lower().startswith("citation_"):
            self.metas.append({"name": d["name"].lower(), "content": d.get("content", "")})
        elif tag == "link":
            self.links.append({"rel": d.get("rel", "").lower(), "type": d.get("type", "").lower(),
                               "href": d.get("href", "")})
        elif tag == "script":
            self._cur_script_type = d.get("type", "").lower()
            self._script_chunks = []
        elif tag == "a" and d.get("href"):
            self._a_href = d["href"]
            self._a_text = []

    def handle_data(self, data):
        if self._cur_script_type is not None:
            self._script_chunks.append(data)
        if self._a_href is not None:
            self._a_text.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._cur_script_type is not None:
            self.scripts.append((self._cur_script_type, self._script_chunks))
            self._cur_script_type = None
            self._script_chunks = []
        elif tag == "a" and self._a_href is not None:
            self.anchors.append((self._a_href, "".join(self._a_text).strip()))
            self._a_href = None
            self._a_text = []


def _classify_file_url(url: str, text: str = "") -> Optional[tuple[str, str]]:
    """Return (asset_type, file_type) if a URL/anchor looks like a supplement/data file."""
    m = _SUPP_EXT_RE.search(url)
    ext = m.group(1).lower() if m else None
    looks_supp = bool(_SUPP_HINT_RE.search(url) or _SUPP_HINT_RE.search(text))
    if not ext and not looks_supp:
        return None
    blob = f"{url} {text}".lower()
    if "source data" in blob or "source_data" in blob:
        atype = "source_data"
    elif "extended data" in blob:
        atype = "extended_data"
    elif ext in ("xlsx", "xls", "csv", "tsv"):
        atype = "source_data"
    else:
        atype = "supplement"
    return atype, (ext or "html")


def _iter_strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


class LandingPageHarvester:
    def __init__(self, miner: Optional[AccessionRepositoryMiner] = None) -> None:
        self.miner = miner or AccessionRepositoryMiner()

    def harvest(self, html: str, article_id: str, base_url: Optional[str] = None) -> list[ResearchAsset]:
        if not html:
            return []
        parser = _PageParser()
        try:
            parser.feed(html)
        except Exception:  # noqa: BLE001 - malformed HTML must not crash the pipeline
            pass

        assets: list[ResearchAsset] = []
        seen: set[str] = set()

        def add(url, asset_type, file_type, locator, text=None, conf=0.6):
            if not url:
                return
            full = urljoin(base_url, url) if base_url and not url.startswith("http") else url
            cu = canonical_url(full)
            if not cu or cu in seen:
                return
            seen.add(cu)
            assets.append(ResearchAsset(
                asset_id=asset_id_for(article_id, asset_type, cu),
                parent_article_id=article_id, label=(text or None), asset_type=asset_type,
                url=full, source="landing_harvest", file_type=file_type, access_status="unknown",
                confidence=conf, normalized_filename=None,
                canonical_url=cu, normalized_label=None,
                evidence=[AssetEvidence(source="landing_harvest", detail=locator, url=full,
                                        confidence=conf)],
            ))

        # 1. citation_* meta (citation_pdf_url, citation_xml_url, ...).
        for meta in parser.metas:
            name, content = meta["name"], meta["content"]
            if not content:
                continue
            if name == "citation_pdf_url":
                add(content, "article", "pdf", "meta[citation_pdf_url]", conf=0.7)
            elif name in ("citation_xml_url", "citation_fulltext_xml_url"):
                add(content, "article", "xml", f"meta[{name}]", conf=0.7)

        # 2. <link rel> alternates pointing at files.
        for link in parser.links:
            href, typ = link["href"], link["type"]
            if "pdf" in typ:
                add(href, "article", "pdf", f"link[rel={link['rel']}]", conf=0.6)
            else:
                cls = _classify_file_url(href)
                if cls:
                    add(href, cls[0], cls[1], f"link[rel={link['rel']}]")

        # 3. <a> anchors that look like supplements.
        for href, text in parser.anchors:
            cls = _classify_file_url(href, text)
            if cls:
                add(href, cls[0], cls[1], "anchor", text=text, conf=0.55)

        # 4. ld+json and JSON islands (Next.js/Redux/Apollo + generic application/json).
        for stype, chunks in parser.scripts:
            body = "".join(chunks).strip()
            if not body:
                continue
            if stype in ("application/ld+json", "application/json"):
                self._harvest_json_text(body, article_id, base_url, add)
            elif stype in ("", "text/javascript", "application/javascript"):
                for rx in _JSON_BLOB_RES:
                    for m in rx.finditer(body):
                        self._harvest_json_text(m.group(1), article_id, base_url, add)

        return assets

    def _harvest_json_text(self, text, article_id, base_url, add) -> None:
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            # Not strict JSON; fall back to scraping URL-like substrings.
            for url in set(_URL_RE.findall(text)):
                cls = _classify_file_url(url)
                if cls:
                    add(url, cls[0], cls[1], "json_island_text", conf=0.5)
            return
        for s in _iter_strings(data):
            if not isinstance(s, str):
                continue
            if s.startswith("http") or _SUPP_EXT_RE.search(s):
                cls = _classify_file_url(s)
                if cls:
                    add(s, cls[0], cls[1], "json_island", conf=0.6)


def render_with_headless(url: str, *, enabled: bool = False, timeout_ms: int = 15000) -> Optional[str]:
    """Optionally render ``url`` with a headless browser to capture JS-built supplement lists.

    Off by default (``enabled=False``). Requires Playwright; if it is not installed we return
    ``None`` rather than failing, so the static harvester remains the dependable path.
    """
    if not enabled:
        return None
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except ImportError:
        return None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, timeout=timeout_ms, wait_until="networkidle")
            content = page.content()
            browser.close()
            return content
    except Exception:  # noqa: BLE001 - rendering is best-effort
        return None
