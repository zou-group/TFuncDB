"""Publisher landing-page / PDF adapter, via Crossref.

For a study with a DOI, Crossref provides the publisher's primary resource URL (landing page),
any full-text links (often a PDF), and the license. This adapter records those as artifacts;
it does not scrape arbitrary publisher HTML.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..checksums import make_artifact
from ..models import ArtifactRecord, CanonicalStudyRecord
from .base import Adapter

# Elsevier PII (17 chars: "S" + 15 digits + a digit/X check char) embedded in ScienceDirect /
# api.elsevier.com / linkinghub URLs, e.g. .../pii/S0092867418313333.
_PII_RE = re.compile(r"(S\d{15}[\dX])", re.IGNORECASE)


class PublisherAdapter(Adapter):
    def applies(self, study: CanonicalStudyRecord) -> bool:
        return bool(study.doi or study.landing_page_url or study.pdf_url)

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        artifacts: list[ArtifactRecord] = []
        seen_urls: set[str] = set()

        def add(kind, url, label, **kw):
            if not url or url in seen_urls:
                return
            seen_urls.add(url)
            kw.setdefault("discovered_via", "publisher")
            artifacts.append(
                make_artifact(
                    study_id=study.study_id, kind=kind, source_adapter=self.name,
                    url=url, label=label, **kw,
                )
            )

        # The canonical landing page (doi.org resolves to the publisher).
        add("landing_page", study.landing_page_url or (f"https://doi.org/{study.doi}" if study.doi else None),
            "Publisher landing page", access_hint="landing_page")

        message = self._crossref(study.doi) if study.doi else None
        license_name, license_url = _crossref_license(message)
        if message:
            primary = (message.get("resource") or {}).get("primary", {}).get("URL")
            add("landing_page", primary, "Publisher resource URL", access_hint="landing_page")
            for link in message.get("link", []) or []:
                url = link.get("URL")
                ctype = (link.get("content-type") or "").lower()
                if not url:
                    continue
                kind = "pdf" if "pdf" in ctype or url.lower().endswith(".pdf") else "article"
                add(kind, url, f"Crossref full-text link ({ctype or 'unknown'})",
                    access_hint="publisher", license_name_hint=license_name,
                    license_url_hint=license_url)
            # Preprint relation, if Crossref records one.
            for rel in (message.get("relation") or {}).get("has-preprint", []) or []:
                pid = rel.get("id")
                if pid:
                    purl = pid if pid.startswith("http") else f"https://doi.org/{pid}"
                    add("preprint", purl, "Linked preprint", access_hint="unknown")

        # A directly-resolved PDF URL from study resolution (e.g. Europe PMC), if present.
        add("pdf", study.pdf_url, "Resolved PDF", access_hint="unknown",
            license_name_hint=license_name, license_url_hint=license_url)

        # Elsevier/ScienceDirect supplements via the open CDN pattern (keyless).
        pii = self._elsevier_pii(study, message)
        if pii:
            for supp in self._elsevier_supplements(pii):
                add(supp["kind"], supp["url"], supp["label"], access_hint="publisher_open",
                    discovered_via="elsevier_cdn", notes=supp.get("notes"))
        return artifacts

    # -- Elsevier supplement resolution --------------------------------------------
    def _elsevier_pii(self, study: CanonicalStudyRecord, message: Optional[dict]) -> Optional[str]:
        """Find the Elsevier PII from Crossref links / resource, or the study's known URLs."""
        haystack: list[str] = []
        if message:
            res = (message.get("resource") or {}).get("primary", {}).get("URL")
            if res:
                haystack.append(res)
            for link in message.get("link", []) or []:
                if link.get("URL"):
                    haystack.append(link["URL"])
        haystack.extend(u for u in (study.landing_page_url, study.publisher_url) if u)
        # Only Elsevier DOIs (prefix 10.1016) carry the ars.els-cdn supplement layout.
        is_elsevier = (study.doi or "").startswith("10.1016/") or any(
            "els" in h.lower() or "sciencedirect" in h.lower() for h in haystack
        )
        if not is_elsevier:
            return None
        for h in haystack:
            m = _PII_RE.search(h)
            if m:
                return m.group(1).upper()
        return None

    def _elsevier_supplements(self, pii: str) -> list[dict[str, Any]]:
        """Probe the Elsevier CDN (HEAD) for mmc1..mmcN supplement files."""
        ecfg = self.source_cfg.get("elsevier", {})
        cdn_base = ecfg.get("cdn_base", "https://ars.els-cdn.com/content/image/1-s2.0-")
        mmc_max = int(ecfg.get("mmc_max", 16))
        stop_after = int(ecfg.get("stop_after_consecutive_misses", 2))
        extensions = ecfg.get("mmc_extensions", ["xlsx", "pdf", "docx", "zip", "csv", "txt"])

        found: list[dict[str, Any]] = []
        consecutive_misses = 0
        for n in range(1, mmc_max + 1):
            hit = None
            for ext in extensions:
                url = f"{cdn_base}{pii}-mmc{n}.{ext}"
                meta = self.http.head(url)
                if meta.get("status") == 200:
                    hit = (url, ext, meta.get("content_length"), meta.get("content_type"))
                    break
            if hit is None:
                consecutive_misses += 1
                if consecutive_misses >= stop_after:
                    break
                continue
            consecutive_misses = 0
            url, ext, clen, ctype = hit
            # Spreadsheets/text are tabular supplements (source_data); others are supplements.
            kind = "source_data" if ext in ("xlsx", "xls", "csv", "txt", "tsv") else "supplement"
            found.append({
                "kind": kind, "url": url, "ext": ext,
                "label": f"Supplementary file mmc{n} (.{ext})",
                "notes": f"Elsevier CDN; content-type={ctype}, bytes={clen}",
            })
        self.log.log(event="elsevier_supplements", pii=pii, n_found=len(found))
        return found

    def _crossref(self, doi: str) -> Optional[dict[str, Any]]:
        base = self.source_cfg.get("crossref_base_url", "https://api.crossref.org").rstrip("/")
        data, hit = self.http.get_json(f"{base}/works/{doi}", namespace="crossref")
        if not isinstance(data, dict):
            return None
        return data.get("message")


def _crossref_license(message: Optional[dict]) -> tuple[Optional[str], Optional[str]]:
    if not message:
        return None, None
    licenses = message.get("license") or []
    if not licenses:
        return None, None
    url = licenses[0].get("URL")
    name = None
    if url and "creativecommons.org/licenses/" in url:
        # e.g. .../licenses/by/4.0/ -> CC-BY-4.0
        parts = url.rstrip("/").split("/")
        try:
            code = parts[parts.index("licenses") + 1].upper()
            ver = parts[parts.index("licenses") + 2]
            name = f"CC-{code}-{ver}"
        except (ValueError, IndexError):
            name = "creative-commons"
    return name, url
