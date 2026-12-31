"""PubMed Central / Europe PMC adapter.

For a study with a PMCID this enumerates open-access full text and supplementary artifacts via:

- Europe PMC full-text XML and supplementary-files endpoints, and
- the NCBI PMC Open Access (OA) web service, which lists the article's downloadable package
  (``.tar.gz``) and, when available, a direct PDF — along with the article's license.

It performs only targeted, identifier-keyed lookups (no broad search).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Optional

from ..checksums import make_artifact
from ..models import ArtifactRecord, CanonicalStudyRecord
from .base import Adapter


class PubMedCentralAdapter(Adapter):
    def applies(self, study: CanonicalStudyRecord) -> bool:
        return bool(study.pmcid)

    def enumerate(self, study: CanonicalStudyRecord) -> list[ArtifactRecord]:
        pmcid = study.pmcid
        if not pmcid:
            return []
        epmc = self.source_cfg.get(
            "europe_pmc_base_url", "https://www.ebi.ac.uk/europepmc/webservices/rest"
        ).rstrip("/")
        artifacts: list[ArtifactRecord] = []

        def add(kind, url, label, **kw):
            artifacts.append(
                make_artifact(
                    study_id=study.study_id, kind=kind, source_adapter=self.name,
                    url=url, label=label, discovered_via="pubmed_central", **kw,
                )
            )

        # PMC full-text HTML landing (the article body on PMC).
        add("article", f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
            "PMC full text (HTML)", access_hint="pmc_oa")
        # Europe PMC machine-readable full text. The REST path is /{pmcid}/fullTextXML where
        # pmcid already carries the "PMC" prefix — do NOT add another (a doubled /PMC/PMC… 404s).
        add("article", f"{epmc}/{pmcid}/fullTextXML",
            "Europe PMC full text (XML)", access_hint="pmc_oa")
        # Europe PMC bundles all supplements into one zip.
        add("archive_bundle", f"{epmc}/{pmcid}/supplementaryFiles",
            "Supplementary files (zip)", access_hint="pmc_oa")

        # NCBI OA web service: authoritative package + license + (sometimes) direct PDF.
        oa_links = self._oa_links(pmcid)
        license_name = oa_links.get("license")
        for fmt, href in oa_links.get("links", []):
            if fmt == "pdf":
                add("pdf", href, "PMC OA PDF", access_hint="pmc_oa", license_name_hint=license_name)
            elif fmt in ("tgz", "tar.gz"):
                add("archive_bundle", href, "PMC OA package (.tar.gz)",
                    access_hint="pmc_oa", license_name_hint=license_name)
        if license_name:
            self.log.log(event="pmc_license", study_id=study.study_id, pmcid=pmcid,
                         license=license_name)
        return artifacts

    # -- OA web service ------------------------------------------------------------
    def _oa_links(self, pmcid: str) -> dict:
        """Query the PMC OA service and parse its link list. Returns {} on any failure."""
        oa_url = self.source_cfg.get(
            "oa_service_url", "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
        )
        text, hit = self.http.get_text(oa_url, params={"id": pmcid}, namespace="pmc_oa")
        if not text:
            return {}
        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return {}
        err = root.find(".//error")
        if err is not None:
            self.log.log(event="pmc_oa_unavailable", pmcid=pmcid, code=err.get("code"))
            return {}
        record = root.find(".//record")
        if record is None:
            return {}
        links = []
        for link in record.findall("link"):
            fmt = (link.get("format") or "").lower()
            href = link.get("href")
            if href:
                links.append((fmt, href))
        return {"license": record.get("license"), "links": links}
