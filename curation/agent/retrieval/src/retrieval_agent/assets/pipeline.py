"""The resolution waterfall: candidate collection + evidence merge -> RetrievalManifest.

Order of resolvers (cheap/authoritative first, generic fallback last):

  1. legacy pipeline   (PMC OA, Crossref, GEO/SRA, Elsevier CDN — already enumerated/fetched)
  2. Paperclip corpus (pre-ingested PMC OA / NIHMS figures + supplement inventory)
  3. JATS / article XML (PMC / Europe PMC fullTextXML)
  4. accession + repository mining (over all text + resolved sections)
  5. data-availability parsing
  6. PublisherRegistry strategies (template-driven supplement probing)
  7. generic landing-page harvest (embedded JSON / meta / anchors)
  8. Unpaywall / OpenAlex OA locations

All candidates are then deduplicated + evidence-merged (no "first hit wins"), fetched bytes are
validated, an expected inventory + gaps are computed, the domain screen-check runs, and a
:class:`RetrievalManifest` is assembled. Every network call is guarded so the waterfall degrades
gracefully (a resolver that fails records a failure and is skipped, never aborts the run).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..models import ArtifactRecord, CanonicalStudyRecord, FetchedFile, StructuredTextArtifact
from .accession_miner import AccessionRepositoryMiner, TextSource
from .agent_document import build_agent_document, write_agent_document
from .completeness import (
    Contribution,
    build_expected_inventory,
    compute_gaps,
    embedded_figure_labels,
    extract_label_mentions,
    manuscript_gap,
    retrieval_floor_gap,
)
from .data_availability import DataAvailabilityParser
from .dedup import merge_candidates
from .external_oa import resolve_openalex, resolve_unpaywall
from .harvest import LandingPageHarvester, render_with_headless
from .jats import JATSAssetParser, JATSResult
from .llm import LLMClient, classify_assets, run_planner
from .llm.tools import load_recovered
from .manifest import build_manifest
from .mapping import map_legacy
from .models import ArticleVersion, ResearchAsset, RetrievalManifest
from .paperclip_source import PaperclipSource
from .normalize import normalize_label
from .publisher_registry import PublisherRegistry
from .ena_expand import ENAExpander
from .figure_fetch import FigureFetcher
from .geo_expand import GEOSeriesExpander
from .repo_fetch import RepositoryFetcher
from .screen_checks import ScreenAssetCompletenessChecker
from .supplement_fetch import SupplementFetcher
from .validation import validate_asset


@dataclass
class AssetRunResult:
    manifest: RetrievalManifest
    publisher: Optional[str] = None
    candidate_links: list[str] = field(default_factory=list)
    resolver_failures: list[dict] = field(default_factory=list)
    html_snippet_path: Optional[str] = None
    xml_snippet_path: Optional[str] = None


class AssetPipeline:
    def __init__(self, cfg, http, log) -> None:
        self.cfg = cfg
        self.http = http
        self.log = log
        self.opts = (getattr(cfg, "extraction", {}) or {}).get("assets", {})
        self.registry = PublisherRegistry.from_config(cfg)
        self.miner = AccessionRepositoryMiner()
        self.jats = JATSAssetParser(self.miner)
        self.harvester = LandingPageHarvester(self.miner)
        self.da_parser = DataAvailabilityParser(self.miner)
        self.screen = ScreenAssetCompletenessChecker()
        self.repo_fetcher = RepositoryFetcher(cfg, http, log, Path(cfg.outputs_dir) / "raw")
        self.geo_expander = GEOSeriesExpander(cfg, http, log)
        self.ena_expander = ENAExpander(cfg, http, log)
        self.figure_fetcher = FigureFetcher(cfg, http, log, Path(cfg.outputs_dir) / "raw")
        self.supplement_fetcher = SupplementFetcher(cfg, http, log, Path(cfg.outputs_dir) / "raw")
        # Pre-ingested open corpus (figures + supplement inventory live publishers won't give us).
        self.paperclip = PaperclipSource(cfg, log)
        # Advisory LLM resolver layer (off unless config + SDK + API key are all present).
        self.llm = LLMClient(cfg, log)

    # -- public --------------------------------------------------------------------
    def run(
        self,
        study: CanonicalStudyRecord,
        artifacts: list[ArtifactRecord],
        files: list[FetchedFile],
        structured: Optional[list[StructuredTextArtifact]] = None,
        snippet_dir: Optional[Path] = None,
        preloaded_assets: Optional[list[ResearchAsset]] = None,
    ) -> AssetRunResult:
        article_id = study.study_id
        failures: list[dict] = []
        candidate_links: list[str] = []

        # 1. Legacy artifacts/files as candidates.
        candidates: list[ResearchAsset] = map_legacy(study, artifacts, files, structured)
        legacy_urls = {c.url for c in candidates if c.url}

        # 2. Paperclip corpus first: the orchestrator may have already searched Paperclip
        # immediately after study resolution. Reuse that result so retrieve does not query twice.
        preloaded_assets = preloaded_assets or []
        candidates += preloaded_assets
        if not any(a.source == "paperclip" for a in preloaded_assets):
            try:
                candidates += self.paperclip.collect(study)
            except Exception as exc:  # noqa: BLE001
                failures.append({"resolver": "paperclip", "error": str(exc)})

        # 3. Corpus from converted PDFs + study title.
        corpus = self._build_corpus(study, structured)

        # 4. JATS / article XML.
        jats_result, xml_snippet, jats_xml_text = self._run_jats(study, article_id, snippet_dir, failures)
        candidates += jats_result.assets
        sections = jats_result.sections
        section_text = "\n".join(sections.values())

        # 5. Accession + repository mining over all text.
        text_sources = [TextSource("pdf_text", corpus, "structured_text")]
        for name, txt in sections.items():
            text_sources.append(TextSource(name, txt, f"jats:{name}"))
        if study.accessions:
            text_sources.append(TextSource("resolution", " ".join(study.accessions),
                                            "study.accessions"))
        candidates += self.miner.mine(article_id, text_sources)

        # 6. Data-/Code-availability parsing.
        da_text = " ".join(filter(None, [sections.get("data_availability"),
                                         sections.get("code_availability"),
                                         sections.get("resource_availability")])) or corpus
        data_availability = self.da_parser.parse(da_text)

        # 7. PublisherRegistry strategies.
        entry = self.registry.match(
            doi=study.doi,
            urls=[study.landing_page_url, study.publisher_url, study.pdf_url],
        )
        publisher_name = entry.name if entry else None
        reg_assets, reg_links = self._run_registry(entry, study, article_id, legacy_urls, failures)
        candidates += reg_assets
        candidate_links += reg_links

        # 8. Generic landing-page harvest (fallback).
        harvest_assets, html_snippet, landing_html = self._run_landing(
            study, article_id, entry, snippet_dir, failures)
        candidates += harvest_assets
        candidate_links += [a.url for a in harvest_assets if a.url]

        # 8b. Publisher figure images + captions from the (open) article page. For paywalled papers
        # this recovers real journal figures and complete captions the PDF/Docling path misses.
        try:
            candidates += self.figure_fetcher.fetch(study.study_id, article_id, landing_html,
                                                    doi=study.doi)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "figure_fetch", "error": str(exc)})

        # 9. Unpaywall / OpenAlex OA locations.
        candidates += self._run_external_oa(study, article_id, failures)

        # 9b. Re-adopt files a prior planner run recovered (re-validated on disk). This is a
        # deterministic candidate source, so a replay closes the same gap WITHOUT re-invoking the
        # (uncached) planner — preserving the zero-cost-replay invariant of the other LLM stages.
        try:
            candidates += load_recovered(Path(self.cfg.outputs_dir) / "raw", article_id)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "planner_replay", "error": str(exc)})

        # 10. Advisory LLM Stage A: refine generic/unknown candidate roles (guarded; never aborts).
        if self.llm.enabled:
            self.llm.start_study()
            try:
                candidates += classify_assets(
                    self.llm, study, candidates, corpus, section_text, snippet_dir=snippet_dir)
            except Exception as exc:  # noqa: BLE001
                failures.append({"resolver": "llm_classify", "error": str(exc)})

        # 11. Merge candidates (dedup + evidence merge + confidence). LLM types are advisory: they
        # only refine generic, unvalidated incumbents unless allow_type_override is configured.
        assets = merge_candidates(candidates, allow_llm_type_override=self.llm.allow_type_override)

        # 9b. Expand open data-repository deposits (Zenodo) into concrete, downloaded file assets.
        try:
            assets += self.repo_fetcher.expand(study.study_id, assets)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "repository_fetch", "error": str(exc)})

        # 9c. Expand GEO Series into their per-sample (GSM) files — listed (inventory) or downloaded
        # (full), per config. The series RAW.tar often omits the per-sample raw data.
        try:
            assets += self.geo_expander.expand(study.study_id, article_id, assets, study.accessions)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "geo_expand", "error": str(exc)})

        # 9d. Expand SRA/BioProject (incl. the link GEO just surfaced) into per-run sequencing files
        # via ENA — listed (inventory) or downloaded (full). Raw reads are usually many GB/run.
        try:
            assets += self.ena_expander.expand(study.study_id, article_id, assets, study.accessions)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "ena_expand", "error": str(exc)})

        # 9e. Fetch supplements/figures that were discovered but left as URL-only pointers (Nature
        # MOESM, PMC NIHMS supplement files, journal Data Files). Goes through the shared HttpClient.
        try:
            self.supplement_fetcher.fetch(study.study_id, assets)
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "supplement_fetch", "error": str(exc)})

        # 10. Validate fetched bytes.
        mime_by_path = {f.local_path: f.mime_type for f in files if f.local_path}
        for a in assets:
            if a.local_path:
                validate_asset(a, content_type=mime_by_path.get(a.local_path))

        # 11. Expected inventory (+ figures printed inside a retrieved document, e.g. every
        # Extended Data figure in a Nature article PDF, which are never separate files).
        embedded = embedded_figure_labels(f"{corpus}\n{section_text}")
        expected = self._build_expected(jats_result, harvest_assets, corpus, section_text,
                                         data_availability, candidates)

        # 12. Gaps (+ explicit manuscript-presence check the per-source inventory misses, so a
        # missing full text is always flagged rather than passing as silently "complete").
        gaps = compute_gaps(expected, assets, embedded_labels=embedded)
        require_manuscript = self.opts.get("require_manuscript", True)
        mg = manuscript_gap(assets) if require_manuscript else None
        if mg:
            gaps.append(mg)
        # Volume backstop: label-based gaps are silent when discovery itself found nothing to
        # expect, which is how a near-empty study directory passes as complete.
        require_floor = self.opts.get("require_retrieval_floor", True)
        fg = retrieval_floor_gap(assets) if require_floor else None
        if fg:
            gaps.append(fg)

        # 12b. Gap-triggered planner: when the manuscript (or an expected supplement) was not
        # fetched, let the LLM plan recovery using agent-native, self-validating fetch tools.
        planner_reasons = self._planner_reasons(gaps, files, assets, entry, study)
        if planner_reasons:
            try:
                recovered = run_planner(
                    self.llm, study, assets, gaps, self.http,
                    Path(self.cfg.outputs_dir) / "raw", harvester=self.harvester,
                    snippet_dir=snippet_dir, log=self.log,
                    max_iters=self.llm.max_tool_iterations, reasons=planner_reasons,
                    miner=self.miner, cfg=self.cfg)
            except Exception as exc:  # noqa: BLE001 - planner must never abort a good run
                failures.append({"resolver": "planner", "error": str(exc)})
                recovered = []
            if recovered:
                assets = merge_candidates(
                    assets + recovered, allow_llm_type_override=self.llm.allow_type_override)
                expected = self._build_expected(jats_result, harvest_assets, corpus, section_text,
                                                data_availability, candidates)
                gaps = compute_gaps(expected, assets, embedded_labels=embedded)
                mg = manuscript_gap(assets) if require_manuscript else None
                if mg:
                    gaps.append(mg)
                fg = retrieval_floor_gap(assets) if require_floor else None
                if fg:
                    gaps.append(fg)

        # 13. Domain screen-check.
        screen_check = self.screen.check(assets, f"{corpus}\n{section_text}")

        # 14. Versions (do not silently merge preprint into published).
        versions = self._build_versions(study, assets)

        # 15. Manifest.
        manifest = build_manifest(
            article_id=article_id, doi=study.doi, pmid=study.pmid, pmcid=study.pmcid,
            title=study.title, assets=assets, versions=versions,
            data_availability=data_availability, expected_inventory=expected, gaps=gaps,
            screen_check=screen_check,
        )
        # 15b. Agent-native full text for the downstream metadata-extraction agent (JATS-first,
        # Docling-markdown fallback). Never aborts the manifest.
        try:
            ft = self._build_agent_document(study, jats_xml_text, structured)
            if ft:
                manifest.full_text = ft
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "agent_document", "error": str(exc)})

        self.log.log(event="asset_manifest_built", study_id=article_id, status=manifest.status,
                     n_assets=len(assets), n_gaps=len(gaps), publisher=publisher_name)
        return AssetRunResult(
            manifest=manifest, publisher=publisher_name, candidate_links=candidate_links,
            resolver_failures=failures, html_snippet_path=html_snippet,
            xml_snippet_path=xml_snippet,
        )

    # -- resolvers -----------------------------------------------------------------
    def _build_corpus(self, study, structured) -> str:
        parts = [study.title or ""]
        for st in (structured or []):
            if st.status == "converted" and st.markdown_path:
                try:
                    parts.append(Path(st.markdown_path).read_text(encoding="utf-8"))
                except OSError:
                    pass
        return "\n".join(parts)

    def _best_manuscript_markdown(self, structured) -> tuple[Optional[str], Optional[str]]:
        """The converted markdown most likely to be the manuscript (largest by char count)."""
        best = None
        for st in (structured or []):
            if st.status == "converted" and st.markdown_path and (st.n_chars or 0) > 0:
                if best is None or (st.n_chars or 0) > (best.n_chars or 0):
                    best = st
        if best is None:
            return None, None
        try:
            return Path(best.markdown_path).read_text(encoding="utf-8"), best.markdown_path
        except OSError:
            return None, None

    def _build_agent_document(self, study, jats_xml_text, structured) -> Optional[dict]:
        """Build + write the agent-native document; return a manifest pointer (or None)."""
        md_text, md_path = self._best_manuscript_markdown(structured)
        jats_url = (f"https://www.ebi.ac.uk/europepmc/webservices/rest/{study.pmcid}/fullTextXML"
                    if study.pmcid else None)
        doc = build_agent_document(
            study.study_id, jats_xml_text=jats_xml_text, jats_source_path=jats_url,
            manuscript_markdown=md_text, manuscript_md_path=md_path, miner=self.miner,
            figure_captions=getattr(self.figure_fetcher, "captions", None))
        if doc.source == "none":
            return None
        out_dir = Path(self.cfg.outputs_dir) / "structured_text" / study.study_id
        ptr = write_agent_document(doc, out_dir)
        self.log.log(event="agent_document_built", study_id=study.study_id, source=doc.source,
                     n_sections=len(doc.sections), char_count=doc.char_count)
        return ptr

    def _run_jats(self, study, article_id, snippet_dir, failures
                  ) -> tuple[JATSResult, Optional[str], Optional[str]]:
        if not study.pmcid:
            return JATSResult(), None, None
        epmc = (self.cfg.resolvers().get("europe_pmc", {})
                .get("base_url", "https://www.ebi.ac.uk/europepmc/webservices/rest").rstrip("/"))
        url = f"{epmc}/{study.pmcid}/fullTextXML"
        try:
            xml, _ = self.http.get_text(url, namespace="epmc_jats")
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "jats", "url": url, "error": str(exc)})
            return JATSResult(), None, None
        if not xml:
            return JATSResult(), None, None
        base = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{study.pmcid}/"
        result = self.jats.parse(xml, article_id, base_url=base)
        snippet = self._write_snippet(snippet_dir, f"{article_id}_jats.xml", xml)
        return result, snippet, xml

    def _run_registry(self, entry, study, article_id, legacy_urls, failures
                      ) -> tuple[list[ResearchAsset], list[str]]:
        if entry is None or not entry.supplement_strategies:
            return [], []
        # Skip Elsevier CDN re-probing if the legacy publisher adapter already did it.
        if any("ars.els-cdn.com" in (u or "") for u in legacy_urls):
            return [], []
        pii = self.registry.extract_pii(study.landing_page_url, study.publisher_url, study.pdf_url)
        descriptors = entry.candidate_supplement_urls(doi=study.doi, pii=pii)
        if not descriptors:
            return [], []
        assets, links = self._probe_descriptors(entry, descriptors, article_id, failures)
        return assets, links

    def _probe_descriptors(self, entry, descriptors, article_id, failures
                           ) -> tuple[list[ResearchAsset], list[str]]:
        from .models import AssetEvidence
        from .normalize import asset_id_for, canonical_url, filename_from_url
        # Group descriptors by index so we can try multiple extensions per slot.
        by_index: dict[Any, list[dict]] = {}
        for d in descriptors:
            by_index.setdefault(d["index"], []).append(d)
        stop_after = entry.strategy_stop_after()
        assets: list[ResearchAsset] = []
        links: list[str] = []
        misses = 0
        for index in sorted(by_index):
            hit = None
            for d in by_index[index]:
                links.append(d["url"])
                try:
                    meta = self.http.head(d["url"])
                except Exception as exc:  # noqa: BLE001
                    failures.append({"resolver": f"registry:{entry.name}", "url": d["url"],
                                     "error": str(exc)})
                    continue
                if meta.get("status") == 200:
                    hit = (d, meta)
                    break
            if hit is None:
                misses += 1
                if misses >= stop_after:
                    break
                continue
            misses = 0
            d, meta = hit
            ext = d.get("ext") or (meta.get("content_type") or "").split("/")[-1]
            atype = "source_data" if ext in ("xlsx", "xls", "csv", "tsv") else "supplement"
            cu = canonical_url(d["url"])
            assets.append(ResearchAsset(
                asset_id=asset_id_for(article_id, atype, cu or d["url"]),
                parent_article_id=article_id,
                label=f"Supplementary file {d['strategy']} #{d['index']}",
                asset_type=atype, url=d["url"], source="publisher_registry",
                file_type=ext, access_status="open", confidence=0.8,
                normalized_filename=None, canonical_url=cu,
                evidence=[AssetEvidence(source="publisher_registry",
                                        detail=f"{entry.name}:{d['strategy']}", url=d["url"],
                                        confidence=0.8)],
            ))
        return assets, links

    def _run_landing(self, study, article_id, entry, snippet_dir, failures
                     ) -> tuple[list[ResearchAsset], Optional[str], Optional[str]]:
        if not self.opts.get("enable_landing_harvest", True):
            return [], None, None
        url = study.landing_page_url or study.publisher_url
        if not url:
            return [], None, None
        html = None
        try:
            html, _ = self.http.get_text(url, namespace="landing_html")
        except Exception as exc:  # noqa: BLE001
            failures.append({"resolver": "landing_harvest", "url": url, "error": str(exc)})
        if not html and self.opts.get("enable_headless", False):
            html = render_with_headless(url, enabled=True)
        if not html:
            return [], None, None
        assets = self.harvester.harvest(html, article_id, base_url=url)
        snippet = self._write_snippet(snippet_dir, f"{article_id}_landing.html", html[:200_000])
        return assets, snippet, html

    def _run_external_oa(self, study, article_id, failures) -> list[ResearchAsset]:
        out: list[ResearchAsset] = []
        if study.doi and self.opts.get("enable_unpaywall", True):
            out += resolve_unpaywall(self.http, article_id, study.doi)
        if study.doi and self.opts.get("enable_openalex", True):
            out += resolve_openalex(self.http, article_id, study.doi)
        return out

    # Asset access states that mean "the bytes are walled" (worth an LLM recovery attempt).
    _GATED_ACCESS = frozenset({"restricted", "paywalled", "requires_institution",
                               "requires_authorization", "controlled_access", "login", "captcha"})

    def _planner_reasons(self, gaps, files, assets, publisher_entry, study) -> list[str]:
        """Why the planner should run (empty = don't). Each reason is gated by config triggers.

        Triggers: ``gap`` (a real fetch gap remains), ``fetch_failure`` (an artifact failed or came
        back access-gated), ``unknown_publisher`` (publisher absent from the registry, so
        deterministic enumeration is weak and the LLM should read the landing/JATS itself).
        """
        if not (self.llm.enabled and self.llm.available and "planner" in self.llm.stages):
            return []
        triggers = set(self.llm.planner_triggers)
        reasons: list[str] = []
        if "gap" in triggers and any(g.severity == "high" or g.missing_label for g in gaps):
            labels = [g.missing_label or g.missing_asset_type for g in gaps
                      if g.severity == "high" or g.missing_label]
            reasons.append("fetch gap: " + ", ".join(filter(None, labels[:6])))
        if "fetch_failure" in triggers:
            n_fail = sum(1 for f in (files or []) if f.fetch_status in ("failed", "restricted"))
            n_walled = sum(1 for a in (assets or [])
                           if getattr(a, "access_status", None) in self._GATED_ACCESS
                           and not getattr(a, "local_path", None))
            if n_fail or n_walled:
                reasons.append(f"access/fetch failures: {n_fail} failed, {n_walled} access-gated")
        if ("unknown_publisher" in triggers and publisher_entry is None
                and (study.doi or study.landing_page_url)):
            reasons.append("publisher not in registry — deterministic enumeration is weak; "
                           "read the landing page / JATS to discover artifacts")
        return reasons

    # -- expected inventory + versions ---------------------------------------------
    def _build_expected(self, jats_result, harvest_assets, corpus, section_text,
                        data_availability, candidates):
        contributions: list[Contribution] = []

        jats_labels = {normalize_label(l) for l in jats_result.supplement_labels}
        jats_labels.discard(None)
        if jats_labels:
            contributions.append(Contribution("jats", labels=jats_labels))

        harvest_labels = {a.normalized_label or normalize_label(a.label) for a in harvest_assets}
        harvest_labels.discard(None)
        if harvest_labels:
            contributions.append(Contribution("landing_harvest", labels=harvest_labels))

        text_labels = extract_label_mentions(f"{corpus}\n{section_text}")
        if text_labels:
            contributions.append(Contribution("pdf_text", labels=text_labels))

        # Data-availability implies certain asset types should exist.
        da_types: set[str] = set()
        if data_availability.code_repository:
            da_types.add("code_repository")
        if data_availability.raw_data_repository:
            da_types.add("raw_data_accession")
        if data_availability.processed_data_repository:
            da_types.add("processed_data_accession")
        if da_types:
            contributions.append(Contribution("data_availability", asset_types=da_types))

        miner_types = {c.asset_type for c in candidates if c.source == "accession_miner"}
        if miner_types:
            contributions.append(Contribution("accession_miner", asset_types=miner_types))

        return build_expected_inventory(contributions)

    def _build_versions(self, study, assets) -> list[ArticleVersion]:
        versions: list[ArticleVersion] = []
        if study.doi or study.pmcid:
            versions.append(ArticleVersion(
                version_id=f"{study.study_id}:published", version_type="published",
                version_source="publisher" if study.doi else "PMC",
                version_doi=study.doi, version_url=study.landing_page_url,
                is_same_work_as=study.doi,
            ))
        if study.preprint_doi:
            versions.append(ArticleVersion(
                version_id=f"{study.study_id}:preprint", version_type="preprint",
                version_source="preprint", version_doi=study.preprint_doi,
                version_url=f"https://doi.org/{study.preprint_doi}",
                is_same_work_as=study.doi,
            ))
        # Tag preprint-discovered assets so they are never silently merged into the published set.
        published_id = versions[0].version_id if versions else None
        for a in assets:
            if a.version_id is None and published_id:
                a.version_id = published_id
                a.version_type = a.version_type or "published"
        return versions

    @staticmethod
    def _write_snippet(snippet_dir: Optional[Path], name: str, content: str) -> Optional[str]:
        if not snippet_dir:
            return None
        try:
            d = Path(snippet_dir)
            d.mkdir(parents=True, exist_ok=True)
            path = d / name
            path.write_text(content, encoding="utf-8")
            return str(path)
        except OSError:
            return None
