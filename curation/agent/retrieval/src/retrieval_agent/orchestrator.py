"""End-to-end retrieval orchestration.

    study seed
      -> intake -> study resolution -> artifact enumeration -> access/licensing
      -> fetch -> checksums + stable IDs -> file normalization -> Docling
      -> study inventory assembly -> human + machine reports

Deterministic where it can be; every external action is logged to JSONL. The pipeline degrades
gracefully: a failed fetch, a missing adapter result, or an absent Docling install are recorded
as gaps rather than aborting the run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import __version__
from .artifact_inventory import ArtifactInventory
from .assets.pipeline import AssetPipeline
from .assets.failure_artifacts import build_failure_artifacts, write_failure_artifacts
from .assets.models import ResearchAsset
from .assets.paperclip_source import PaperclipSource
from .cache import Cache
from .checksums import file_id_for, make_artifact, sha1_hex, sha256_file
from .config import Config
from .file_normalization import annotate
from .licensing import LicenseAssessor
from .logging_utils import JsonlLogger, get_logger
from .models import (
    ArtifactRecord,
    CanonicalStudyRecord,
    FetchedFile,
    RetrievalRequest,
    RetrievalRunMetadata,
    StructuredTextArtifact,
    StudyInventory,
)
from .assets.normalize import canonical_url, filename_from_url, normalize_filename
from .parsers import pdf as pdf_parser
from .parsers import zip as zip_parser
from .study_resolution import StudyResolver
from .fetch import Fetcher
from .text_extraction import DoclingConverter
from .adapters.base import HttpClient

_SUBDIRS = ("raw", "artifacts", "structured_text", "logs", "reports", "inventory", "cache",
            "manifests", "failures", "snippets")


@dataclass
class RunOptions:
    mode: str = "full"
    fetch: bool = True
    convert_pdf: bool = True
    unpack_archives: bool = True
    use_cache: bool = True
    max_fetch_files: Optional[int] = None
    ensure_docling: bool = True


def make_request(input_type: str, input_value: str, upstream: Optional[dict] = None) -> RetrievalRequest:
    """Step 1: study intake — create a deterministic retrieval request from a seed."""
    request_id = "req_" + sha1_hex(f"{input_type}|{input_value}")[:12]
    return RetrievalRequest(
        request_id=request_id, input_type=input_type, input_value=input_value,
        upstream_provenance=upstream or {},
    )


class Orchestrator:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.log = get_logger()

    def _resolve_options(self, opts: RunOptions) -> RunOptions:
        preset = self.cfg.test_seeds.get(opts.mode, {}) if opts.mode in ("smoke", "pilot") else {}
        if "fetch" in preset:
            opts.fetch = bool(preset["fetch"])
        if "convert_pdf" in preset:
            opts.convert_pdf = bool(preset["convert_pdf"])
        if opts.max_fetch_files is None and "max_fetch_files" in preset:
            opts.max_fetch_files = int(preset["max_fetch_files"])
        return opts

    def run(self, request: RetrievalRequest, opts: Optional[RunOptions] = None) -> StudyInventory:
        opts = self._resolve_options(opts or RunOptions())
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = self.cfg.outputs_dir
        for sub in _SUBDIRS:
            (out / sub).mkdir(parents=True, exist_ok=True)

        events = JsonlLogger(out / "logs" / f"retrieval_{run_id}.jsonl")
        cache = Cache(out / "cache", enabled=opts.use_cache)
        http = HttpClient(self.cfg, cache, events)

        self.log.info("Run %s (mode=%s) seed=%s:%s config=%s", run_id, opts.mode,
                      request.input_type, request.input_value, self.cfg.config_hash)
        events.log(event="run_start", run_id=run_id, mode=opts.mode,
                   input_type=request.input_type, input_value=request.input_value,
                   config_hash=self.cfg.config_hash)

        # 2. Resolve.
        study = StudyResolver(self.cfg, http, events).resolve(request)
        self.log.info("Resolved %s (doi=%s pmid=%s pmcid=%s, %d accessions)",
                      study.study_id, study.doi, study.pmid, study.pmcid, len(study.accessions))

        # 3. Paperclip preflight. Search the pre-ingested corpus before live publisher routes.
        paperclip_assets = self._paperclip_preflight(study, events)

        # 4. Enumerate.
        artifacts = ArtifactInventory(self.cfg, http, events).enumerate(study)

        # 5. Assess access/licensing for every artifact.
        assessor = LicenseAssessor(self.cfg)
        for art in artifacts:
            art.license = assessor.assess(art, study)

        # 6-8. Fetch + normalize + unpack archives.
        files: list[FetchedFile] = []
        if opts.fetch:
            files, child_artifacts = self._fetch_all(study, artifacts, http, events, opts)
            artifacts.extend(child_artifacts)
        else:
            events.log(event="fetch_disabled", study_id=study.study_id)

        # 9. Docling conversion of fetched PDFs.
        structured: list[StructuredTextArtifact] = []
        if opts.convert_pdf:
            structured = self._convert_pdfs(study, artifacts, files, events, opts)

        # 10. Assemble inventory.
        meta = self._build_metadata(run_id, request, opts, study, artifacts, files, structured, cache)
        inventory = StudyInventory(
            study=study, artifacts=artifacts, files=files, structured_text=structured,
            gaps=_collect_gaps(study, artifacts, files, structured), run=meta,
        )

        # 11. Asset waterfall: generalize artifacts -> ResearchAssets, mine accessions, parse
        # JATS/data-availability, dedup+validate, build the RetrievalManifest + gap report. Run
        # this BEFORE writing the report so the human-facing report reflects what the asset layer
        # (including the LLM planner) actually fetched, not just the legacy ArtifactRecord counters.
        manifest = None
        if (self.cfg.extraction.get("assets", {}) or {}).get("enabled", True):
            manifest = self._build_manifest(
                study, artifacts, files, structured, http, events,
                preloaded_assets=paperclip_assets,
            )

        # 12. Write reports (manifest-aware).
        self._write_outputs(inventory, manifest)

        self.log.info("Done %s: %d artifacts, %d fetched, %d converted. cache %d/%d. -> %s",
                      study.study_id, len(artifacts), meta.n_fetched, meta.n_converted,
                      cache.hits, cache.misses, out / "inventory" / f"{study.study_id}.json")
        events.log(event="run_done", run_id=run_id, study_id=study.study_id,
                   n_artifacts=len(artifacts), n_fetched=meta.n_fetched,
                   n_converted=meta.n_converted)
        return inventory

    def _paperclip_preflight(self, study, events) -> list[ResearchAsset]:
        assets_cfg = (self.cfg.extraction.get("assets", {}) or {})
        paperclip_cfg = (assets_cfg.get("paperclip", {}) or {})
        if not assets_cfg.get("enabled", True) or not paperclip_cfg.get("enabled", False):
            return []
        try:
            assets = PaperclipSource(self.cfg, events).collect(study)
        except Exception as exc:  # noqa: BLE001 - preflight must never abort retrieval
            events.log(event="paperclip_preflight_error", study_id=study.study_id, error=str(exc))
            return []
        events.log(event="paperclip_preflight", study_id=study.study_id,
                   status="found" if assets else "miss", n_assets=len(assets))
        return assets

    # -- fetch + unpack ------------------------------------------------------------
    def _fetch_all(self, study, artifacts, http, events, opts):
        ex_cfg = self.cfg.extraction.get("archives", {})
        unpack = opts.unpack_archives and ex_cfg.get("unpack", True)
        fetch_cfg = self.cfg.extraction.get("fetch", {}) or {}
        dedup = fetch_cfg.get("dedup", True)
        prefs = fetch_cfg.get("source_preference", {}) or {}
        fetcher = Fetcher(http, events, self.cfg.outputs_dir / "raw")
        files: list[FetchedFile] = []
        child_artifacts: list[ArtifactRecord] = []
        fetched_count = 0

        # Group artifacts into logical assets so the same manuscript / supplement isn't downloaded
        # from two mirror URLs. Each group is fetched best-source-first: we fetch the preferred
        # candidate and only fall through to the next if it fails; the rest become "deduplicated".
        groups = _group_for_fetch(artifacts, prefs) if dedup else [(None, [a]) for a in artifacts]

        for _key, group in groups:
            kept_id: Optional[str] = None
            for art in group:
                if not art.fetchable:
                    continue
                if kept_id is not None:
                    # A sibling in this group already succeeded — record this mirror, don't fetch.
                    files.append(FetchedFile(
                        artifact_id=art.artifact_id, fetch_status="deduplicated",
                        requested_url=art.url, failure_reason=f"mirror of {kept_id}"))
                    continue
                if opts.max_fetch_files is not None and fetched_count >= opts.max_fetch_files:
                    files.append(FetchedFile(artifact_id=art.artifact_id, fetch_status="skipped",
                                             requested_url=art.url,
                                             failure_reason="max_fetch_files reached"))
                    continue
                fetched = fetcher.fetch(art, study.study_id)
                if fetched is None:
                    continue
                files.append(fetched)
                if fetched.fetch_status == "fetched":
                    kept_id = art.artifact_id
                    fetched_count += 1
                    if unpack and fetched.is_archive and fetched.local_path:
                        kids, kid_files = self._unpack(study, art, fetched, ex_cfg, events)
                        child_artifacts.extend(kids)
                        files.extend(kid_files)

        if dedup:
            self._dedup_by_checksum(files, events, study)
        return files, child_artifacts

    @staticmethod
    def _dedup_by_checksum(files, events, study) -> None:
        """Backstop: collapse fetched files that turned out byte-identical (same sha256).

        Pre-fetch grouping catches known mirrors; this catches the rest (e.g. two differently-named
        URLs that serve identical bytes). The first occurrence is kept; later ones are marked
        deduplicated in place (bytes already on disk are harmless and shared via the canonical).
        """
        seen: dict[str, str] = {}
        for f in files:
            if f.fetch_status != "fetched" or not f.sha256:
                continue
            canonical = seen.get(f.sha256)
            if canonical is None:
                seen[f.sha256] = f.artifact_id
                continue
            f.fetch_status = "deduplicated"
            f.failure_reason = f"identical bytes as {canonical}"
            events.log(event="fetch_dedup_checksum", study_id=study.study_id,
                       artifact_id=f.artifact_id, duplicate_of=canonical, sha256=f.sha256)

    def _unpack(self, study, parent_art, parent_file, ex_cfg, events):
        dest = self.cfg.outputs_dir / "raw" / study.study_id / f"{parent_art.artifact_id}_unpacked"
        try:
            members = zip_parser.unpack(
                parent_file.local_path, dest,
                max_members=int(ex_cfg.get("max_members", 500)),
                max_bytes=int(ex_cfg.get("max_unpacked_bytes", 2 * 1024 * 1024 * 1024)),
            )
        except Exception as exc:  # noqa: BLE001
            events.log(event="unpack_failed", artifact_id=parent_art.artifact_id, error=str(exc))
            return [], []
        is_suppl = "suppl" in ((parent_art.label or "") + (parent_art.url or "")).lower()
        child_kind = "supplement" if is_suppl else "repository_file"
        kids: list[ArtifactRecord] = []
        kid_files: list[FetchedFile] = []
        for member in members:
            rel = str(Path(member).relative_to(dest))
            child = make_artifact(
                study_id=study.study_id, kind=child_kind, source_adapter=parent_art.source_adapter,
                label=rel, discovered_via=f"unpacked:{parent_art.artifact_id}",
                parent_artifact_id=parent_art.artifact_id, access_hint=parent_art.access_hint,
            )
            child.license = parent_art.license
            sha = sha256_file(member)
            cf = FetchedFile(
                artifact_id=child.artifact_id, file_id=file_id_for(sha), fetch_status="fetched",
                file_size=Path(member).stat().st_size, local_path=str(member), sha256=sha,
            )
            annotate(cf, source_url=rel)
            kids.append(child)
            kid_files.append(cf)
        events.log(event="unpacked", artifact_id=parent_art.artifact_id, n_children=len(kids))
        return kids, kid_files

    # -- docling -------------------------------------------------------------------
    def _convert_pdfs(self, study, artifacts, files, events, opts):
        converter = DoclingConverter(self.cfg, events)
        by_artifact = {a.artifact_id: a for a in artifacts}
        # Identify the PDFs we actually fetched before deciding whether to install Docling.
        pdfs = []
        for f in files:
            if f.fetch_status != "fetched" or not f.local_path:
                continue
            art = by_artifact.get(f.artifact_id)
            if (art is not None and art.kind == "pdf") or pdf_parser.is_pdf(f.local_path, f.mime_type):
                pdfs.append(f)
        if pdfs and not converter.available:
            self.log.info("Ensuring Docling is installed for %d PDF(s)...", len(pdfs))
            converter.ensure_available(auto_install=opts.ensure_docling)

        st_dir = self.cfg.outputs_dir / "structured_text" / study.study_id
        structured: list[StructuredTextArtifact] = []
        # Content-address dedup: the same manuscript is often fetched from two open URLs
        # (e.g. the publisher PDF and Europe PMC's ?pdf=render, which proxies it byte-for-byte).
        # Converting each one independently runs Docling twice on identical bytes and writes two
        # identical markdowns. Convert once per unique SHA256; for a duplicate, emit a record that
        # points at the canonical conversion instead of re-running Docling.
        seen: dict[str, StructuredTextArtifact] = {}
        for f in pdfs:
            canonical = seen.get(f.sha256) if f.sha256 else None
            if canonical is not None:
                events.log(event="convert_dedup_skipped", study_id=study.study_id,
                           artifact_id=f.artifact_id, duplicate_of=canonical.artifact_id,
                           sha256=f.sha256)
                structured.append(StructuredTextArtifact(
                    artifact_id=f.artifact_id, file_id=f.file_id, status="skipped",
                    markdown_path=canonical.markdown_path,
                    docling_json_path=canonical.docling_json_path,
                    assets_dir=canonical.assets_dir,
                    image_assets=canonical.image_assets, table_assets=canonical.table_assets,
                    converter=canonical.converter, docling_version=canonical.docling_version,
                    n_chars=canonical.n_chars, n_captions=canonical.n_captions,
                    failure_reason=f"duplicate of {canonical.artifact_id} "
                                   f"(identical sha256) — reused its conversion",
                ))
                continue
            md_out = st_dir / f"{f.artifact_id}.md"
            json_out = st_dir / f"{f.artifact_id}.docling.json"
            st = converter.convert(f.local_path, md_out, json_out,
                                   artifact_id=f.artifact_id, file_id=f.file_id)
            structured.append(st)
            if st.status == "converted" and f.sha256:
                seen[f.sha256] = st
        return structured

    # -- asset waterfall + manifest ------------------------------------------------
    def _build_manifest(self, study, artifacts, files, structured, http, events,
                        preloaded_assets: Optional[list[ResearchAsset]] = None):
        out = self.cfg.outputs_dir
        snippet_dir = out / "snippets" / study.study_id
        try:
            result = AssetPipeline(self.cfg, http, events).run(
                study, artifacts, files, structured, snippet_dir=snippet_dir,
                preloaded_assets=preloaded_assets,
            )
        except Exception as exc:  # noqa: BLE001 - manifest stage must not abort a good run
            self.log.warning("Asset manifest stage failed for %s: %s", study.study_id, exc)
            events.log(event="asset_pipeline_error", study_id=study.study_id, error=str(exc))
            return None

        manifest = result.manifest
        _write_json(out / "manifests" / f"{study.study_id}.json", manifest.model_dump_jsonable())

        if (self.cfg.extraction.get("assets", {}) or {}).get("write_failure_artifacts", True):
            artifacts_out = build_failure_artifacts(
                manifest, publisher=result.publisher, candidate_links=result.candidate_links,
                html_snippet_path=result.html_snippet_path,
                xml_snippet_path=result.xml_snippet_path,
                resolver_failures=result.resolver_failures,
            )
            if artifacts_out:
                write_failure_artifacts(artifacts_out, out / "failures", study.study_id)
        self.log.info("Manifest %s: status=%s, %d assets, %d gaps -> %s",
                      study.study_id, manifest.status, len(manifest.assets), len(manifest.gaps),
                      out / "manifests" / f"{study.study_id}.json")
        return manifest

    # -- metadata + outputs --------------------------------------------------------
    def _build_metadata(self, run_id, request, opts, study, artifacts, files, structured, cache):
        n_fetched = sum(1 for f in files if f.fetch_status == "fetched")
        n_failed = sum(1 for f in files if f.fetch_status == "failed")
        n_restricted = sum(1 for f in files if f.fetch_status == "restricted")
        n_converted = sum(1 for s in structured if s.status == "converted")
        return RetrievalRunMetadata(
            run_id=run_id, request=request, finished_at=datetime.now(timezone.utc),
            mode=opts.mode, tool_version=__version__, config_hash=self.cfg.config_hash,
            adapters=self.cfg.enabled_sources(), n_artifacts=len(artifacts),
            n_fetched=n_fetched, n_failed=n_failed, n_restricted=n_restricted,
            n_converted=n_converted, cache_hits=cache.hits, cache_misses=cache.misses,
        )

    def _write_outputs(self, inventory: StudyInventory, manifest=None) -> None:
        out = self.cfg.outputs_dir
        sid = inventory.study.study_id
        _write_json(out / "inventory" / f"{sid}.json", inventory.model_dump())
        (out / "artifacts" / sid).mkdir(parents=True, exist_ok=True)
        _write_json(out / "artifacts" / sid / "manifest.json",
                    [a.model_dump() for a in inventory.artifacts])
        curated = self._write_curated(inventory, manifest)
        _write_report(out / "reports" / f"{sid}.md", inventory, manifest, curated=curated)

    def _write_curated(self, inventory: StudyInventory, manifest) -> Optional[dict]:
        """Build the human-legible curated/ view (categorized, journal-named). Never aborts a run."""
        cur_cfg = self.cfg.extraction.get("curated", {}) or {}
        if manifest is None or not cur_cfg.get("enabled", True):
            return None
        try:
            from .assets.curate import build_curated_tree
            from .assets.describe import Describer
            from .assets.llm import LLMClient
            sid = inventory.study.study_id
            snippet_dir = self.cfg.outputs_dir / "snippets" / sid
            landing = snippet_dir / f"{sid}_landing.html"
            jats = snippet_dir / f"{sid}_jats.xml"
            use_llm = bool(cur_cfg.get("llm_descriptions", True))
            llm = LLMClient(self.cfg, self.log) if use_llm else None
            if llm is not None:
                llm.start_study()
            describer = Describer(
                landing_html=landing.read_text(encoding="utf-8") if landing.exists() else None,
                jats_xml=jats.read_text(encoding="utf-8") if jats.exists() else None,
                assets=manifest.assets, study=inventory.study, llm=llm, use_llm=use_llm,
            )
            da_text = None
            doc_path = (getattr(manifest, "full_text", None) or {}).get("document_path")
            if doc_path and Path(doc_path).exists():
                try:
                    da_text = json.loads(Path(doc_path).read_text(encoding="utf-8")).get(
                        "data_availability")
                except (ValueError, OSError):
                    da_text = None
            return build_curated_tree(
                inventory.study, manifest, inventory.structured_text, snippet_dir,
                self.cfg.outputs_dir / "curated" / sid,
                link_mode=str(cur_cfg.get("link_mode", "symlink")),
                figure_min_bytes=int(cur_cfg.get("figure_min_bytes", 8000)),
                data_availability=da_text, describer=describer,
                audit=bool(cur_cfg.get("audit", True)), log=self.log)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("Curated view failed for %s: %s", inventory.study.study_id, exc)
            return None


def _logical_key(a) -> Optional[str]:
    """A key identifying the *logical asset* an artifact represents, so mirror URLs collapse.

    All manuscript full-text PDFs share one key (they are mirrors of the same work); other
    fetchables key by normalized filename (when it carries an extension) else canonical URL.
    Returns None for artifacts we shouldn't group (no URL) — they fetch as singletons.
    """
    if a.kind == "pdf":
        return "manuscript_pdf"
    raw = filename_from_url(a.url) if a.url else None
    # Group by filename only when it carries an extension (normalize_filename strips the dot, so
    # the has-extension test must use the raw name); otherwise key by canonical URL.
    if raw and "." in raw:
        fn = normalize_filename(raw)
        if fn:
            return f"file:{fn}"
    cu = canonical_url(a.url) if a.url else None
    return f"url:{cu}" if cu else None


def _fetch_pref(a, prefs: Optional[dict] = None) -> int:
    """Lower = fetch first. Prefer the canonical open source; demote re-render mirrors.

    ``prefs`` may map a logical key to an ordered list of match tokens (checked against the
    access hint + URL); the first matching token's index is the rank. Without config, fall back
    to sensible defaults: open/PMC sources first, Europe PMC ``?pdf=render`` mirrors last.
    """
    url = (a.url or "").lower()
    hint = (a.access_hint or "").lower()
    key = _logical_key(a)
    tokens = (prefs or {}).get(key) if key else None
    if tokens:
        for i, tok in enumerate(tokens):
            t = str(tok).lower()
            if t in hint or t in url:
                return i
        return len(tokens)
    if a.kind == "pdf":
        if hint == "pmc_oa":
            return 0                                   # canonical open-access PDF
        if "pdf=render" in url or "/render" in url:
            return 2                                   # Europe PMC re-render mirror
        return 1                                       # publisher PDF
    return 0 if hint in ("publisher_open", "pmc_oa") else 1


def _group_for_fetch(artifacts, prefs: Optional[dict] = None):
    """Return ``[(key, [artifacts pref-ordered])]`` preserving first-seen position per group.

    Non-fetchable artifacts and ungroupable ones (no URL) pass through as singletons so the
    fetch loop handles them exactly as before.
    """
    groups: dict[str, list] = {}
    out: list = []
    for a in artifacts:
        key = _logical_key(a) if a.fetchable else None
        if key is None:
            out.append((None, [a]))
            continue
        if key not in groups:
            groups[key] = []
            out.append(("__group__", key))
        groups[key].append(a)
    resolved: list = []
    emitted: set = set()
    for item in out:
        if item[0] == "__group__":
            key = item[1]
            if key in emitted:
                continue
            emitted.add(key)
            resolved.append((key, sorted(groups[key], key=lambda a: _fetch_pref(a, prefs))))
        else:
            resolved.append(item)
    return resolved


def _collect_gaps(study, artifacts, files, structured) -> list[str]:
    gaps: list[str] = []
    for key in ("doi", "pmid", "pmcid"):
        if not getattr(study, key):
            gaps.append(f"unresolved identifier: {key}")
    for f in files:
        if f.fetch_status == "failed":
            gaps.append(f"fetch failed: {f.artifact_id} ({f.failure_reason})")
        elif f.fetch_status == "restricted":
            gaps.append(f"restricted artifact not fetched: {f.artifact_id}")
    for s in structured:
        if s.status == "failed":
            gaps.append(f"docling failed: {s.artifact_id} ({s.failure_reason})")
        elif s.status == "skipped":
            gaps.append(f"docling skipped: {s.artifact_id} ({s.failure_reason})")
    return gaps


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=str, indent=2)


def _full_text_block(inv, manifest) -> list[str]:
    """A prominent, path-explicit pointer to the manuscript full text.

    Readers shouldn't have to reverse-engineer opaque artifact IDs to find the paper. This names
    the primary full-text sources with concrete on-disk paths: the JATS XML (best for parsing),
    the Docling markdown (human-readable), and the original PDF.
    """
    if manifest is None:
        return []
    files_by_art = {f.artifact_id: f for f in inv.files}
    article_assets = [a for a in manifest.assets if getattr(a, "asset_type", None) == "article"]

    xml_src = None
    pdf_src = None
    for a in article_assets:
        if not getattr(a, "local_path", None):
            continue
        ft = (getattr(a, "file_type", "") or "").lower()
        is_xml = ft == "xml" or "fulltextxml" in (getattr(a, "url", "") or "").lower()
        if is_xml:
            if xml_src is None:
                xml_src = a
        elif ft == "pdf":
            if pdf_src is None or (getattr(a, "size_bytes", 0) or 0) > (getattr(pdf_src, "size_bytes", 0) or 0):
                pdf_src = a

    # Manuscript markdown = converted structured text whose source bytes are an article asset
    # (this excludes converted *supplement* PDFs, which are also Docling-converted).
    article_ck = {getattr(a, "checksum", None) for a in article_assets if getattr(a, "checksum", None)}
    md_paths: list[tuple] = []
    seen_md: set = set()
    for st in (inv.structured_text or []):
        if st.status != "converted" or not st.markdown_path or st.markdown_path in seen_md:
            continue
        f = files_by_art.get(st.artifact_id)
        if f is not None and f.sha256 and f.sha256 in article_ck:
            seen_md.add(st.markdown_path)
            md_paths.append((st.markdown_path, st.n_chars))

    ft = getattr(manifest, "full_text", None) or {}

    if not (xml_src or pdf_src or md_paths or ft):
        return ["", "## Full text",
                "- None openly retrieved (no article-level asset with local bytes was validated).", ""]

    def _sz(n) -> str:
        return f"{n:,} bytes" if n else "?"

    out = ["", "## Full text", ""]
    if ft.get("document_path"):
        out.append(f"- **Agent-native document ({ft.get('source')}, for metadata extraction):** "
                   f"`{ft['document_path']}` ({ft.get('n_sections', 0)} sections, "
                   f"{ft.get('char_count', 0):,} chars)")
    if ft.get("markdown_path"):
        out.append(f"- **Clean sectioned markdown:** `{ft['markdown_path']}`")
    if xml_src:
        out.append(f"- **JATS XML (structured, best for parsing):** `{xml_src.local_path}` "
                   f"({_sz(getattr(xml_src, 'size_bytes', None))}, via `{xml_src.source}`)")
    for p, n in md_paths:
        out.append(f"- **Markdown (Docling of the PDF, human-readable):** `{p}`"
                   + (f" ({n:,} chars)" if n else ""))
    if pdf_src:
        out.append(f"- **PDF (original):** `{pdf_src.local_path}` "
                   f"({_sz(getattr(pdf_src, 'size_bytes', None))}, via `{pdf_src.source}`)")
    out.append("")
    return out


def _write_report(path: Path, inv: StudyInventory, manifest=None, curated=None) -> None:
    s = inv.study
    m = inv.run
    by_kind: dict[str, int] = {}
    for a in inv.artifacts:
        by_kind[a.kind] = by_kind.get(a.kind, 0) + 1
    by_access: dict[str, int] = {}
    for a in inv.artifacts:
        by_access[a.license.access_status] = by_access.get(a.license.access_status, 0) + 1

    lines = [
        f"# Retrieval inventory — {s.study_id}",
        "",
        f"- Title: {s.title or '(unresolved)'}",
        f"- DOI: `{s.doi or '—'}`  PMID: `{s.pmid or '—'}`  PMCID: `{s.pmcid or '—'}`",
        f"- Year: {s.year or '?'}  Journal: {s.journal or '—'}",
        f"- Open access: {s.is_open_access}",
        f"- Landing page: {s.landing_page_url or '—'}",
        f"- Accessions: {', '.join(s.accessions) or '—'}",
    ]
    if m:
        lines += [
            "",
            "## Run",
            f"- Run ID: {m.run_id}  Mode: {m.mode}  Tool: {m.tool_version}",
            f"- Config hash: `{m.config_hash}`  Adapters: {', '.join(m.adapters)}",
            f"- Artifacts: {m.n_artifacts}  Fetched: {m.n_fetched}  Failed: {m.n_failed}  "
            f"Restricted: {m.n_restricted}  Converted: {m.n_converted}",
            f"- Cache hits/misses: {m.cache_hits}/{m.cache_misses}",
        ]
        lines.append("- NOTE: the counts above are the *legacy artifact-fetch* loop only. The "
                     "asset layer below (incl. the LLM planner) is the source of truth for what "
                     "was actually retrieved.")

    # Human-legible curated view (start here): categorized, journal-named files + INDEX.
    if curated and curated.get("index"):
        counts = ", ".join(f"{k}={v}" for k, v in (curated.get("counts") or {}).items())
        lines += ["", "## Curated output (human-legible)",
                  f"- Start here: `{curated['index']}`" + (f"  ({counts})" if counts else "")]

    # Where is the full text? Put it up top with concrete paths, before the long asset lists.
    lines += _full_text_block(inv, manifest)

    # Asset layer — the real inventory. The legacy ArtifactRecord counters above do NOT include
    # asset-layer fetches (LLM planner recoveries, Zenodo expansion), so a run can show
    # "Fetched: 0" yet have retrieved the manuscript. Surface that here so the report can't mislead.
    if manifest is not None:
        validated = [a for a in manifest.assets
                     if getattr(a, "local_path", None) and getattr(a, "validated", False)]
        lines += [
            "",
            "## Assets (asset layer — source of truth)",
            f"- Status: **{manifest.status}**  |  Assets: {len(manifest.assets)}  |  "
            f"Fetched+validated: {len(validated)}  |  Gaps: {len(manifest.gaps)}",
        ]
        if validated:
            lines += ["", "### Retrieved (validated files)"]
            for a in validated:
                size = f"{a.size_bytes} bytes" if a.size_bytes else "?"
                tag = "  ⟵ recovered by LLM planner" if a.source == "llm" else ""
                lines.append(f"- **[{a.asset_type}]** {a.label or a.url or a.asset_id} — "
                             f"{a.file_type or '?'}, {size}, via `{a.source}`{tag}")
        if manifest.gaps:
            lines += ["", "### Asset gaps"]
            for g in manifest.gaps:
                what = g.missing_asset_type or g.missing_label or "?"
                lines.append(f"- [{g.severity}] {what} — {g.detail}")

    lines += ["", "## Artifacts by kind"]
    lines += [f"- {k}: {v}" for k, v in sorted(by_kind.items())]
    lines += ["", "## Artifacts by access status"]
    lines += [f"- {k}: {v}" for k, v in sorted(by_access.items())]
    n_dedup = sum(1 for f in inv.files if f.fetch_status == "deduplicated")
    if n_dedup:
        lines += ["", f"_Fetch dedup: {n_dedup} mirror artifact(s) collapsed (same logical asset "
                  "or identical bytes) — not downloaded twice._"]

    lines += ["", "## Artifact detail", ""]
    files_by_artifact = {f.artifact_id: f for f in inv.files}
    for a in inv.artifacts:
        f = files_by_artifact.get(a.artifact_id)
        status = f.fetch_status if f else ("—" if not a.fetchable else "not fetched")
        lic = a.license
        lines.append(
            f"- **[{a.kind}]** {a.label or a.url or a.artifact_id}  "
            f"`{a.artifact_id}`\n"
            f"    - url: {a.url or '—'}\n"
            f"    - access: {lic.access_status} | license: {lic.license_name or '—'} | "
            f"download: {lic.download_allowed} | fetch: {status}"
            + (f"\n    - file: {f.normalized_filename} ({f.inferred_type}, "
               f"{f.file_size} bytes) sha256={(f.sha256 or '')[:12]}" if f and f.fetch_status == "fetched" else "")
        )

    if inv.structured_text:
        lines += ["", "## Structured text (Docling)", ""]
        for st in inv.structured_text:
            lines.append(f"- {st.artifact_id}: {st.status}"
                         + (f" ({st.failure_reason})" if st.failure_reason else "")
                         + (f" — {st.markdown_path}" if st.markdown_path else ""))
            if st.status == "converted":
                lines.append(f"    - text: {st.n_chars} chars, {st.n_captions} figure/table captions")
                lines.append(f"    - visuals: {len(st.image_assets)} image(s), "
                             f"{len(st.table_assets)} table export(s) in {st.assets_dir}")

    if inv.gaps:
        lines += ["", "## Gaps & unresolved", ""]
        lines += [f"- {g}" for g in inv.gaps]
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
