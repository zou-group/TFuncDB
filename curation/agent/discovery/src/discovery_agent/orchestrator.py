"""Pipeline orchestration: plan -> search -> normalize -> dedup -> score -> write artifacts.

Deterministic by default. The LLM layer is not invoked here unless a future caller wires in
the opt-in expansion/classification stages; the MVP/smoke path is fully deterministic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import __version__
from .cache import Cache
from .config import Config
from .deduplication import deduplicate
from .logging_utils import JsonlLogger, get_logger
from .models import CandidateStudy, NormalizedRecord, RawRecord, RunMetadata
from .compare import classify_llm_candidates, summarize_llm_cost, _read_jsonl
from .llm.runtime import (
    api_key_present,
    expand_queries_if_enabled,
    query_expansion_enabled,
    rerank_with_llm_if_enabled,
)
from .query_planner import build_queries
from .relevance import RelevanceScorer
from .sources import load_source


@dataclass
class RunOptions:
    mode: str = "full"
    sources: Optional[list[str]] = None
    max_queries: Optional[int] = None
    max_records_per_query: Optional[int] = None
    use_cache: bool = True
    # LLM query expansion: None = use config default; True/False = explicit override.
    llm_query_expansion: Optional[bool] = None
    max_generated_queries: Optional[int] = None
    # Inject confirmed-study exemplars into the expansion prompt (in-context learning).
    use_exemplars: bool = False
    # LLM relevance re-ranking of the ambiguity band: None=config default, True/False=override.
    rerank_llm: Optional[bool] = None
    # Override the rerank-stage model (e.g. claude-haiku-4-5 vs claude-sonnet-4-6); None=config.
    rerank_model: Optional[str] = None
    # Force the rerank LLM to actually examine each candidate (bypass cache) — for benchmarking.
    rerank_fresh: bool = False
    # Number of top-ranked studies to surface; None = report all (no top-N selection).
    top_studies: Optional[int] = None
    # Optional label appended to the run id (lets multiple arms in one command stay distinct).
    run_label: Optional[str] = None


def summarize_top_studies(
    candidates: list[CandidateStudy], n: Optional[int]
) -> list[dict]:
    """Return lightweight summaries of the ``n`` highest-confidence studies.

    ``candidates`` are assumed already sorted by descending relevance (as produced by
    :meth:`RelevanceScorer.score_all`). The relevance score is surfaced as ``confidence`` —
    higher means more T-cell / perturbation / phenotype evidence and fewer negative signals.
    Returns ``[]`` when ``n`` is falsy so callers can treat it as "no top-N requested".
    """
    if not n or n <= 0:
        return []
    out: list[dict] = []
    for rank, c in enumerate(candidates[:n], start=1):
        f = c.relevance_features
        out.append(
            {
                "rank": rank,
                "candidate_id": c.candidate_id,
                "doi": c.doi,
                "pmid": c.pmid,
                "title": c.title,
                "year": c.year,
                "confidence": c.relevance_score,
                "priority": c.priority,
                "sources": c.sources,
                "tcell_terms": f.tcell_terms,
                "perturbation_terms": f.perturbation_terms,
                "phenotype_terms": f.phenotype_terms,
            }
        )
    return out


class Orchestrator:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.log = get_logger()

    def _resolve_options(self, opts: RunOptions) -> RunOptions:
        """Apply smoke/pilot presets from test_seeds.yaml unless explicitly overridden."""
        presets = self.cfg.test_seeds.get(opts.mode, {})
        if opts.sources is None:
            opts.sources = presets.get("sources") or self.cfg.enabled_sources()
        # Keep only sources that are enabled in sources.yaml.
        enabled = set(self.cfg.enabled_sources())
        opts.sources = [s for s in opts.sources if s in enabled]
        if opts.max_queries is None:
            opts.max_queries = presets.get("max_queries")
        if opts.max_records_per_query is None:
            opts.max_records_per_query = presets.get(
                "max_records_per_query",
                self.cfg.source_defaults().get("max_records_per_query", 200),
            )
        return opts

    def run(self, opts: RunOptions) -> RunMetadata:
        opts = self._resolve_options(opts)
        started_at = datetime.now(timezone.utc)
        run_id = started_at.strftime("%Y%m%dT%H%M%SZ")
        if opts.run_label:
            run_id = f"{run_id}_{opts.run_label}"
        out = self.cfg.outputs_dir
        for sub in ("raw", "normalized", "candidates", "logs", "reports", "cache"):
            (out / sub).mkdir(parents=True, exist_ok=True)

        search_log = JsonlLogger(out / "logs" / f"search_{run_id}.jsonl")
        dedup_log = JsonlLogger(out / "logs" / f"dedup_{run_id}.jsonl")
        cache = Cache(out / "cache", enabled=opts.use_cache)

        if not opts.sources:
            raise RuntimeError("No enabled sources selected for this run.")

        self.log.info(
            "Run %s (mode=%s) sources=%s config=%s",
            run_id, opts.mode, opts.sources, self.cfg.config_hash,
        )

        # 1. Plan (deterministic baseline + optional LLM-generated queries)
        queries = build_queries(self.cfg, max_queries=opts.max_queries)
        self.log.info("Planned %d deterministic queries", len(queries))

        llm_log = JsonlLogger(out / "logs" / f"llm_{run_id}.jsonl")
        generated = expand_queries_if_enabled(
            self.cfg,
            queries,
            cache=cache,
            decision_log=llm_log,
            override=opts.llm_query_expansion,
            max_generated=opts.max_generated_queries,
            use_exemplars=opts.use_exemplars,
        )
        if opts.max_queries is not None:
            generated = generated[: max(0, opts.max_queries - len(queries))]
        if generated:
            queries = queries + generated
            self.log.info("Added %d LLM-generated queries (total %d)", len(generated), len(queries))

        # 2. Search + 3. Normalize (per source)
        raw_records: list[RawRecord] = []
        normalized: list[NormalizedRecord] = []
        for source_name in opts.sources:
            source = load_source(source_name, self.cfg, cache, search_log)
            for query in queries:
                try:
                    recs = source.search(query, max_records=opts.max_records_per_query)
                except Exception as exc:  # noqa: BLE001 - log and continue across sources
                    search_log.log(
                        event="error", source=source_name, query_id=query.query_id, error=str(exc)
                    )
                    self.log.warning("Search failed (%s/%s): %s", source_name, query.query_id, exc)
                    continue
                raw_records.extend(recs)
                for rec in recs:
                    try:
                        normalized.append(source.normalize(rec))
                    except Exception as exc:  # noqa: BLE001
                        search_log.log(
                            event="normalize_error",
                            source=source_name,
                            source_id=rec.source_id,
                            error=str(exc),
                        )

        self.log.info("Retrieved %d raw / %d normalized records", len(raw_records), len(normalized))

        # 4. Deduplicate
        candidates = deduplicate(normalized, logger=dedup_log)
        self.log.info("Deduplicated to %d candidate studies", len(candidates))

        # 5. Relevance pre-scoring + ranking (candidates returned in descending score order)
        scorer = RelevanceScorer(self.cfg)
        candidates = scorer.score_all(candidates)

        # 5a. Optional LLM relevance re-ranking of the *ambiguity band* (calibrated P(hit)).
        candidates, rerank_stats = rerank_with_llm_if_enabled(
            self.cfg, candidates, cache=cache, decision_log=llm_log, override=opts.rerank_llm,
            model_override=opts.rerank_model, force_fresh=opts.rerank_fresh,
        )

        # 5b. Select the top-N most relevant studies, if requested.
        top = summarize_top_studies(candidates, opts.top_studies)
        if top:
            self.log.info("Selected top %d of %d candidate studies", len(top), len(candidates))

        # 5c. LLM provenance: how much of the result is attributable to LLM-generated queries.
        llm_provenance = self._llm_provenance(
            opts, generated, candidates, out / "logs" / f"llm_{run_id}.jsonl"
        )

        # 6. Write artifacts
        meta = RunMetadata(
            run_id=run_id,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            mode=opts.mode,
            tool_version=__version__,
            config_hash=self.cfg.config_hash,
            vocabulary_version=self.cfg.vocabulary_version,
            sources=opts.sources,
            n_queries=len(queries),
            n_generated_queries=len(generated),
            n_raw_records=len(raw_records),
            n_normalized_records=len(normalized),
            n_candidates=len(candidates),
            n_llm_judged=rerank_stats["judged"],
            n_llm_confirmed=rerank_stats["confirmed"],
            n_llm_rejected=rerank_stats["rejected"],
            top_studies=top,
        )
        self._write_artifacts(
            run_id, queries, raw_records, normalized, candidates, meta, cache, llm_provenance
        )
        if top:
            self._write_top_studies(run_id, top)
        self.log.info(
            "Done. cache hits=%d misses=%d. Artifacts under %s",
            cache.hits, cache.misses, out,
        )
        return meta

    # -- LLM provenance ------------------------------------------------------------
    def _llm_provenance(self, opts, generated, candidates, llm_log_path) -> dict:
        """Summarize how much of this run is attributable to the LLM (for the report)."""
        generated_qids = {q.query_id for q in generated}
        cand_dicts = [
            {"candidate_id": c.candidate_id, "query_ids": c.query_ids} for c in candidates
        ]
        assisted, only = classify_llm_candidates(cand_dicts, generated_qids)
        if generated:
            status = "on"
        elif not query_expansion_enabled(self.cfg, opts.llm_query_expansion):
            status = "disabled"
        elif not api_key_present(self.cfg):
            status = "no-api-key"
        else:
            status = "no-queries-generated"
        return {
            "status": status,
            "n_generated_queries": len(generated),
            "model": generated[0].model if generated else self.cfg.llm_model_config().get("name"),
            "prompt_version": generated[0].prompt_version if generated else None,
            "candidates_assisted": len(assisted),
            "candidates_llm_only": len(only),
            "cost": summarize_llm_cost(_read_jsonl(llm_log_path)),
        }

    # -- artifact writers ----------------------------------------------------------
    def _write_artifacts(
        self, run_id, queries, raw_records, normalized, candidates, meta, cache, llm_provenance=None
    ):
        out = self.cfg.outputs_dir
        _write_jsonl(out / "raw" / f"raw_{run_id}.jsonl", (r.model_dump() for r in raw_records))
        _write_jsonl(
            out / "normalized" / f"normalized_{run_id}.jsonl",
            (n.model_dump() for n in normalized),
        )
        _write_jsonl(
            out / "candidates" / f"candidates_{run_id}.jsonl",
            (c.model_dump() for c in candidates),
        )
        _write_json(
            out / "reports" / f"queries_{run_id}.json",
            [q.model_dump() for q in queries],
        )
        _write_json(out / "reports" / f"run_{run_id}.json", meta.model_dump())
        _write_report(
            out / "reports" / f"report_{run_id}.md", meta, candidates, cache, llm_provenance
        )

    def _write_top_studies(self, run_id, top: list[dict]) -> None:
        """Write the top-N selection as both JSONL (machine) and Markdown (human)."""
        out = self.cfg.outputs_dir
        _write_jsonl(out / "reports" / f"top_studies_{run_id}.jsonl", iter(top))
        lines = [f"# Top {len(top)} studies — run {run_id}", ""]
        for s in top:
            ident = s["doi"] or s["pmid"] or s["candidate_id"]
            title = s["title"] or "(no title)"
            lines.append(
                f"{s['rank']}. **conf {s['confidence']:.1f}** [{s['priority']}] {title}"
            )
            lines.append(
                f"   - `{ident}` ({s['year'] or '?'}; {', '.join(s['sources'])})"
            )
            lines.append(
                f"   - T-cell: {', '.join(s['tcell_terms']) or '—'} | "
                f"perturbation/screen: {', '.join(s['perturbation_terms']) or '—'} | "
                f"phenotype: {', '.join(s['phenotype_terms']) or '—'}"
            )
        (out / "reports" / f"top_studies_{run_id}.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def search_title(
    cfg: Config,
    title: str,
    sources: list[str],
    max_records: int = 10,
    use_cache: bool = True,
) -> list[NormalizedRecord]:
    """Look up a paper by exact title across the named sources.

    Reuses each adapter's cached, logged search path. Returns normalized records (not
    deduplicated) so callers see exactly what each source returned. Sources need only be
    configured in sources.yaml — they do not have to be ``enabled`` for discovery runs.
    """
    out = cfg.outputs_dir
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    search_log = JsonlLogger(out / "logs" / f"title_search_{run_id}.jsonl")
    cache = Cache(out / "cache", enabled=use_cache)

    results: list[NormalizedRecord] = []
    for source_name in sources:
        source = load_source(source_name, cfg, cache, search_log)
        try:
            raw = source.search_by_title(title, max_records=max_records)
        except NotImplementedError:
            search_log.log(event="title_search_skip", source=source_name, reason="not_implemented")
            continue
        except Exception as exc:  # noqa: BLE001 - continue across sources
            search_log.log(event="error", source=source_name, error=str(exc), title=title)
            continue
        for rec in raw:
            try:
                results.append(source.normalize(rec))
            except Exception as exc:  # noqa: BLE001
                search_log.log(event="normalize_error", source=source_name, error=str(exc))
    return results


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")


def _write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, default=str, indent=2)


def _write_report(
    path: Path,
    meta: RunMetadata,
    candidates: list[CandidateStudy],
    cache: Cache,
    llm_provenance: Optional[dict] = None,
) -> None:
    by_priority = {"high": 0, "medium": 0, "low": 0}
    needs_review = 0
    for c in candidates:
        by_priority[c.priority] += 1
        needs_review += int(c.needs_review)

    lines = [
        f"# Discovery run {meta.run_id}",
        "",
        f"- Mode: **{meta.mode}**",
        f"- Tool version: {meta.tool_version}",
        f"- Config hash: `{meta.config_hash}`",
        f"- Vocabulary version: {meta.vocabulary_version}",
        f"- Sources: {', '.join(meta.sources)}",
        "",
        "## Counts",
        f"- Queries executed: {meta.n_queries} "
        f"({meta.n_generated_queries} LLM-generated)",
        f"- Raw records: {meta.n_raw_records}",
        f"- Normalized records: {meta.n_normalized_records}",
        f"- Candidate studies: {meta.n_candidates}",
        f"- Cache hits/misses: {cache.hits}/{cache.misses}",
        "",
        "## Candidate priority",
        f"- high: {by_priority['high']}",
        f"- medium: {by_priority['medium']}",
        f"- low: {by_priority['low']}",
        f"- flagged needs_review: {needs_review}",
        "",
    ]
    lines += _llm_provenance_lines(llm_provenance)
    lines += ["## Top candidates", ""]
    for c in candidates[:25]:
        ident = c.doi or c.pmid or c.candidate_id
        title = c.title or "(no title)"
        lines.append(f"- **{c.relevance_score:.1f}** [{c.priority}] {title} — `{ident}` "
                     f"({', '.join(c.sources)})")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _llm_provenance_lines(prov: Optional[dict]) -> list[str]:
    """Render the 'LLM provenance' report section (always present, even when LLM is off)."""
    if not prov:
        return []
    cost = prov.get("cost", {}) or {}
    lines = [
        "## LLM provenance",
        f"- Query expansion: **{prov.get('status', 'unknown')}**"
        + (f" (model `{prov['model']}`, prompt `{prov.get('prompt_version')}`)"
           if prov.get("status") == "on" else ""),
        f"- LLM-generated queries: {prov.get('n_generated_queries', 0)}",
        f"- Candidates assisted by an LLM query: {prov.get('candidates_assisted', 0)} "
        f"(found *only* via LLM: {prov.get('candidates_llm_only', 0)})",
        f"- LLM calls: {cost.get('calls', 0)} "
        f"(cache hits {cost.get('cache_hits', 0)}/{cost.get('n_events', 0)}); "
        f"tokens in/out: {cost.get('input_tokens', 0):,}/{cost.get('output_tokens', 0):,}",
        "",
    ]
    return lines
