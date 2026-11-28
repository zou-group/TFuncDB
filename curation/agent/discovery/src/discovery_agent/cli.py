"""Command-line interface for the discovery agent."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import json
from datetime import datetime, timezone

from .compare import (
    compare_arms,
    compare_runs,
    load_gold,
    load_run,
    render_arms_markdown,
    render_compare_markdown,
)
from .config import default_base_dir, load_config
from .llm.runtime import query_expansion_enabled
from .orchestrator import Orchestrator, RunOptions, search_title
from .query_planner import build_queries


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=default_base_dir(),
        help="Package root containing config/ and outputs/ (default: inferred).",
    )


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="discovery-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    run_p = sub.add_parser("run", help="Run the discovery pipeline.")
    _add_common(run_p)
    mode = run_p.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Tiny end-to-end smoke run.")
    mode.add_argument("--pilot", action="store_true", help="Small pilot run.")
    run_p.add_argument("--sources", type=_csv, help="Comma-separated source names.")
    run_p.add_argument("--max-queries", type=int, help="Cap total queries executed.")
    run_p.add_argument("--max-records-per-query", type=int, help="Cap records per (source,query).")
    run_p.add_argument(
        "--top-studies", "-n", type=int, default=None, metavar="N",
        help="Output the top N most relevant studies (highest confidence) and write "
             "outputs/reports/top_studies_<run>.{jsonl,md}.",
    )
    run_p.add_argument("--no-cache", action="store_true", help="Disable the response cache.")
    # LLM query expansion is ON by default; these flags override the config default.
    llm_group = run_p.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--enable-llm-query-expansion", dest="llm_query_expansion",
        action="store_true", default=None,
        help="Force-enable LLM query expansion (default: on, from config).",
    )
    llm_group.add_argument(
        "--no-llm-query-expansion", dest="llm_query_expansion",
        action="store_false", default=None,
        help="Disable LLM query expansion for this run (deterministic baseline only).",
    )
    run_p.add_argument("--max-generated-queries", type=int, default=None,
                       help="Cap LLM-generated queries (default: from config budget).")
    run_p.add_argument("--rerank-llm", dest="rerank_llm", action="store_true", default=None,
                       help="LLM reads title+abstract of the ambiguity-band candidates and "
                            "calibrated-re-ranks (P(hit)); costs scale with band size.")

    # plan: print the deterministic query plan without executing.
    plan_p = sub.add_parser("plan", help="Print the deterministic query plan (no network).")
    _add_common(plan_p)
    plan_p.add_argument("--max-queries", type=int)

    # search-title: direct lookup of a paper by its exact title.
    title_p = sub.add_parser(
        "search-title", help="Search sources (e.g. PubMed, arXiv) directly by paper title."
    )
    _add_common(title_p)
    title_p.add_argument("title", help="The paper title to search for.")
    title_p.add_argument(
        "--sources", type=_csv, default=["pubmed", "arxiv"],
        help="Comma-separated source names (default: pubmed,arxiv).",
    )
    title_p.add_argument("--max-records", type=int, default=10,
                         help="Max records per source (default: 10).")
    title_p.add_argument("--no-cache", action="store_true", help="Disable the response cache.")
    title_p.add_argument("--json", action="store_true", help="Emit results as JSON to stdout.")
    title_p.add_argument("--no-save", action="store_true",
                         help="Do not write a results file (default: save to outputs/title_search/).")
    title_p.add_argument("--out", type=Path,
                         help="Explicit results file path (overrides the default location).")

    # compare: diff two finished runs (e.g. deterministic vs deterministic + LLM).
    cmp_p = sub.add_parser(
        "compare", help="Compare two runs (baseline A vs B): net-new, recall, top-N overlap, cost."
    )
    _add_common(cmp_p)
    cmp_p.add_argument("run_a", help="Baseline run id (e.g. deterministic-only).")
    cmp_p.add_argument("run_b", help="Comparison run id (e.g. deterministic + LLM).")
    cmp_p.add_argument("--top-n", type=int, default=10, help="Top-N window for overlap/recall.")
    cmp_p.add_argument("--gold", type=Path,
                       help="Gold-positive set: a dir of YAMLs (e.g. ../../screens), or a "
                            ".json/.txt/.csv of DOIs/PMIDs.")
    cmp_p.add_argument("--input-price", type=float, default=None,
                       help="USD per 1M input tokens (to estimate cost).")
    cmp_p.add_argument("--output-price", type=float, default=None,
                       help="USD per 1M output tokens (to estimate cost).")
    cmp_p.add_argument("--fuzzy-title", type=float, default=None, metavar="T",
                       help="Enable fuzzy title matching at similarity threshold T (e.g. 0.92).")
    cmp_p.add_argument("--json", action="store_true", help="Emit the comparison as JSON.")

    # benchmark: run all arms (deterministic / +LLM / +LLM+ICL) and compare in ONE command.
    bench_p = sub.add_parser(
        "benchmark",
        help="One command: run deterministic, +LLM, and +LLM+ICL arms, then compare vs gold.",
    )
    _add_common(bench_p)
    bmode = bench_p.add_mutually_exclusive_group()
    bmode.add_argument("--smoke", action="store_true", help="Tiny end-to-end arms.")
    bmode.add_argument("--pilot", action="store_true", help="Small pilot arms.")
    bench_p.add_argument("--gold", type=Path,
                         help="Gold set (dir of YAMLs or .json/.txt) for recall.")
    bench_p.add_argument("--arms", type=_csv, default=None,
                         help="Subset of arms to run (default: deterministic,llm,llm_icl).")
    bench_p.add_argument("--top-studies", type=int, default=25,
                         help="Top studies to surface per arm (default: 25).")
    bench_p.add_argument("--top-n", type=int, default=25,
                         help="Top-N window for recall (default: 25).")
    bench_p.add_argument("--fuzzy-title", type=float, default=None, metavar="T",
                         help="Enable fuzzy title matching at similarity threshold T (e.g. 0.92).")
    bench_p.add_argument("--max-records-per-query", type=int)
    bench_p.add_argument("--rerank-llm", dest="rerank_llm", action="store_true", default=None,
                         help="LLM calibrated-re-ranks the ambiguity band (reads abstracts) per arm.")
    bench_p.add_argument("--no-cache", action="store_true", help="Disable the response cache.")
    bench_p.add_argument("--input-price", type=float, default=None)
    bench_p.add_argument("--output-price", type=float, default=None)

    # validate: load + validate config and report the hash.
    val_p = sub.add_parser("validate", help="Validate configuration and print the config hash.")
    _add_common(val_p)

    # calibrate: fit the calibrated-ranking logistic coefficients from a finished LLM run + gold.
    cal_p = sub.add_parser(
        "calibrate",
        help="Fit P(hit) ranking coefficients from a finished --rerank-llm run labelled by gold.",
    )
    _add_common(cal_p)
    cal_p.add_argument("run_id", help="A finished run id whose candidates carry LLM verdicts.")
    cal_p.add_argument("--gold", type=Path, required=True,
                       help="Gold-positive set (dir of YAMLs or .json/.txt/.csv).")
    cal_p.add_argument("--out", type=Path, default=None,
                       help="Where to write coefficients (default: config/relevance_calibration.json).")
    cal_p.add_argument("--l2", type=float, default=1.0, help="L2 regularization strength.")

    # rerank-bench: the 5-way comparison (deterministic / llm / llm+ICL / +Haiku rerank /
    # +Sonnet rerank) in one command, reporting token cost and elapsed time per arm.
    rb_p = sub.add_parser(
        "rerank-bench",
        help="Compare deterministic vs LLM vs LLM+ICL vs LLM+Haiku-rerank vs LLM+Sonnet-rerank "
             "(token cost + wall time per arm). The rerank arms actually read each title+abstract.",
    )
    _add_common(rb_p)
    rbmode = rb_p.add_mutually_exclusive_group()
    rbmode.add_argument("--smoke", action="store_true", help="Tiny end-to-end arms.")
    rbmode.add_argument("--pilot", action="store_true", help="Small pilot arms.")
    rb_p.add_argument("--gold", type=Path, help="Gold set (dir of YAMLs or .json/.txt) for recall.")
    rb_p.add_argument("--arms", type=_csv, default=None,
                      help=f"Override the arm set (default: {','.join(_RERANK_ARMS)}).")
    rb_p.add_argument("--top-studies", type=int, default=25)
    rb_p.add_argument("--top-n", type=int, default=25, help="Top-N window for recall.")
    rb_p.add_argument("--fuzzy-title", type=float, default=None, metavar="T")
    rb_p.add_argument("--max-records-per-query", type=int)
    rb_p.add_argument("--no-cache", action="store_true",
                      help="Disable the response cache for non-rerank stages too.")
    rb_p.add_argument("--input-price", type=float, default=None,
                      help="Flat USD/1M input tokens override (default: per-model pricing).")
    rb_p.add_argument("--output-price", type=float, default=None,
                      help="Flat USD/1M output tokens override (default: per-model pricing).")
    # Present so _benchmark can read it uniformly; the rerank arms set rerank per-arm.
    rb_p.set_defaults(rerank_llm=None)

    return parser


def _rerank_enabled(cfg, override: bool | None) -> bool:
    if override is not None:
        return override
    return bool((cfg.llm.get("features", {}) or {}).get("relevance_classifier", {}).get("enabled", False))


def _ensure_llm_key(cfg, override: bool | None, rerank_override: bool | None = None) -> None:
    """Prompt (hidden) for the Anthropic API key when any LLM stage is enabled.

    The key is held in this process's environment for the run only — never written to disk or
    shell history. Non-interactive (no TTY, e.g. a batch job) or an empty entry leaves the key
    unset, so the LLM stage simply skips and the deterministic pipeline runs unchanged.
    """
    if not query_expansion_enabled(cfg, override) and not _rerank_enabled(cfg, rerank_override):
        return
    key_env = cfg.llm_api_key_env
    if os.environ.get(key_env):
        return
    if not sys.stdin.isatty():
        print(f"[llm] query expansion enabled but {key_env} is unset and this is not an "
              "interactive terminal — LLM expansion will be skipped.", file=sys.stderr)
        return
    try:
        key = getpass.getpass(
            f"Anthropic API key for LLM query expansion (hidden; used for this run only, "
            "press Enter to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    if key:
        os.environ[key_env] = key
    else:
        print("[llm] no key entered — LLM expansion will be skipped for this run.", file=sys.stderr)


def _run(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    _ensure_llm_key(cfg, args.llm_query_expansion, args.rerank_llm)
    mode = "smoke" if args.smoke else "pilot" if args.pilot else "full"
    opts = RunOptions(
        mode=mode,
        sources=args.sources,
        max_queries=args.max_queries,
        max_records_per_query=args.max_records_per_query,
        use_cache=not args.no_cache,
        llm_query_expansion=args.llm_query_expansion,
        max_generated_queries=args.max_generated_queries,
        top_studies=args.top_studies,
        rerank_llm=args.rerank_llm,
    )
    meta = Orchestrator(cfg).run(opts)
    print(f"Run {meta.run_id}: {meta.n_candidates} candidates from "
          f"{meta.n_raw_records} raw records across {meta.n_queries} queries "
          f"({meta.n_generated_queries} LLM-generated).")
    if meta.n_llm_judged:
        print(f"LLM re-ranked {meta.n_llm_judged} ambiguity-band candidates "
              f"({meta.n_llm_confirmed} confirmed, {meta.n_llm_rejected} rejected, "
              f"{meta.n_llm_judged - meta.n_llm_confirmed - meta.n_llm_rejected} uncertain).")
    if meta.top_studies:
        _print_top_studies(meta.top_studies)
    return 0


def _print_top_studies(top: list[dict]) -> None:
    print(f"\n# Top {len(top)} studies by confidence\n")
    for s in top:
        ident = s["doi"] or s["pmid"] or s["candidate_id"]
        title = s["title"] or "(no title)"
        print(f"{s['rank']:>2}. [conf {s['confidence']:.1f} · {s['priority']}] {title}")
        print(f"    {ident}  ({s['year'] or '?'}; {', '.join(s['sources'])})")
        print(f"    T-cell: {', '.join(s['tcell_terms']) or '—'} | "
              f"perturbation/screen: {', '.join(s['perturbation_terms']) or '—'} | "
              f"phenotype: {', '.join(s['phenotype_terms']) or '—'}")


def _plan(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    queries = build_queries(cfg, max_queries=args.max_queries)
    print(f"# {len(queries)} deterministic queries (vocab {cfg.vocabulary_version})")
    for q in queries:
        clause_str = " AND ".join("(" + " OR ".join(c) + ")" for c in q.clauses)
        print(f"{q.query_id}\t{clause_str}")
    return 0


def _search_title(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    known = set(cfg.sources.get("sources", {}))
    unknown = [s for s in args.sources if s not in known]
    if unknown:
        print(f"[error] unknown source(s): {', '.join(unknown)}. Known: {sorted(known)}",
              file=sys.stderr)
        return 2
    records = search_title(
        cfg, args.title, sources=args.sources,
        max_records=args.max_records, use_cache=not args.no_cache,
    )

    # Persist results unless suppressed.
    out_path = None
    if not args.no_save:
        if args.out is not None:
            out_path = args.out
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            out_path = cfg.outputs_dir / "title_search" / f"title_{ts}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r.model_dump(), default=str) + "\n")

    if args.json:
        print(json.dumps([r.model_dump() for r in records], default=str, indent=2))
    elif not records:
        print(f"No matches for title: {args.title!r}")
    else:
        print(f"# {len(records)} record(s) for title: {args.title!r}\n")
        for r in records:
            ident = r.doi or r.preprint_doi or r.pmid or r.source_id
            print(f"[{r.source}] {r.title or '(no title)'}")
            print(f"    id={ident}  year={r.year or '?'}  url={r.url or ''}")
    if out_path is not None:
        print(f"\nSaved {len(records)} record(s) to {out_path}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    try:
        run_a = load_run(cfg.outputs_dir, args.run_a)
        run_b = load_run(cfg.outputs_dir, args.run_b)
    except FileNotFoundError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    gold = load_gold(args.gold) if args.gold else None
    report = compare_runs(
        run_a, run_b,
        top_n=args.top_n,
        gold=gold,
        fuzzy_title=args.fuzzy_title,
        input_usd_per_mtok=args.input_price,
        output_usd_per_mtok=args.output_price,
    )
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return 0
    md = render_compare_markdown(report)
    out_path = cfg.outputs_dir / "reports" / f"compare_{args.run_a}_vs_{args.run_b}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved comparison to {out_path}")
    return 0


_ARM_OPTS = {
    "deterministic": dict(llm_query_expansion=False, use_exemplars=False),
    "llm": dict(llm_query_expansion=True, use_exemplars=False),
    "llm_icl": dict(llm_query_expansion=True, use_exemplars=False),  # exemplars set below
    # LLM-alone (query expansion on) + calibrated ambiguity-band rerank, one per model.
    # rerank_fresh forces a real title+abstract read each run (no cache shortcut).
    "llm_rerank_haiku": dict(llm_query_expansion=True, use_exemplars=False,
                             rerank_llm=True, rerank_model="claude-haiku-4-5", rerank_fresh=True),
    "llm_rerank_sonnet": dict(llm_query_expansion=True, use_exemplars=False,
                              rerank_llm=True, rerank_model="claude-sonnet-4-6", rerank_fresh=True),
}

# The full 5-way comparison surfaced by the `rerank-bench` command.
_RERANK_ARMS = ["deterministic", "llm", "llm_icl", "llm_rerank_haiku", "llm_rerank_sonnet"]


def _benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    # Arms 'llm'/'llm_icl' need a key; force the prompt regardless of config default.
    _ensure_llm_key(cfg, override=True, rerank_override=args.rerank_llm)
    gold = load_gold(args.gold) if args.gold else None

    arms = args.arms or ["deterministic", "llm", "llm_icl"]
    unknown = [a for a in arms if a not in _ARM_OPTS]
    if unknown:
        print(f"[error] unknown arm(s): {unknown}. Known: {list(_ARM_OPTS)}", file=sys.stderr)
        return 2
    if "llm_icl" in arms and not cfg.exemplar_titles():
        print("[note] no exemplar_studies configured — dropping the llm_icl arm.", file=sys.stderr)
        arms = [a for a in arms if a != "llm_icl"]

    mode = "smoke" if args.smoke else "pilot" if args.pilot else "full"
    results: list[tuple[str, object]] = []
    for label in arms:
        kw = dict(_ARM_OPTS[label])
        if label == "llm_icl":
            kw["use_exemplars"] = True
        # Per-arm rerank settings win; otherwise fall back to the global --rerank-llm flag.
        kw.setdefault("rerank_llm", args.rerank_llm)
        opts = RunOptions(
            mode=mode,
            max_records_per_query=args.max_records_per_query,
            use_cache=not args.no_cache,
            top_studies=args.top_studies,
            run_label=label,
            **kw,
        )
        meta = Orchestrator(cfg).run(opts)
        run = load_run(cfg.outputs_dir, meta.run_id)
        results.append((label, run))
        line = (f"[{label}] run {meta.run_id}: {meta.n_candidates} candidates, "
                f"{meta.n_generated_queries} generated queries")
        if meta.n_llm_judged:
            line += (f", LLM-judged {meta.n_llm_judged} "
                     f"({meta.n_llm_confirmed}+/{meta.n_llm_rejected}-)")
        print(line)
        # A rerank-enabled arm that judged nothing means the LLM stage errored and was
        # silently skipped (e.g. an unsupported param for that model) — surface it loudly.
        if kw.get("rerank_llm") and meta.n_llm_judged == 0:
            print(f"  [warn] {label}: rerank enabled but 0 candidates judged — the LLM stage "
                  f"was skipped (check the key, model id, or request params).", file=sys.stderr)

    baseline = "deterministic" if "deterministic" in arms else arms[0]
    report = compare_arms(
        results, baseline_label=baseline, top_n=args.top_n, gold=gold,
        fuzzy_title=args.fuzzy_title,
        input_usd_per_mtok=args.input_price, output_usd_per_mtok=args.output_price,
    )
    md = render_arms_markdown(report)
    out_path = cfg.outputs_dir / "reports" / f"benchmark_{results[0][1].run_id}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved benchmark to {out_path}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    qx = cfg.llm_feature_enabled("query_expansion")
    key_set = bool(os.environ.get(cfg.llm_api_key_env))
    try:
        import anthropic  # noqa: F401
        sdk = "installed"
    except ImportError:
        sdk = "missing"
    print(f"OK. config_hash={cfg.config_hash} vocab={cfg.vocabulary_version} "
          f"enabled_sources={cfg.enabled_sources()}")
    print(f"LLM query_expansion={'on' if qx else 'off'} model={cfg.llm_model_config().get('name')} "
          f"sdk={sdk} {cfg.llm_api_key_env}={'set' if key_set else 'unset'} "
          f"exemplars={len(cfg.exemplar_titles())}")
    rc = (cfg.llm.get("features", {}) or {}).get("relevance_classifier", {}) or {}
    band = cfg.relevance_rules.get("ambiguity_band", {})
    cal_path = cfg.base_dir / "config" / (rc.get("calibration", {}) or {}).get(
        "coefficients_path", "relevance_calibration.json")
    print(f"LLM relevance_rerank={'on' if rc.get('enabled') else 'off'} "
          f"model={rc.get('model') or cfg.llm_model_config().get('name')} "
          f"band=[{band.get('low')}-{rc.get('band_low_margin', 1.0)}, "
          f"{band.get('high')}+{rc.get('band_high_margin', 2.0)}) "
          f"calibration={'fitted' if cal_path.exists() else 'defaults'}")
    return 0


def _rerank_benchmark(args: argparse.Namespace) -> int:
    """Run the 5-way arm comparison and print a token-cost + wall-time summary per arm.

    Forces fresh execution (cache off) so every LLM stage — query expansion *and* the rerank —
    actually calls the API. This is a cost/latency benchmark; serving from cache would report
    0 tokens and defeat the purpose. Use `benchmark` if you want cached runs.
    """
    if not args.arms:
        args.arms = list(_RERANK_ARMS)
    if not args.no_cache:
        print("[rerank-bench] running with cache OFF so every LLM call is made from scratch "
              "(use `benchmark` for cached runs).")
        args.no_cache = True
    return _benchmark(args)


def _calibrate(args: argparse.Namespace) -> int:
    from .compare import _cand_tags
    from .llm.calibration import CalibrationModel, fit, save_model, verdict

    cfg = load_config(args.base_dir)
    run = load_run(cfg.outputs_dir, args.run_id)
    gold = load_gold(args.gold)
    gold_tags: set[str] = set().union(*gold) if gold else set()

    rows: list[tuple[float, float, float, float]] = []
    labels: list[int] = []
    n_examined = 0
    for c in run.candidates:
        det = float(c.get("relevance_score", 0.0) or 0.0)
        j = {"relevant": c.get("llm_relevant"), "is_screen": c.get("llm_is_screen")}
        v = verdict(j) if (c.get("llm_relevant") is not None or c.get("llm_is_screen") is not None) else None
        if v is not None:
            n_examined += 1
        confirm = 1.0 if v is True else 0.0
        reject = 1.0 if v is False else 0.0
        conf = c.get("llm_confidence")
        signed = float(conf) * (1.0 if v else -1.0) if (conf is not None and v is not None) else 0.0
        rows.append((det, confirm, reject, signed))
        labels.append(1 if (_cand_tags(c) & gold_tags) else 0)

    n_pos = sum(labels)
    if n_pos == 0 or n_pos == len(labels):
        print(f"Cannot fit: need both classes (got {n_pos} positives of {len(labels)}). "
              "Check that --gold overlaps this run.")
        return 1

    model = fit(rows, labels, l2=args.l2)
    out = args.out or (cfg.base_dir / "config" / "relevance_calibration.json")
    save_model(out, model, metadata={
        "run_id": args.run_id, "gold": str(args.gold), "n_candidates": len(labels),
        "n_positives": n_pos, "n_llm_examined": n_examined, "l2": args.l2,
        "fitted_at": datetime.now(timezone.utc).isoformat(),
    })
    # Training fit summary: probabilities at the band boundaries + verdict effects.
    band = cfg.relevance_rules.get("ambiguity_band", {})
    lo, hi = float(band.get("low", 5.0)), float(band.get("high", 10.0))
    print(f"Fitted on {len(labels)} candidates ({n_pos} gold-positive, {n_examined} LLM-examined).")
    print(f"  intercept={model.intercept:+.3f} w_det={model.w_det:+.3f} "
          f"w_confirm={model.w_confirm:+.3f} w_reject={model.w_reject:+.3f} "
          f"w_confidence={model.w_confidence:+.3f}")
    print(f"  P(hit | det={lo}, no LLM)={model.probability(lo,0,0,0):.3f}  "
          f"P(hit | det={hi}, no LLM)={model.probability(hi,0,0,0):.3f}")
    print(f"  P(hit | det={lo}, confirmed)={model.probability(lo,1,0,1):.3f}  "
          f"P(hit | det={hi}, rejected)={model.probability(hi,0,1,-1):.3f}")
    print(f"Wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _run(args)
    if args.command == "plan":
        return _plan(args)
    if args.command == "search-title":
        return _search_title(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "benchmark":
        return _benchmark(args)
    if args.command == "validate":
        return _validate(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "rerank-bench":
        return _rerank_benchmark(args)
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
