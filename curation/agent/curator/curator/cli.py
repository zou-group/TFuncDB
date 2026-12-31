"""`curator` command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


#: The repository's SCHEMA.md, used when `--schema` is not given. Resolves for a source
#: checkout and an editable install (`pip install -e agent/curator`) alike.
DEFAULT_SCHEMA = Path(__file__).resolve().parents[3] / "SCHEMA.md"
_SCHEMA_KW = dict(default=str(DEFAULT_SCHEMA),
                  help=f"Path to SCHEMA.md (default: the repository's, {DEFAULT_SCHEMA}).")

def _restore_table_headers(sources, run_dir: Path, payload: dict) -> list[str]:
    """Re-apply the header offsets a run declared, so a rebuild sees the same tables.

    Returns a description of each offset restored. Prefers `table_headers` in
    `curated.json`; falls back to replaying the run's `set_table_header` tool calls out
    of `logs/transcript.jsonl`, which is the only record for runs made before those
    offsets were persisted.
    """
    out: list[str] = []
    declared = payload.get("table_headers") or []
    if not declared:
        declared = _headers_from_transcript(run_dir / "logs" / "transcript.jsonl")
    # A transcript records the short name the model used ("mmc2.xlsx"), and the sources
    # live wherever the run was pointed at, not under the run directory. The declaration
    # carries an absolute `path` for every mapping it reads, so that is the index.
    by_name: dict[str, Path] = {}
    for p in _walk_paths(payload):
        by_name.setdefault(Path(p).name, Path(p))
    src_dir = run_dir / "sources"

    for item in declared:
        path, sheet, header = item.get("file"), item.get("sheet"), item.get("header")
        if not path or header in (None, "", 0, "0"):
            continue
        name = Path(path).name
        candidates = [Path(path), by_name.get(name), src_dir / name]
        target = next((c for c in candidates if c and c.exists()), None)
        if target is None and src_dir.is_dir():
            target = next((p for p in src_dir.rglob("*") if p.name == name), None)
        if target is None:
            out.append(f"{name}!{sheet} MISSING")
            continue
        try:
            sources.set_header(str(target), sheet, int(header))
            out.append(f"{target.name}!{sheet}={header}")
        except Exception as exc:                                   # noqa: BLE001
            out.append(f"{target.name}!{sheet} FAILED ({type(exc).__name__}: {exc})")
    return out


def _walk_paths(obj):
    """Every `path`-like string anywhere in the payload."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "path" and isinstance(v, str) and v:
                yield v
            else:
                yield from _walk_paths(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_paths(v)


def _headers_from_transcript(path: Path) -> list[dict]:
    """The `set_table_header` calls a run made, read back out of its transcript."""
    if not path.exists():
        return []
    found: dict[tuple, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "set_table_header" not in line:
            continue
        try:
            rec = json.loads(line)
        except Exception:                                          # noqa: BLE001
            continue
        for call in _walk_tool_calls(rec):
            if (call.get("tool") or call.get("name")) != "set_table_header":
                continue
            if call.get("is_error"):
                continue
            a = call.get("input") or call.get("arguments") or {}
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except Exception:                                  # noqa: BLE001
                    continue
            if not isinstance(a, dict) or not a.get("file"):
                continue
            # Later calls win: the model may correct an offset it first got wrong.
            found[(a.get("file"), a.get("sheet"))] = {
                "file": a.get("file"), "sheet": a.get("sheet"),
                "header": a.get("header", 1)}
    return list(found.values())


def _walk_tool_calls(obj):
    """Every tool call in a transcript record, whatever shape it is nested in.

    This package's own transcript writes `{"kind": "tool", "tool": <name>, "input": {...}}`;
    a provider-shaped log writes `{"type": "tool_use", "name": ..., "input": ...}`. Both
    are accepted because getting this wrong is silent -- the offsets simply are not found
    and the rebuild looks like it had none to restore.
    """
    if isinstance(obj, dict):
        name = obj.get("tool") or obj.get("name")
        if name and ("input" in obj or "arguments" in obj):
            yield obj
        for v in obj.values():
            yield from _walk_tool_calls(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_tool_calls(v)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _exit_code(built: dict, *, ok: bool, n_screens: int = 1) -> int:
    """The exit code of a run or a rebuild, with the reason on stderr.

        0  finished, and what was declared was built and passed the provenance check
        1  the run stopped without finishing, or finished without building a database
        2  a declared column mapping could not be executed against the sources
        4  built, but the provenance check failed: some effect values are not in the
           source row they were mapped from, or the check itself could not run

    A pipeline that shells out to this reads the exit code, not the JSON. Returning 0
    for a run that could not execute a mapping it was told to execute is how 166,432
    empty effect rows got shipped under a green tick; returning 0 for a run that built
    nothing, or whose values could not be traced to their rows, is the same mistake.
    Primary-key collisions and unresolved identifiers do not change the code (they are
    routinely a property of the source: two labels that annotation merged into one
    gene), but they are counted on stderr so that a 0 is never read as "nothing to look
    at".
    """
    built = built if isinstance(built, dict) else {}

    def say(headline: str, detail: str = "") -> None:
        print("\n" + "=" * 72, file=sys.stderr)
        if detail:
            print(detail, file=sys.stderr)
            print("=" * 72, file=sys.stderr)
        print(headline, file=sys.stderr)

    if built.get("status") == "incomplete":
        say(f"BUILD INCOMPLETE — {len(built.get('unresolved_mappings', []))} unresolved "
            f"mapping(s), {built.get('affected_rows_total', 0):,} affected rows.",
            built.get("error", "unresolved mappings"))
        return 2
    if not ok:
        return 1
    if not built:
        if n_screens == 0:
            return 0                      # a study with no screen in scope: nothing to build
        say(f"NO DATABASE — the run finished with {n_screens} declared screen(s) but "
            f"`build_database` never produced a database.")
        return 1
    check = built.get("provenance_check") or {}
    if check.get("error") or check.get("mismatched"):
        say("PROVENANCE CHECK FAILED — "
            + (f"the check could not run: {check['error']}" if check.get("error") else
               f"{check['mismatched']:,} of {check.get('checked', 0):,} effect values are "
               f"not in the source row they were mapped from."))
        return 4
    notes = [f"{built[k]:,} {label}" for k, label in (
        ("primary_key_violations", "effect row(s) share a (screen, target, readout) key"),
        ("non_ensembl_target_ids", "target id(s) are not Ensembl identifiers"),
        ("effect_rows_unresolved_target", "effect row(s) have no resolved target id"))
        if built.get(k)]
    if notes:
        print("finished with warnings: " + "; ".join(notes) + " (see `problems` in run.json)",
              file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="curator", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Curate one study end to end.")
    r.add_argument("--sources", required=True, help="Directory of supplementary tables.")
    r.add_argument("--manuscript", required=True, help="Manuscript .md / .txt / .pdf.")
    r.add_argument("--schema", **_SCHEMA_KW)
    r.add_argument("--out", required=True, help="Output directory.")
    r.add_argument("--table-budget", type=int, default=8_000,
                   help="Token budget above which a table is described (complete "
                        "structure + query_table) rather than sent verbatim to the "
                        "orchestrator (default 8000; v1 used 600000).")
    r.add_argument("--no-batch-extract", action="store_true",
                   help="v1 behaviour: one extraction call per (unit x block).")
    r.add_argument("--extract-effort", default="medium",
                   choices=["low", "medium", "high", "xhigh", "max"])
    r.add_argument("--cache-ttl", default="1h", choices=["1h", "5m"],
                   help="Prompt-cache TTL for the orchestrator (default 1h).")
    r.add_argument("--no-mask", action="store_true",
                   help="Do not clear stale tool results from the orchestrator context.")
    r.add_argument("--v3", action="store_true",
                   help="v3: orchestrator declares structure + effect mappings from a "
                        "manuscript inventory; a cheap model fills metadata.")
    r.add_argument("--metadata-model", default="",
                   help="v3 metadata / inventory model. Default: the backend's own model on "
                        "the OpenAI backend (gpt-5.5), claude-sonnet-5-5 on the Anthropic "
                        "backend.")
    r.add_argument("--cheatsheet", "--playbook", dest="cheatsheet", default="",
                   help="Path to a curation cheatsheet (lessons from expert feedback on "
                        "earlier studies) given to the orchestrator and extractors. "
                        "--playbook is the earlier name of this option.")
    r.add_argument("--subagent-table-budget", type=int, default=25_000,
                   help="Token budget for the table view carried in every sub-agent's "
                        "cached prefix (default 25000). Far below --table-budget on "
                        "purpose: this text is re-read on every sub-agent call.")
    r.add_argument("--effort", default="high",
                   choices=["low", "medium", "high", "xhigh", "max"],
                   help="Orchestrator effort (default high).")
    r.add_argument("--quiet", action="store_true", help="Suppress the live trace.")
    r.add_argument("--brief", default="",
                   help="Path to an orchestrator brief (markdown) replacing the "
                        "built-in one. HTML comments in the file are stripped, so a "
                        "brief can carry maintainer notes the model never sees.")
    r.add_argument("--scope", default="functional", choices=["functional", "pooled"],
                   help="Which experiments are in scope. 'functional' (default): pooled and "
                        "arrayed functional screens with at least 10 targets, as in SCHEMA.md. "
                        "'pooled': pooled screens only, the scope the benchmark reference was "
                        "curated with (use it with prompts/brief_v16.md).")
    r.add_argument("--backend", default="openai", choices=["anthropic", "openai"],
                   help="Which provider runs the orchestrator and sub-agents. 'openai' "
                        "(default) runs gpt-5.5 through curator/llm_openai.py and needs "
                        "OPENAI_API_KEY; 'anthropic' runs claude-opus-4-8 and needs "
                        "ANTHROPIC_API_KEY. See the llm_openai.py docstring for the three "
                        "behaviours that differ between them (adaptive thinking, exact "
                        "token counting, refusal detection).")
    r.add_argument("--audit", action="store_true",
                   help="Write a complete audit trail beside the transcript: the exact "
                        "prompt and reply of every call, every tool call's full "
                        "arguments and result, per-call usage, cost and latency. Large "
                        "texts are content-addressed under logs/audit/.")
    r.add_argument("--notes", default="",
                   help="Curator notes for this study: literal text, or a path to a "
                        "file holding it. Goes to the orchestrator and to the "
                        "target-resolution sub-agent as stated guidance about THIS "
                        "study's sources — how a label is spelled, which sheet is "
                        "which. It does not override SCHEMA.md and is not a curated "
                        "value; it is recorded verbatim in run.json.")

    e = sub.add_parser("evaluate", help="Score a run against a curated ground truth.")
    e.add_argument("--truth", required=True,
                   help="Reference CSV/TSV, one row per readout record (screen x readout).")
    e.add_argument("--run", required=True, help="Run output directory.")
    e.add_argument("--schema", **_SCHEMA_KW)
    e.add_argument("--no-judge", action="store_true",
                   help="Skip the LLM judge; report strict matching only.")

    b = sub.add_parser("rebuild", help="Rebuild the database from a run's curated.json, "
                                       "without calling the model again.")
    b.add_argument("--run", required=True)
    b.add_argument("--schema", **_SCHEMA_KW)

    s = sub.add_parser("schema", help="Show how SCHEMA.md parses.")
    s.add_argument("--schema", **_SCHEMA_KW)

    args = p.parse_args(argv)

    from . import schema as schema_mod

    if args.command == "schema":
        sc = schema_mod.load(args.schema)
        _print({"version": sc.version,
                "blocks": {n: {"must": b.must, "may": b.may}
                           for n, b in sc.blocks.items()},
                "governing": list(sc.governing)})
        return 0

    if args.command == "run":
        from . import brain
        from .llm import LLM

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        sc = schema_mod.load(args.schema)

        def trace(rec):
            kind = rec.get("kind")
            if kind == "tool":
                flag = "!!" if rec.get("is_error") else "->"
                print(f"  {flag} {rec['tool']}({', '.join(f'{k}={v}' for k, v in list(rec.get('input', {}).items())[:3])})"
                      f"  [{rec.get('result_chars', 0):,} chars]", file=sys.stderr, flush=True)
            elif kind == "structured":
                print(f"  .. {rec['stage']}  ({rec.get('seconds')}s, "
                      f"${rec.get('usage', {}).get('usd')})", file=sys.stderr, flush=True)
            elif kind == "turn" and rec.get("text"):
                print(f"  ** {rec['text'][:300]}", file=sys.stderr, flush=True)
            elif kind == "error":
                print(f"  XX {rec.get('error')}", file=sys.stderr, flush=True)

        # `--notes` takes the text or a file holding it. A path is read here rather than
        # by the caller so that a note long enough to be worth writing down does not have
        # to survive a shell quoting round trip.
        notes = args.notes or ""
        if notes:
            candidate = Path(notes)
            if len(notes) < 4096 and "\n" not in notes and candidate.is_file():
                notes = candidate.read_text(encoding="utf-8")

        if getattr(args, "backend", "openai") == "openai":
            from . import llm_openai
            llm = llm_openai.LLMOpenAI(out / "logs", on_event=None if args.quiet else trace,
                                       audit=getattr(args, "audit", False))
            metadata_model = args.metadata_model or llm_openai.MODEL
        else:
            llm = LLM(out / "logs", on_event=None if args.quiet else trace,
                      audit=getattr(args, "audit", False))
            metadata_model = args.metadata_model or "claude-sonnet-5-5"
        #: A provider 4xx inside a tool aborts the run. Writing a `run.json` that records the
        #: abort, and exiting non-zero, is what stops a driver from treating a run that
        #: produced nothing as a completed study.
        from .llm import FatalProviderError
        try:
            result = brain.run(llm, sc, sources_dir=args.sources, manuscript=args.manuscript,
                               out_dir=out, table_budget=args.table_budget,
                               subagent_table_budget=args.subagent_table_budget,
                               effort=args.effort, notes=notes,
                               batch_extract=not args.no_batch_extract,
                               extract_effort=args.extract_effort,
                               playbook=(Path(args.cheatsheet).read_text(encoding="utf-8")
                                     if args.cheatsheet else ""),
                               cache_ttl=None if args.cache_ttl == "5m" else args.cache_ttl,
                               mask={"keep_last_turns": 10**6} if args.no_mask else None,
                               v3=args.v3, metadata_model=metadata_model,
                               brief=(brain.load_brief(args.brief) if args.brief else None),
                               scope=args.scope)
        except FatalProviderError as exc:
            result = {"stop": "provider_error", "error": str(exc), "n_screens": 0,
                      "exit_code": 3, "usage": llm.usage.summary()}
            (out / "run.json").write_text(json.dumps(result, indent=2, default=str),
                                          encoding="utf-8")
            print(f"ABORTED: {exc}", file=sys.stderr)
            return 3
        # Only `finished` is success: the `finish` tool is what checks that every
        # mandatory gap and every in-scope item is accounted for. A model that simply
        # stops talking (`end_turn`) has not passed that gate.
        code = _exit_code(result.get("database") or {}, ok=result.get("stop") == "finished",
                          n_screens=int(result.get("n_screens") or 0))
        if result.get("stop") != "finished":
            print(f"RUN DID NOT FINISH — stop reason: {result.get('stop')}"
                  + (f" ({result.get('error')})" if result.get("error") else ""),
                  file=sys.stderr)
        result["exit_code"] = code        # the record says what the process reported
        (out / "run.json").write_text(json.dumps(result, indent=2, default=str),
                                      encoding="utf-8")
        _print(result)
        return code

    if args.command == "rebuild":
        from . import db, sources
        sc = schema_mod.load(args.schema)
        run_dir = Path(args.run)
        payload = json.loads((run_dir / "curated.json").read_text(encoding="utf-8"))
        rp = run_dir / "resolutions.json"
        resolutions = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

        # Header offsets have to be restored before anything reads a table. The
        # `set_table_header` registry lives in memory, so a rebuild starts with none of
        # it, reads every sheet at offset 0, and the declared column names are not
        # there -- silently, as a screen with no effect rows. Raynor 2024 lost 4,767
        # rows to exactly this, its `Gene` column replaced by the sheet's title row.
        #
        # Two sources, in order: the offsets recorded in `curated.json` by runs made
        # after this was persisted, and otherwise the `set_table_header` calls in the
        # run's own transcript, which is what makes already-finished runs rebuildable.
        restored = _restore_table_headers(sources, run_dir, payload)
        if restored:
            print(f"restored {len(restored)} table header offset(s): "
                  f"{', '.join(restored)}", file=sys.stderr)

        built = db.build(schema=sc, declaration=payload["declaration"],
                         curated=payload["curated"], resolutions=resolutions,
                         out_dir=run_dir)
        _print(built)
        return _exit_code(built, ok=True)

    if args.command == "evaluate":
        from . import evaluate
        sc = schema_mod.load(args.schema)
        result = evaluate.run(schema=sc, truth_path=args.truth, run_dir=args.run,
                              use_judge=not args.no_judge)
        _print(result["summary"])
        print(f"\nfull report: {result['report_path']}", file=sys.stderr)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
