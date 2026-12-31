"""Command-line interface for the retrieval agent.

Subcommands: ``retrieve`` (full pipeline), ``inventory`` (resolve+enumerate, no fetch),
``fetch`` (fetch outstanding artifacts from a saved inventory), ``convert-pdf`` (Docling on a
local PDF), and ``validate`` (config check). The MVP fully supports retrieve, convert-pdf, and
validate.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import shutil
import sys
from pathlib import Path

from .cache import Cache
from .config import ConfigError, default_base_dir, load_config
from .logging_utils import JsonlLogger
from .models import FetchedFile, StudyInventory
from .orchestrator import Orchestrator, RunOptions, make_request
from .fetch import Fetcher
from .text_extraction import DoclingConverter
from .adapters.base import HttpClient


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-dir", type=Path, default=default_base_dir(),
                        help="Package root containing config/ and outputs/ (default: inferred).")


def _add_seed_flags(parser: argparse.ArgumentParser) -> None:
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--doi")
    g.add_argument("--pmid")
    g.add_argument("--pmcid")
    g.add_argument("--title")
    g.add_argument("--study-json", type=Path, help="A discovery handoff record (JSON).")
    parser.add_argument("--smoke", action="store_true",
                        help="Use the smoke seed from config/test_seeds.yaml.")
    parser.add_argument("--no-cache", action="store_true", help="Disable the response cache.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retrieval-agent", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ret = sub.add_parser("retrieve", help="Run the full retrieval pipeline for one study.")
    _add_common(ret)
    _add_seed_flags(ret)
    ret.add_argument("--no-fetch", action="store_true", help="Resolve + enumerate only.")
    ret.add_argument("--no-convert-pdf", action="store_true", help="Skip Docling conversion.")
    ret.add_argument("--no-ensure-docling", action="store_true",
                     help="Do not auto-install Docling if it is missing.")
    ret.add_argument("--no-unpack", action="store_true", help="Do not unpack archive bundles.")
    ret.add_argument("--max-fetch-files", type=int, help="Cap the number of files downloaded.")

    inv = sub.add_parser("inventory", help="Resolve + enumerate + assess, without fetching.")
    _add_common(inv)
    _add_seed_flags(inv)

    fet = sub.add_parser("fetch", help="Fetch outstanding artifacts from a saved inventory JSON.")
    _add_common(fet)
    fet.add_argument("--inventory", type=Path, required=True, help="Path to inventory/{study_id}.json.")
    fet.add_argument("--no-cache", action="store_true")
    fet.add_argument("--max-fetch-files", type=int)

    cvt = sub.add_parser("convert-pdf", help="Convert a local PDF with Docling.")
    _add_common(cvt)
    cvt.add_argument("--input", type=Path, required=True, help="Path to a PDF file.")
    cvt.add_argument("--out-dir", type=Path, help="Output directory (default: next to the PDF).")
    cvt.add_argument("--no-ensure-docling", action="store_true",
                     help="Do not auto-install Docling if it is missing.")

    val = sub.add_parser("validate", help="Validate configuration and print the config hash.")
    _add_common(val)

    return parser


def _build_request(args: argparse.Namespace, cfg):
    if getattr(args, "smoke", False):
        seed = cfg.test_seeds.get("smoke", {}).get("seed", {})
        stype, svalue = seed.get("type"), seed.get("value")
        if not stype or not svalue:
            raise ConfigError("smoke seed missing 'type'/'value' in test_seeds.yaml")
        return make_request(stype, str(svalue))
    if args.doi:
        return make_request("doi", args.doi)
    if args.pmid:
        return make_request("pmid", args.pmid)
    if args.pmcid:
        return make_request("pmcid", args.pmcid)
    if args.title:
        return make_request("title", args.title)
    if args.study_json:
        data = json.loads(Path(args.study_json).read_text(encoding="utf-8"))
        value = data.get("doi") or data.get("pmcid") or data.get("pmid") or data.get("title") or "unknown"
        return make_request("study_json", str(value), upstream=data)
    raise SystemExit("provide a seed: --doi/--pmid/--pmcid/--title/--study-json or --smoke")


def _ensure_llm_key(cfg) -> None:
    """When the LLM layer is enabled but no key is in the environment, prompt for it (hidden).

    The key is held in this process's environment for the run only — never written to disk or
    shell history. Non-interactive (no TTY, e.g. a batch job) or an empty entry leaves the key
    unset, so the LLM stages simply skip and the deterministic pipeline runs unchanged.
    """
    llm = (cfg.extraction.get("assets", {}) or {}).get("llm", {}) or {}
    if not llm.get("enabled", False):
        return
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    if not sys.stdin.isatty():
        print("[llm] enabled but ANTHROPIC_API_KEY is unset and this is not an interactive "
              "terminal — LLM stages will be skipped.", file=sys.stderr)
        return
    try:
        key = getpass.getpass(
            "Anthropic API key for LLM asset stages (hidden; used for this run only, "
            "press Enter to skip): ").strip()
    except (EOFError, KeyboardInterrupt):
        key = ""
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
    else:
        print("[llm] no key entered — LLM stages will be skipped for this run.", file=sys.stderr)


def _retrieve(args: argparse.Namespace, *, fetch: bool) -> int:
    cfg = load_config(args.base_dir)
    _ensure_llm_key(cfg)
    request = _build_request(args, cfg)
    opts = RunOptions(
        mode="smoke" if getattr(args, "smoke", False) else "full",
        fetch=fetch and not getattr(args, "no_fetch", False),
        convert_pdf=not getattr(args, "no_convert_pdf", False),
        unpack_archives=not getattr(args, "no_unpack", False),
        use_cache=not args.no_cache,
        max_fetch_files=getattr(args, "max_fetch_files", None),
        ensure_docling=not getattr(args, "no_ensure_docling", False),
    )
    # Docling is REQUIRED by default (config pdf.require: true): if this run would convert PDFs but
    # Docling can't be made available, abort loudly instead of silently recording "skipped".
    if opts.convert_pdf and (cfg.extraction.get("pdf", {}) or {}).get("require", False):
        conv = DoclingConverter()
        if not conv.available and opts.ensure_docling:
            print("[preflight] Docling required but not installed — installing (may take a few "
                  "minutes)...", file=sys.stderr)
            conv.ensure_available(auto_install=True)
        if not conv.available:
            print("[preflight] Docling is REQUIRED (config pdf.require: true) but unavailable. "
                  "Install it (`pip install docling`) or pass --no-convert-pdf to run without "
                  "structured-text conversion.", file=sys.stderr)
            return 3
    inv = Orchestrator(cfg).run(request, opts)
    sid = inv.study.study_id
    # The asset manifest is the source of truth for what was retrieved: it includes asset-layer
    # fetches (LLM planner recoveries, Zenodo expansion) that the legacy artifact-loop counters
    # below do NOT. Surface it first so the console can't imply a good run "fetched 0".
    man_path = cfg.outputs_dir / "manifests" / (sid + ".json")
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        assets = man.get("assets", [])
        n_val = sum(1 for a in assets if a.get("local_path") and a.get("validated"))
        print(f"Study {sid}: status={man.get('status')} — "
              f"{n_val} fetched+validated of {len(assets)} assets, {len(man.get('gaps', []))} gaps "
              f"(asset layer, source of truth).")
        print(f"  manifest:  {man_path}")
    print(f"  legacy artifact loop: {len(inv.artifacts)} artifacts, "
          f"{inv.run.n_fetched} fetched, {inv.run.n_converted} converted.")
    print(f"  inventory: {cfg.outputs_dir / 'inventory' / (sid + '.json')}")
    print(f"  report:    {cfg.outputs_dir / 'reports' / (sid + '.md')}")
    return 0


def _fetch(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    inv = StudyInventory.model_validate_json(Path(args.inventory).read_text(encoding="utf-8"))
    out = cfg.outputs_dir
    (out / "logs").mkdir(parents=True, exist_ok=True)
    events = JsonlLogger(out / "logs" / f"fetch_{inv.study.study_id}.jsonl")
    http = HttpClient(cfg, Cache(out / "cache", enabled=not args.no_cache), events)
    fetcher = Fetcher(http, events, out / "raw")

    done = {f.artifact_id for f in inv.files if f.fetch_status == "fetched"}
    new_files: list[FetchedFile] = []
    n = 0
    for art in inv.artifacts:
        if not art.fetchable or art.artifact_id in done:
            continue
        if args.max_fetch_files is not None and n >= args.max_fetch_files:
            break
        f = fetcher.fetch(art, inv.study.study_id)
        if f is not None:
            new_files.append(f)
            n += int(f.fetch_status == "fetched")
    inv.files.extend(new_files)
    _write = out / "inventory" / f"{inv.study.study_id}.json"
    _write.write_text(json.dumps(inv.model_dump(), default=str, indent=2), encoding="utf-8")
    print(f"Fetched {n} new file(s) for {inv.study.study_id}; updated {_write}")
    return 0


def _convert_pdf(args: argparse.Namespace) -> int:
    pdf = Path(args.input)
    if not pdf.exists():
        print(f"[error] no such file: {pdf}", file=sys.stderr)
        return 2
    out_dir = args.out_dir or pdf.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    md_out = out_dir / f"{pdf.stem}.md"
    json_out = out_dir / f"{pdf.stem}.docling.json"
    converter = DoclingConverter()
    if not converter.available and not args.no_ensure_docling:
        print("Docling not found; installing (this can take a few minutes)...", file=sys.stderr)
        converter.ensure_available(auto_install=True)
    st = converter.convert(pdf, md_out, json_out, artifact_id=pdf.stem)
    if st.status == "converted":
        print(f"Converted {pdf.name} (docling {st.docling_version}, {st.n_chars} chars)")
        print(f"  markdown: {md_out}\n  docling json: {json_out}")
        return 0
    print(f"[{st.status}] {pdf.name}: {st.failure_reason}", file=sys.stderr)
    return 1 if st.status == "failed" else 0


def _validate(args: argparse.Namespace) -> int:
    cfg = load_config(args.base_dir)
    print(f"OK. config_hash={cfg.config_hash} enabled_sources={cfg.enabled_sources()}")
    converter = DoclingConverter()
    print(f"docling available: {converter.available}")
    _report_paperclip(cfg)
    _report_llm(cfg)
    return 0


def _report_paperclip(cfg) -> None:
    """Report paperclip source readiness for default retrieval runs."""
    opts = ((cfg.extraction.get("assets", {}) or {}).get("paperclip", {}) or {})
    enabled = bool(opts.get("enabled", False))
    binary = opts.get("binary", "paperclip")
    path = shutil.which(binary)
    print(f"paperclip: enabled={enabled} binary={binary} on_path={bool(path)}"
          + (f" path={path}" if path else ""))


def _report_llm(cfg) -> None:
    """Report LLM-resolver readiness: SDK, API key, enabled stages, model, and budget limits."""
    from .assets.llm import LLMClient
    r = LLMClient(cfg).readiness()
    b = r["budgets"]
    print(
        f"llm: enabled={r['enabled']} sdk_installed={r['sdk_installed']} "
        f"api_key_present={r['api_key_present']} ready={r['enabled'] and r['sdk_installed'] and r['api_key_present']}")
    print(f"  model={r['model']} effort={r['effort']} stages={r['stages']} "
          f"allow_type_override={r['allow_type_override']}")
    print(f"  budgets: calls_run={b['max_calls_per_run']} calls_study={b['max_calls_per_study']} "
          f"in_tok={b['max_input_tokens_per_run']} out_tok={b['max_output_tokens_per_run']} "
          f"usd={b['max_usd_per_run']}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "retrieve":
        return _retrieve(args, fetch=True)
    if args.command == "inventory":
        return _retrieve(args, fetch=False)
    if args.command == "fetch":
        return _fetch(args)
    if args.command == "convert-pdf":
        return _convert_pdf(args)
    if args.command == "validate":
        return _validate(args)
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
