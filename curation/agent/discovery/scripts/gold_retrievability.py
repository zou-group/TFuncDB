#!/usr/bin/env python3
"""Diagnose WHY gold papers are (not) found — separating retrieval from matching failures.

For each gold study it answers two questions:
  1. in_pool?       — did a given discovery run's candidate pool already contain it?
  2. retrievable?   — does a *direct title search* against the sources return it at all?

That classifies every gold paper as one of:
  * found_in_pool          — the discovery run already has it (good).
  * retrievable_but_missed — a direct search finds it, but the run's queries/cap did not
                             (fixable: raise --max-records-per-query or broaden query vocab).
  * not_retrievable        — even a direct title search fails (source/index gap or title drift).

Usage (needs network; run on a node):
    PYTHONPATH=src python scripts/gold_retrievability.py gold_balanced.json \
        --run-id 20260622T162614Z_llm_icl --max-records 30
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from discovery_agent.compare import _cand_tags, id_tags, load_run, title_tag
from discovery_agent.config import default_base_dir, load_config
from discovery_agent.orchestrator import search_title


def study_tags(s: dict) -> set[str]:
    tags = id_tags(s.get("doi"), s.get("pmid"), s.get("pmcid"))
    tt = title_tag(s.get("title"))
    if tt:
        tags.add(tt)
    return tags


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gold", type=Path, help="Gold JSON (list of {title,doi,pmid,...}).")
    ap.add_argument("--base-dir", type=Path, default=default_base_dir())
    ap.add_argument("--run-id", default=None, help="Run to check pool membership against.")
    ap.add_argument("--sources", default="pubmed,europe_pmc,openalex")
    ap.add_argument("--max-records", type=int, default=30, help="Records per source per probe.")
    a = ap.parse_args(argv)

    cfg = load_config(a.base_dir)
    gold = json.loads(a.gold.read_text(encoding="utf-8"))
    sources = [s.strip() for s in a.sources.split(",") if s.strip()]

    pool_index: set[str] = set()
    if a.run_id:
        run = load_run(cfg.outputs_dir, a.run_id)
        for c in run.candidates:
            pool_index |= _cand_tags(c)

    rows, classes = [], Counter()
    for s in gold:
        tags = study_tags(s)
        in_pool = bool(a.run_id and (tags & pool_index))
        try:
            recs = search_title(cfg, s["title"], sources=sources, max_records=a.max_records)
        except Exception as exc:  # noqa: BLE001
            recs, err = [], str(exc)
        else:
            err = ""
        ret_tags: set[str] = set()
        for r in recs:
            ret_tags |= _cand_tags(r.model_dump())
        retrievable = bool(tags & ret_tags)

        cls = ("found_in_pool" if in_pool else
               "retrievable_but_missed" if retrievable else
               "not_retrievable")
        classes[cls] += 1
        rows.append((cls, s.get("title", "")[:70], err))

    print(f"Gold studies: {len(gold)}" + (f"  (vs run {a.run_id})" if a.run_id else ""))
    for k in ("found_in_pool", "retrievable_but_missed", "not_retrievable"):
        print(f"  {k:24s} {classes.get(k, 0)}")
    print("\nPer-study:")
    for cls, title, err in rows:
        print(f"  [{cls:22s}] {title}" + (f"  !{err}" if err else ""))

    out = cfg.outputs_dir / "reports" / "gold_retrievability.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Gold retrievability diagnostic ({len(gold)} studies)", ""]
    for k in ("found_in_pool", "retrievable_but_missed", "not_retrievable"):
        lines.append(f"- {k}: **{classes.get(k, 0)}**")
    lines.append("")
    for cls, title, _ in rows:
        lines.append(f"- `{cls}` — {title}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
