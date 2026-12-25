#!/usr/bin/env python3
"""Run the two general-purpose baselines of the published comparison.

    python benchmark/baselines/run_baselines.py claude_matched,gpt belk,roth
    python benchmark/baselines/run_baselines.py claude_matched            # the 10 published studies

Arms
  claude_matched   claude-opus-4-8 in a plain tool loop (Anthropic Messages API)
  gpt              gpt-5.5 in the same tool loop (OpenAI Responses API)
Both get the same six tools (bash, read, write, edit, glob, grep) plus `delegate` for fan-out,
the same prompt (prompt_generalist_fanout.md: read the whole manuscript and every row of every
sheet), the same staged inputs, the same step and wall-clock caps, and prompt caching enabled.
Each condition is an environment variable you can override:

    CURATOR_GENERALIST_PROMPT=prompt_generalist_fanout.md
    CURATOR_DELEGATE=1   CURATOR_MAX_SUBAGENTS=8   CURATOR_SUB_MAX_STEPS=24

Blinding. An arm works in its own folder under $BENCH_WORK/blind/<arm>/<study>/k<K>/ holding only
the staged inputs, with repository paths stripped from its environment; its transcript is audited
for references to the repository or the reference, and a hit discards the run. Set BENCH_WORK to
a directory OUTSIDE the repository first (the default is benchmark/runs, inside it), or an arm
could reach the reference by walking up from its workspace.

Output is the flat contract of ../scoring/OUTPUT_FORMAT.md in <workspace>/out/. Score it with

    python benchmark/scoring/score_run.py --run <workspace>/out --study <study> --out <dir> \
        --scorer v4 --judge --judge-models claude-sonnet-5-5

Caching. Both arms cache: the Anthropic arm rolls cache breakpoints over the message history and
pins one on the last tool definition, and the OpenAI arm references its prefix server-side with
`previous_response_id`. This is also how the Curator runs, so the three arms of the comparison
are priced alike. The published runs of 2026-10-15 instead ran these two arms with caching
disabled while the Curator kept its own, which made them look dearer than they need be; that
condition and its code are gone, and ../published/figure2_per_study.json keeps its cost under
`billed` and `nocache` so the published figure stays reproducible.

Cost. With caching enabled these arms cost about $2.8 per study for claude_matched and $1.2 for
gpt, against $8.4 and $1.6 billed without it; both cached about 89% of their input tokens.
Per-study costs, token counts and cache shares: ../published/matched_cache_rerun.json. The price
tables inside predict_gpt.py and predict_claude_matched.py are placeholders: take token counts
from the run and price them yourself. The published per-study scores are in
../published/figure2_per_study.json.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scoring"))

# The conditions of the published runs. Set before the arm modules are imported: they read these
# at import time.
for _k, _v in (("CURATOR_GENERALIST_PROMPT", "prompt_generalist_fanout.md"),
               ("CURATOR_DELEGATE", "1"), ("CURATOR_MAX_SUBAGENTS", "8"),
               ("CURATOR_SUB_MAX_STEPS", "24")):
    os.environ.setdefault(_k, _v)

import common as C  # noqa: E402

ARMS = {
    "claude_matched": {"kind": "generalist", "tool": "matched-scaffold", "backend": "messages",
                       "model": "claude-opus-4-8", "wall_s_cap": 3600},
    "gpt": {"kind": "generalist", "tool": "gpt-agent", "backend": "responses",
            "model": "gpt-5.5", "wall_s_cap": 3600},
}
PUBLISHED = ["belk", "blaeschke", "carnevale", "freimer", "garcia",
             "henriksson", "legut", "roth", "schmidt", "shifrut"]
K = 8   # run index of the published baselines; only names the workspace


def work(job):
    arm, study, cfg = job
    try:
        if arm == "claude_matched":
            from predict_claude_matched import predict_claude_matched as run
        else:
            from predict_gpt import predict_gpt as run
        rep = run(study, K, cfg, trace=False)
        return {"arm": arm, "study": study, "audit": rep.get("audit"), "usd": rep.get("usd"),
                "wall_s": rep.get("wall_s"), "n_screens": rep.get("n_screens"),
                "out": str(rep.get("out_dir")), "error": rep.get("error")}
    except Exception as exc:                                        # noqa: BLE001
        return {"arm": arm, "study": study, "error": f"{type(exc).__name__}: {exc}"[:300]}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    arms = sys.argv[1].split(",")
    studies = sys.argv[2].split(",") if len(sys.argv) > 2 else PUBLISHED
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        print(f"unknown arm: {', '.join(unknown)} (choose from: {', '.join(ARMS)})", file=sys.stderr)
        return 2
    cfg = C.load_config()
    cfg["arms"] = ARMS
    missing = [s for s in studies if s not in cfg["studies"]]
    if missing:
        print(f"unknown study: {', '.join(missing)}", file=sys.stderr)
        return 2
    if C.REPO in C.WORK.resolve().parents or C.WORK.resolve() == C.REPO:
        print(f"warning: BENCH_WORK ({C.WORK}) is inside the repository; set it to a directory "
              f"outside {C.REPO} to run a blinded arm", file=sys.stderr)
    jobs = [(a, s, cfg) for s in studies for a in arms]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r in pool.map(work, jobs):
            print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
