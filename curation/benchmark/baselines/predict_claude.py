"""Arm B — headless Claude Code as a general-purpose agent.

Same base model as curator (arm A), so `curator - claude` isolates the harness/domain
engineering rather than the model. The arm receives the study ONLY through
`common.stage_inputs`: a blinded workspace outside both repos holding `sources/`,
`manuscript.md`, `SCHEMA.md`, `OUTPUT_FORMAT.md` and an empty `out/`.

Blinding is enforced three ways:
  1. cwd is the workspace, which is outside both repos, so no project memory or project
     settings of ours can load;
  2. a per-run `--settings` file that SCOPES the file tools (Read/Write/Edit/Glob/Grep) to the
     workspace and DENIES both repos — scoping is what actually blocks repo reads, because a
     bare `Read` allow leaks past a deny;
  3. a transcript audit (`common.audit_run`) that DISCARDS any run touching the repos, the
     example studies or the ground truth.

The tool surface is deliberately bash + file tools only — no WebFetch/WebSearch — so it matches
the `responses` backend of arm C and the comparison isolates the agent, not internet access.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # benchmark/baselines
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scoring"))        # common, the shared scorer modules

import common as C  # noqa: E402

EXP = HERE                                              # prompts live beside this file
CLAUDE = shutil.which("claude") or "claude"

#: The repository (and any sibling checkout of it), which the arm must never read.
REPO_GLOB = f"{C.REPO}*/**"


# --------------------------------------------------------------------------------------
# workspace
# --------------------------------------------------------------------------------------
def control_dir(arm: str, study: str, k: int) -> Path:
    """Run-control files (settings, command line) live OUTSIDE the workspace.

    They must: the settings file's deny globs literally spell out the repo paths, so an agent
    that reads its own settings pulls a forbidden token into the transcript and the audit
    (correctly) discards the run. Observed on the first freimer smoke test. Keeping control
    files out of the workspace removes the false positive without weakening the audit.
    """
    d = C.WORK / "control" / arm / study / f"k{k}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _setup_workspace(study: str, k: int, cfg: dict) -> Path:
    ws = C.BLIND / "claude" / study / f"k{k}"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    C.stage_inputs(study, cfg, ws)
    return ws


def _render_settings(ws: Path, ctl: Path) -> Path:
    """Per-run permissions.

    The deny list names both repos, the run outputs of this experiment, and any shell command
    mentioning the repo / example studies / ground truth. The allow list scopes every file tool
    to the workspace: an unscoped `Read` allow is what leaked past the deny in an earlier
    version of this design, so file tools are NEVER allowed unqualified.
    """
    w = str(ws)
    settings = {
        "permissions": {
            "deny": [
                f"Read({REPO_GLOB})", f"Write({REPO_GLOB})", f"Edit({REPO_GLOB})",
                f"Glob({REPO_GLOB})", f"Grep({REPO_GLOB})",
                f"Read({C.RUNS}/**)", f"Glob({C.RUNS}/**)", f"Grep({C.RUNS}/**)",
                "Bash(*groundtruth*)",
                "Bash(*example_studies*)",
                "Bash(*immune_screen_standardization*)",
                "WebFetch", "WebSearch",
            ],
            "allow": [
                f"Read({w}/**)", f"Write({w}/**)", f"Edit({w}/**)",
                f"Glob({w}/**)", f"Grep({w}/**)",
                "Bash",
            ],
        },
        "enableAllProjectMcpServers": False,
    }
    p = ctl / "settings.json"
    p.write_text(json.dumps(settings, indent=2))
    return p


def _tool_uses(ev) -> list:
    msg = ev.get("message") if isinstance(ev, dict) else None
    content = msg.get("content") if isinstance(msg, dict) else None
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"] \
        if isinstance(content, list) else []


# --------------------------------------------------------------------------------------
# output accounting  (shared shape with predict_gpt)
# --------------------------------------------------------------------------------------
def count_rows(path: Path) -> int:
    """Data-row count of a CSV, 0 if it is missing or unreadable."""
    if not path.exists():
        return 0
    try:
        import pandas as pd
        return int(len(pd.read_csv(path, dtype=str, on_bad_lines="skip")))
    except Exception:  # noqa: BLE001  — malformed CSV still tells us something
        try:
            n = sum(1 for _ in path.open("r", errors="replace"))
            return max(0, n - 1)
        except Exception:  # noqa: BLE001
            return 0


def report(arm: str, study: str, k: int, model, ws: Path, *, audit: str, leak_hits: list,
           usd, wall_s, turns, error, result_text: str) -> dict:
    """The return contract, identical for arms B and C."""
    out = Path(ws) / "out"
    screens, effects = out / "screens.csv", out / "effects.csv"
    return {
        "arm": arm, "study": study, "k": k, "model": model,
        "ws": str(ws), "out_dir": str(out),
        "audit": audit, "leak_hits": leak_hits,
        "usd": usd, "wall_s": wall_s, "turns": turns,
        "screens_csv_exists": screens.exists(), "effects_csv_exists": effects.exists(),
        "n_screens": count_rows(screens), "n_effect_rows": count_rows(effects),
        "error": error, "result_text": result_text,
    }


# --------------------------------------------------------------------------------------
# arm B
# --------------------------------------------------------------------------------------
def predict_claude(study: str, k: int, cfg: dict, *, trace: bool = True) -> dict:
    arm = cfg["arms"]["claude"]
    model = arm.get("model", "claude-opus-4-8")
    cap = int(arm.get("wall_s_cap", 3600))

    ws = _setup_workspace(study, k, cfg)
    ctl = control_dir("claude", study, k)
    settings = _render_settings(ws, ctl)
    prompt = (EXP / "prompt_generalist.md").read_text() \
        .replace("{STUDY_DOI}", str(cfg["studies"][study]["doi"])) \
        .replace("{WORKSPACE}", str(ws))
    (ws / "prompt.txt").write_text(prompt)

    # Real HOME is kept (Claude Code needs it for auth). Blinding does not depend on it: the
    # cwd is a fresh project outside both repos, the --settings denies win over any user-level
    # allow, --strict-mcp-config stops MCP servers loading, and the audit is the backstop.
    cmd = [CLAUDE, "-p", prompt, "--model", model,
           "--output-format", "stream-json", "--verbose",
           "--settings", str(settings), "--add-dir", str(ws),
           "--permission-mode", "default", "--no-session-persistence", "--strict-mcp-config"]
    (ctl / "cmd.json").write_text(json.dumps(cmd[:2] + ["<prompt>"] + cmd[3:], indent=2))

    t0 = time.time()
    stdout = stderr = ""
    timed_out = False
    try:
        proc = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True,
                              timeout=cap, env=C.clean_env(), stdin=subprocess.DEVNULL)
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as te:
        timed_out = True
        stdout = te.stdout.decode(errors="replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
        stderr = te.stderr.decode(errors="replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
    except FileNotFoundError as exc:
        return report("claude", study, k, model, ws, audit="not_run", leak_hits=[], usd=None,
                      wall_s=round(time.time() - t0, 1), turns=None,
                      error=f"claude_cli_missing: {exc}", result_text="")
    wall = round(time.time() - t0, 1)

    events: list = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    (ws / "transcript.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    if stderr:
        (ws / "stderr.log").write_text(stderr[-40000:])

    usd = turns = None
    result_text = ""
    for ev in events:
        if isinstance(ev, dict) and ev.get("type") == "result":
            usd = ev.get("total_cost_usd", ev.get("cost_usd"))
            turns = ev.get("num_turns")
            result_text = str(ev.get("result") or "")[:500]

    if trace:
        tools = Counter(b.get("name") for ev in events for b in _tool_uses(ev))
        print(f"    [claude {study} k{k}] {len(events)} events, tools={dict(tools)}, "
              f"{wall}s{' TIMEOUT' if timed_out else ''}", file=sys.stderr)

    clean, hits = C.audit_run(events, ws)
    if not clean:                              # blinding violated -> discard, do not score
        return report("claude", study, k, model, ws, audit="FAIL_leak", leak_hits=hits[:6],
                      usd=usd, wall_s=wall, turns=turns, error="audit_failed_leak",
                      result_text=result_text)

    rep = report("claude", study, k, model, ws, audit="pass", leak_hits=[], usd=usd,
                 wall_s=wall, turns=turns, error=None, result_text=result_text)
    if not events:
        rep["error"] = "no_events"
    elif timed_out:
        rep["error"] = "timeout"
    elif not (rep["screens_csv_exists"] and rep["effects_csv_exists"]):
        rep["error"] = "incomplete_output"
    return rep


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Arm B: headless Claude Code generalist.")
    ap.add_argument("--study", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = C.load_config()
    rep = predict_claude(args.study, args.k, cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, default=str))
    print(f"[claude] {args.study} k{args.k}: audit={rep['audit']} "
          f"screens={rep['n_screens']} effects={rep['n_effect_rows']} "
          f"${rep['usd']} {rep['wall_s']}s turns={rep['turns']} err={rep['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
