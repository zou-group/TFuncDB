"""Arm D — `claude-opus-4-8` on arm C's scaffold, so the model is the only thing that moves.

Arm B (`claude`) is headless Claude Code, a *product*: Anthropic's system prompt, Anthropic's
context management, Anthropic's tool surface. Arm C (`gpt`) is a hand-built tool loop on the
OpenAI Responses API. `claude - gpt` therefore confounds the base model with the scaffold and
cannot answer "is GPT the better base model here".

This arm removes the confound. It runs **the same tool loop** as `predict_gpt.py`'s `responses`
backend — literally the same `Sandbox`, the same six tools from the same `TOOL_SPECS`, the same
`execute_tool` dispatch, the same 30,000-char truncation, the same step cap and wall-clock cap,
the same staged inputs and the same transcript audit — driven by `claude-opus-4-8` through the
Anthropic Messages API instead of the Responses API. `gpt - claude_matched` is then a model
contrast at a fixed scaffold, and `curator - claude_matched` is curator against the strongest
non-product baseline on its own base model.

Everything shared is IMPORTED from `predict_gpt`, never re-implemented; if the two arms ever
disagree about what `grep` does, it is because someone edited one function, not two.

Two places where an identical request is impossible and the closest equivalent is used instead,
both recorded here rather than buried:

* **Reasoning.** Arm C asks for `reasoning={"effort": "high"}`. The Anthropic equivalent on
  `claude-opus-4-8` is `thinking={"type": "adaptive"}` plus `output_config={"effort": "high"}` —
  adaptive is the only on-mode on this model and omitting `thinking` would run it with no
  reasoning at all, which would not be a matched comparison. Both arms degrade gracefully and
  record what they actually got (`meta["effort"]` / `meta["reasoning_effort"]`).
* **Caching.** The Responses API caches the prefix automatically once `previous_response_id` is
  threaded, which is why arm C reports `cached_input_tokens` without asking for anything. The
  Messages API is stateless and caches only where a breakpoint says to, so this arm places them
  explicitly (tool definitions + a rolling pair over the message history). This is a *matching*
  measure, not a thumb on the scale: without it arm D would pay full price for a prefix arm C
  gets cheaply, and cost is a reported metric.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # benchmark/baselines
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scoring"))        # common, the shared scorer modules

import common as C                                              # noqa: E402
# The whole point of this arm is that the scaffold is shared rather than re-described, so every
# tool, guard and staging helper comes from arm C's module.
import predict_gpt as G                                         # noqa: E402
from predict_gpt import execute_tool, render_prompt, setup_workspace  # noqa: E402,F401
# ...and the return contract comes from arm B's, exactly as arm C's does.
from predict_claude import control_dir, count_rows, report      # noqa: E402,F401

EXP = HERE                                              # prompts live beside this file

# ======================================================================================
# PRICE TABLE — USD per 1,000,000 tokens.
# !!! PLACEHOLDER CONSTANT !!!  These are NOT verified list prices, and they follow the same
# convention as the placeholder table in `predict_gpt.py`: `usd` is an estimate and must not be
# quoted until this table is checked against the published rate card. `cache_read` and
# `cache_write` are the standard 0.1x / 1.25x multiples of `input`. Token counts in the returned
# `usage` block are exact and unaffected by anything here.
# ======================================================================================
PRICES: dict[str, dict[str, float]] = {
    "claude-opus-4-8": {"input": 5.00, "cache_read": 0.50, "cache_write": 6.25, "output": 25.00},
    "claude-opus-5":   {"input": 5.00, "cache_read": 0.50, "cache_write": 6.25, "output": 25.00},
    "claude-sonnet-5": {"input": 2.00, "cache_read": 0.20, "cache_write": 2.50, "output": 10.00},
}
DEFAULT_PRICE = {"input": 5.00, "cache_read": 0.50, "cache_write": 6.25, "output": 25.00}

#: Per-turn output ceiling. The Responses API applies its own default; the Messages API requires
#: an explicit one. Requested through `.stream()` because a non-streaming request this large can
#: outlive the HTTP timeout on a long thinking turn.
MAX_OUTPUT_TOKENS = 32_000

#: Anthropic allows at most 4 cache breakpoints per request. One is spent on the tool
#: definitions (a prefix that never changes); the rest roll forward over the transcript.
MAX_MESSAGE_BREAKPOINTS = 2


def _usd(model: str, usage_total: dict) -> float:
    p = PRICES.get(model, DEFAULT_PRICE)
    return round((usage_total.get("input_tokens", 0) * p["input"]
                  + usage_total.get("cache_read_tokens", 0) * p["cache_read"]
                  + usage_total.get("cache_creation_tokens", 0) * p["cache_write"]
                  + usage_total.get("output_tokens", 0) * p["output"]) / 1e6, 6)


#: CURATOR_NO_CACHE=1 removes every cache breakpoint, so each turn pays full input price for
#: the whole context. Used to measure the true cost of carrying a study's full text and tables.
NO_CACHE = os.environ.get("CURATOR_NO_CACHE") == "1"


def _mark_cache_breakpoints(messages: list) -> None:
    """Roll the message-history cache breakpoints forward, in place.

    Caching is a prefix match, so the useful place for a breakpoint in an agent loop is the end
    of the history as it stood on the previous turn: this turn then READS everything up to there
    and only WRITES the delta. Keeping the last two user turns marked means a turn still hits
    even when the one before it wrote a large tool result.

    Only messages this module builds are touched — the assistant turns are the SDK's own content
    blocks, echoed back unmodified because thinking blocks must survive the round trip.
    """
    if NO_CACHE:
        for m in messages:
            if isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict):
                        b.pop("cache_control", None)
        return
    marks = [i for i, m in enumerate(messages)
             if m.get("role") == "user" and isinstance(m.get("content"), list)]
    keep = set(marks[-MAX_MESSAGE_BREAKPOINTS:])
    for i in marks:
        blocks = messages[i]["content"]
        if not blocks:
            continue
        last = blocks[-1]
        if not isinstance(last, dict):
            continue
        if i in keep:
            last["cache_control"] = {"type": "ephemeral"}
        else:
            last.pop("cache_control", None)


def _run_messages(study: str, k: int, cfg: dict, ws: Path, prompt: str, *,
                  model: str, cap: int, max_steps: int, trace: bool) -> tuple[list, dict]:
    """The tool-use loop. Structurally identical to `predict_gpt._run_responses`; returns
    (events, meta) in the same shape and writes the same transcript event types."""
    import anthropic

    client = anthropic.Anthropic()
    box = G.Sandbox(ws)
    events: list = []
    usage_total = {"input_tokens": 0, "cache_read_tokens": 0, "cache_creation_tokens": 0,
                   "output_tokens": 0}
    meta = {"steps": 0, "error": None, "result_text": "", "usage": usage_total,
            "effort": "high"}

    tools = G.anthropic_tools()
    delegate_fn = None
    if G.DELEGATE_ON:
        from delegate import make_anthropic_delegate
        delegate_fn = make_anthropic_delegate(client, model, box, events, usage_total,
                                              no_cache=NO_CACHE)
    # Breakpoint on the last tool definition: `tools` renders before `system` and `messages`, so
    # this caches the one part of the request that is byte-identical on every single turn.
    if not NO_CACHE:
        tools[-1] = {**tools[-1], "cache_control": {"type": "ephemeral"}}

    # No system prompt: arm C sends the task as the sole user message and adds nothing else, so
    # inventing one here would be a scaffold difference wearing a caching costume.
    messages: list = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    use_thinking = True
    t0 = time.time()

    for step in range(1, int(max_steps) + 1):
        if time.time() - t0 > cap:
            meta["error"] = "timeout"
            break
        _mark_cache_breakpoints(messages)
        kwargs = {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "tools": tools,
                  "messages": messages}
        if use_thinking:
            kwargs["thinking"] = {"type": "adaptive"}
            kwargs["output_config"] = {"effort": "high"}
        try:
            with client.messages.stream(**kwargs) as stream:
                resp = stream.get_final_message()
        except Exception as exc:                                          # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            if use_thinking and ("thinking" in msg or "effort" in msg or "output_config" in msg):
                # degrade gracefully: this model does not take adaptive thinking / effort
                use_thinking = False
                meta["effort"] = None
                events.append({"type": "notice", "step": step,
                               "text": "thinking/effort rejected; retrying without it"})
                kwargs.pop("thinking", None)
                kwargs.pop("output_config", None)
                try:
                    with client.messages.stream(**kwargs) as stream:
                        resp = stream.get_final_message()
                except Exception as exc2:                                 # noqa: BLE001
                    meta["error"] = f"api_error: {type(exc2).__name__}: {exc2}"[:400]
                    break
            else:
                meta["error"] = f"api_error: {msg}"[:400]
                break

        meta["steps"] = step
        u = getattr(resp, "usage", None)
        usage_total["input_tokens"] += int(getattr(u, "input_tokens", 0) or 0)
        usage_total["output_tokens"] += int(getattr(u, "output_tokens", 0) or 0)
        usage_total["cache_read_tokens"] += int(getattr(u, "cache_read_input_tokens", 0) or 0)
        usage_total["cache_creation_tokens"] += int(
            getattr(u, "cache_creation_input_tokens", 0) or 0)

        calls, texts = [], []
        for blk in resp.content:
            t = getattr(blk, "type", None)
            if t == "tool_use":
                calls.append(blk)
            elif t == "text":
                texts.append(getattr(blk, "text", "") or "")
        if texts:
            events.append({"type": "assistant", "step": step, "text": "\n".join(texts)})
            meta["result_text"] = "\n".join(texts)

        if not calls:
            break

        # Echo the assistant turn back verbatim. The SDK's own blocks are passed through rather
        # than reconstructed, because thinking blocks carry a signature that must survive intact.
        messages.append({"role": "assistant", "content": resp.content})

        results: list = []
        for call in calls:
            name = getattr(call, "name", "") or ""
            args = call.input if isinstance(getattr(call, "input", None), dict) else {}
            events.append({"type": "tool_use", "step": step, "name": name, "input": args})
            if name == "delegate" and delegate_fn is not None:
                out = G._truncate(delegate_fn(args, step))
            else:
                out = execute_tool(box, name, args)
            events.append({"type": "tool_result", "step": step, "name": name, "output": out})
            # The transcript records what the tool really returned; only the wire payload is
            # floored, because the API rejects an empty tool_result body.
            results.append({"type": "tool_result", "tool_use_id": getattr(call, "id", ""),
                            "content": out if out else "[no output]"})
        messages.append({"role": "user", "content": results})
    else:
        meta["error"] = "step_cap_reached"

    if trace:
        tools_used = Counter(e["name"] for e in events if e.get("type") == "tool_use")
        print(f"    [claude_matched {study} k{k}] {meta['steps']} steps, "
              f"tools={dict(tools_used)}, tokens={usage_total}", file=sys.stderr)
    return events, meta


# ======================================================================================
# arm D
# ======================================================================================
def predict_claude_matched(study: str, k: int, cfg: dict, *, trace: bool = True,
                           max_steps: int | None = None) -> dict:
    arm = cfg["arms"]["claude_matched"]
    model = str(arm.get("model", "claude-opus-4-8"))
    cap = int(arm.get("wall_s_cap", 3600))
    steps = int(max_steps or G.DEFAULT_MAX_STEPS)

    ws = setup_workspace(study, k, cfg, arm="claude_matched")
    prompt = render_prompt(study, cfg, ws)

    # Request parameters are recorded OUTSIDE the workspace, for the reason `control_dir`
    # documents: anything written inside it can be read back by the agent into the transcript.
    control_dir("claude_matched", study, k).joinpath("params.json").write_text(json.dumps(
        {"model": model, "max_tokens": MAX_OUTPUT_TOKENS, "max_steps": steps, "wall_s_cap": cap,
         "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"},
         "tools": [t["name"] for t in G.TOOL_SPECS],
         "cache_breakpoints": {"tools": 1, "messages": MAX_MESSAGE_BREAKPOINTS}}, indent=2))

    t0 = time.time()
    events, meta = _run_messages(study, k, cfg, ws, prompt, model=model, cap=cap,
                                 max_steps=steps, trace=trace)
    wall = round(time.time() - t0, 1)

    (ws / "transcript.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in events))
    (ws / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    usd = _usd(model, meta.get("usage") or {}) if (meta.get("usage") or {}).get("output_tokens") \
        else None
    clean, hits = C.audit_run(events, ws)
    if not clean:                              # blinding violated -> discard, do not score
        return report("claude_matched", study, k, model, ws, audit="FAIL_leak",
                      leak_hits=hits[:6], usd=usd, wall_s=wall, turns=meta.get("steps"),
                      error="audit_failed_leak",
                      result_text=str(meta.get("result_text", ""))[:500])

    rep = report("claude_matched", study, k, model, ws, audit="pass", leak_hits=[], usd=usd,
                 wall_s=wall, turns=meta.get("steps"), error=meta.get("error"),
                 result_text=str(meta.get("result_text", ""))[:500])
    if rep["error"] is None and not (rep["screens_csv_exists"] and rep["effects_csv_exists"]):
        rep["error"] = "incomplete_output"
    return rep


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(
        description="Arm D: claude-opus-4-8 on arm C's matched scaffold.")
    ap.add_argument("--study", required=True)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--max-steps", type=int, default=None,
                    help="override the step cap (smoke tests)")
    args = ap.parse_args()
    cfg = C.load_config()
    rep = predict_claude_matched(args.study, args.k, cfg, max_steps=args.max_steps)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, default=str))
    print(f"[claude_matched] {args.study} k{args.k}: audit={rep['audit']} "
          f"screens={rep['n_screens']} effects={rep['n_effect_rows']} "
          f"${rep['usd']} {rep['wall_s']}s turns={rep['turns']} err={rep['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
