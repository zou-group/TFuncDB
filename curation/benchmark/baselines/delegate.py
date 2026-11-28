"""A `delegate` tool for the two generalist baseline arms, plus their sub-agent runners.

WHY. The full-read prompt requires reading the whole manuscript and every row of every sheet,
and for most studies that does not fit one context (measured: shifrut 13.7M tokens, blaeschke
9.3M, legut 7.4M). A single-context arm asked to do the impossible will silently read a slice
instead, which makes "the generalist did not read everything" an artifact of the harness rather
than a finding about the model. Giving both baselines a way to fan the reading out across
sub-agents removes that excuse: the arm can cover the whole study by delegating, exactly as the
Curator covers it by decomposition.

CONTRACT. One tool, `delegate`, available to both arms in the shared registry. The parent
passes a self-contained task and a list of workspace files; a fresh sub-agent is started with
its own context, the same sandbox (so it reads the same files, confined the same way) and the
same tool set MINUS `delegate` — sub-agents cannot recurse, which is what keeps the fan-out a
tree of bounded depth rather than a possible runaway.

The sub-agent returns only its final text. That is deliberate: the point of delegation is that
the parent does NOT pay for the sub-agent's reading, so handing the parent the sub-agent's raw
tool output back would defeat it.

LOGGING. Every sub-agent writes its own event stream into the parent's event list, tagged with
`subagent_id` and `parent_step`, so the audit trail shows the whole tree — the task the parent
set, each tool the child called, what it returned, and the tokens it cost. Nothing about the
delegation is reconstructed after the fact.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

#: Enabled per-run so the no-delegation baseline stays reproducible.
DELEGATE_ON = os.environ.get("CURATOR_DELEGATE") == "1"

#: Caps. A sub-agent that needs more than this is being given too big a task; the parent is
#: told so in the tool result and can split it further.
SUB_MAX_STEPS = int(os.environ.get("CURATOR_SUB_MAX_STEPS", "24"))
SUB_MAX_TOKENS = 16000
MAX_SUBAGENTS = int(os.environ.get("CURATOR_MAX_SUBAGENTS", "12"))

DELEGATE_SPEC = {
    "name": "delegate",
    "description":
        "Start a sub-agent with its own fresh context to do a self-contained reading or "
        "extraction task, and return its written answer. Use this when the material you need "
        "to read will not fit your own context: give each sub-agent a slice (one workbook, one "
        "sheet, one range of sheets, or one section of the manuscript) and ask it to report "
        "back exactly the facts you need. The sub-agent sees the same workspace and the same "
        "tools as you, except it cannot delegate further. It returns ONLY its final written "
        "answer, not its raw tool output, so ask for a complete, self-contained report: state "
        "what to extract, what format to return it in, and tell it to quote source locations. "
        "Prefer several narrow sub-agents over one broad one.",
    "parameters": {"type": "object", "properties": {
        "task": {"type": "string",
                 "description": "The complete instruction for the sub-agent. It has no memory "
                                "of your conversation, so restate everything it needs."},
        "files": {"type": "array", "items": {"type": "string"},
                  "description": "Workspace paths the sub-agent should read, e.g. "
                                 "['sources/mmc4.xlsx'] or ['manuscript.md']."}},
        "required": ["task"]}
}


def _sub_prompt(task: str, files: list[str]) -> str:
    listed = "\n".join(f"- {f}" for f in (files or [])) or "- (none named; use glob to find them)"
    return (
        "You are a sub-agent with a single self-contained task. You have the same workspace and "
        "tools as the agent that called you, and no memory of its conversation.\n\n"
        f"Files you were pointed at:\n{listed}\n\n"
        f"YOUR TASK:\n{task}\n\n"
        "Read what the task requires IN FULL — every row of every sheet named, every line of "
        "every section named. Do not sample, do not use `df.head()`, and do not summarise a "
        "table instead of reading it. When you have finished, reply with your complete written "
        "answer in one message: the facts you were asked for, with the file, sheet and "
        "row/line each came from. Your reply is the only thing returned to the caller, so it "
        "must stand alone. Report only what the sources say; if the task asks for something "
        "that is not there, say so explicitly rather than inferring it."
    )


def make_openai_delegate(client, model: str, box, events: list, usage_total: dict,
                         no_cache: bool = False) -> Callable[[dict, int], str]:
    """Sub-agent runner for the GPT arm. Returns `delegate(args, parent_step) -> str`."""
    import predict_gpt as G                 # noqa: PLC0415  (avoids an import cycle);
    #: these modules are loaded as top-level by a sys.path insertion, not as a
    #: package, so a relative import raises ImportError at call time.
    sub_tools = [t for t in G.TOOLS if t.get("name") != "delegate"]
    state = {"n": 0}

    def run(args: dict, parent_step: int) -> str:
        if state["n"] >= MAX_SUBAGENTS:
            return (f"ERROR: sub-agent budget exhausted ({MAX_SUBAGENTS}). Finish with what "
                    f"you have, or read the remaining files yourself.")
        state["n"] += 1
        sid = f"sub{state['n']:02d}-{uuid.uuid4().hex[:6]}"
        task, files = str(args.get("task", "")), list(args.get("files") or [])
        events.append({"type": "delegate_start", "step": parent_step, "subagent_id": sid,
                       "model": model, "task": task, "files": files})
        pending: list = [{"role": "user", "content": _sub_prompt(task, files)}]
        #: Under no_cache the conversation cannot be referenced with `previous_response_id`,
        #: so the sub-agent must carry its own history — including the `function_call` and
        #: `reasoning` items, not just the outputs. Omitting it made every sub-agent die on
        #: its second turn with "No tool call found for function call output with call_id",
        #: which looked like a fan-out the model could not do rather than a harness bug.
        history: list = []
        prev: Optional[str] = None
        final = ""
        t0 = time.time()
        for step in range(1, SUB_MAX_STEPS + 1):
            kw: dict[str, Any] = dict(model=model, tools=sub_tools,
                                      input=(history + pending) if no_cache else pending,
                                      max_output_tokens=SUB_MAX_TOKENS,
                                      reasoning={"effort": "medium"})
            if no_cache:
                kw["prompt_cache_key"] = f"nocache-{uuid.uuid4().hex}"
            elif prev:
                kw["previous_response_id"] = prev
            try:
                resp = client.responses.create(**kw)
            except Exception as exc:                              # noqa: BLE001
                events.append({"type": "delegate_error", "subagent_id": sid,
                               "error": f"{type(exc).__name__}: {exc}"[:300]})
                return f"ERROR: sub-agent failed: {type(exc).__name__}: {exc}"[:400]
            prev = resp.id
            u = G._dump(getattr(resp, "usage", None)) or {}
            usage_total["input_tokens"] += int(u.get("input_tokens") or 0)
            usage_total["output_tokens"] += int(u.get("output_tokens") or 0)
            usage_total["cached_input_tokens"] += int(
                (u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
            calls, texts = [], []
            for item in resp.output:
                t = getattr(item, "type", None)
                if t == "function_call":
                    calls.append(item)
                elif t == "message":
                    for blk in getattr(item, "content", []) or []:
                        if getattr(blk, "type", None) == "output_text":
                            texts.append(getattr(blk, "text", "") or "")
            if texts:
                final = "\n".join(texts)
            if not calls:
                break
            if no_cache:
                history = history + pending + [G._dump(i) for i in resp.output]
            pending = []
            for call in calls:
                try:
                    a = json.loads(call.arguments or "{}")
                except json.JSONDecodeError:
                    a = {}
                out = G.execute_tool(box, call.name, a)
                events.append({"type": "subagent_tool", "subagent_id": sid, "step": step,
                               "name": call.name, "input": a, "output": out[:1500],
                               "output_chars": len(out)})
                pending.append({"type": "function_call_output", "call_id": call.call_id,
                                "output": out})
        events.append({"type": "delegate_end", "subagent_id": sid, "steps": step,
                       "wall_s": round(time.time() - t0, 1), "reply_chars": len(final),
                       "reply": final[:2000]})
        return final or "ERROR: sub-agent produced no written answer."
    return run


def make_anthropic_delegate(client, model: str, box, events: list, usage_total: dict,
                            no_cache: bool = False) -> Callable[[dict, int], str]:
    """Sub-agent runner for the Opus arm. Same contract, Messages API."""
    import predict_gpt as G                 # the registry is shared
    sub_tools = [t for t in G.anthropic_tools() if t["name"] != "delegate"]
    state = {"n": 0}

    def run(args: dict, parent_step: int) -> str:
        if state["n"] >= MAX_SUBAGENTS:
            return (f"ERROR: sub-agent budget exhausted ({MAX_SUBAGENTS}). Finish with what "
                    f"you have, or read the remaining files yourself.")
        state["n"] += 1
        sid = f"sub{state['n']:02d}-{uuid.uuid4().hex[:6]}"
        task, files = str(args.get("task", "")), list(args.get("files") or [])
        events.append({"type": "delegate_start", "step": parent_step, "subagent_id": sid,
                       "model": model, "task": task, "files": files})
        messages: list = [{"role": "user", "content": _sub_prompt(task, files)}]
        final = ""
        t0 = time.time()
        for step in range(1, SUB_MAX_STEPS + 1):
            try:
                with client.messages.stream(model=model, max_tokens=SUB_MAX_TOKENS,
                                            thinking={"type": "adaptive"},
                                            output_config={"effort": "medium"},
                                            tools=sub_tools, messages=messages) as s:
                    msg = s.get_final_message()
            except Exception as exc:                              # noqa: BLE001
                events.append({"type": "delegate_error", "subagent_id": sid,
                               "error": f"{type(exc).__name__}: {exc}"[:300]})
                return f"ERROR: sub-agent failed: {type(exc).__name__}: {exc}"[:400]
            u = msg.usage
            usage_total["input_tokens"] += getattr(u, "input_tokens", 0) or 0
            usage_total["output_tokens"] += getattr(u, "output_tokens", 0) or 0
            usage_total["cache_read_tokens"] = usage_total.get("cache_read_tokens", 0) + (
                getattr(u, "cache_read_input_tokens", 0) or 0)
            usage_total["cache_creation_tokens"] = usage_total.get("cache_creation_tokens", 0) + (
                getattr(u, "cache_creation_input_tokens", 0) or 0)
            text = "".join(b.text for b in msg.content if b.type == "text")
            if text:
                final = text
            if msg.stop_reason != "tool_use":
                break
            messages.append({"role": "assistant", "content": msg.content})
            results = []
            for blk in msg.content:
                if blk.type != "tool_use":
                    continue
                out = G.execute_tool(box, blk.name, dict(blk.input))
                events.append({"type": "subagent_tool", "subagent_id": sid, "step": step,
                               "name": blk.name, "input": dict(blk.input),
                               "output": out[:1500], "output_chars": len(out)})
                results.append({"type": "tool_result", "tool_use_id": blk.id, "content": out})
            messages.append({"role": "user", "content": results})
        events.append({"type": "delegate_end", "subagent_id": sid, "steps": step,
                       "wall_s": round(time.time() - t0, 1), "reply_chars": len(final),
                       "reply": final[:2000]})
        return final or "ERROR: sub-agent produced no written answer."
    return run
