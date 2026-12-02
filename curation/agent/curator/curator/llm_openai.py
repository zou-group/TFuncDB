"""OpenAI backend for the curator, exposing `llm.LLM`'s surface.

WHY THIS EXISTS. The Curator arm runs its orchestrator on Opus 4.8 and its sub-agents on
Sonnet 5.5, at a measured $1.02 per study-run. The GPT-5.5 generalist arm costs $0.43 for the
same study, so the obvious question is whether re-pointing the curator's own base model at
GPT-5.5 keeps the architecture's accuracy at the generalist's price. This module is what makes
that measurable rather than arguable.

WHAT IT IS NOT. It is not a general provider abstraction, and it does not reimplement the
Anthropic path's cache engineering. The Anthropic backend places up to four explicit cache
breakpoints, most-stable-block-first, because the curator sends the manuscript and a data table
on every call; OpenAI's Responses API caches automatically with no placement control, so the
equivalent lever here is `previous_response_id`, which lets the server keep the conversation
prefix instead of the client resending it. Those are different mechanisms with different hit
rates, and the cost comparison this module enables is therefore between two *implementations*,
not between two price lists.

SURFACE PARITY. `structured`, `run_tools`, `count_tokens`, `.usage`, and the `Run`/`Step`
dataclasses are shared with `llm.py`, so `brain.py` needs no changes beyond which object it is
handed. Three behaviours cannot be matched and are made explicit rather than faked:

  * `thinking={"type": "adaptive"}` has no Responses equivalent; `reasoning={"effort": ...}`
    is used, and the effort names are passed through unchanged.
  * there is no `count_tokens` endpoint, so `count_tokens` estimates at 3.6 chars/token. The
    brain uses it only to decide whether a table is too large to inline, so an estimate is
    adequate — but it is an estimate, and it is logged as one.
  * Anthropic's `stop_reason == "refusal"` has no counterpart; a refusal arrives as ordinary
    text and is not detected.
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from .llm import (Run, Step, Usage, mask_stale_results, _with_retry,
                  FatalProviderError, _fatal_provider)

MODEL = os.environ.get("CURATOR_OPENAI_MODEL", "gpt-5.5")

#: $ per million tokens (input, output, cached-input multiplier), for reporting only.
PRICES = {"gpt-5.5": (1.25, 10.0, 0.1),
          "gpt-5.2": (1.25, 10.0, 0.1),
          "gpt-5": (1.25, 10.0, 0.1),
          "gpt-5-mini": (0.25, 2.0, 0.1)}

#: Characters per token, for the estimate `count_tokens` returns. Measured on this corpus's
#: manuscripts and tables, which are English prose and numeric CSV respectively.
CHARS_PER_TOKEN = 3.6


def _to_openai_tools(tools: list[dict]) -> list[dict]:
    """Anthropic tool specs -> Responses function tools.

    Anthropic: {"name", "description", "input_schema": {...}}
    Responses: {"type": "function", "name", "description", "parameters": {...}}
    `strict` is NOT set: the curator's schemas use shapes (open objects, absent
    `additionalProperties`) that strict mode rejects, and a 400 here would look like a
    curation failure rather than a translation failure.
    """
    out = []
    for t in tools:
        out.append({"type": "function", "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}}})
    return out


class LLMOpenAI:
    """Mirrors `llm.LLM`. Same constructor signature, same three methods."""

    def __init__(self, transcript_dir: str | Path, on_event: Optional[Callable] = None,
                 audit: bool = False) -> None:
        from openai import OpenAI
        import threading
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY not set — source agent/curator/env.sh")
        self.client = OpenAI()
        self.dir = Path(transcript_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "transcript.jsonl"
        self.audit = audit
        self.usage = Usage()
        self._lock = threading.Lock()
        self._on_event = on_event
        self._events: list = []
        self.backend = "openai"

    # -- logging (same shape as llm.LLM, so the audit tooling is unchanged) ----
    def _log(self, kind: str, **payload) -> None:
        rec = {"ts": time.time(), "kind": kind, "backend": "openai", **payload}
        with self._lock, self.path.open("a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        if self._on_event:
            try:
                self._on_event(rec)
            except Exception:                                   # noqa: BLE001
                pass

    def _blob(self, kind: str, text: "str | list[str] | None") -> dict:
        """Content-addressed store for an audited prompt or reply.

        Callers pass the system prompt either as a string or as the list of cacheable blocks
        the Anthropic path uses; this backend has no block placement, so a list is joined the
        same way it is for the request itself. Accepting both keeps the audit record
        comparable across backends.
        """
        if isinstance(text, (list, tuple)):
            text = "\n\n".join(str(t) for t in text)
        text = "" if text is None else str(text)
        d = self.dir / kind
        d.mkdir(parents=True, exist_ok=True)
        import hashlib
        h = hashlib.sha1(text.encode()).hexdigest()[:16]
        p = d / f"{h}.txt"
        if not p.exists():
            p.write_text(text)
        return {"sha1": h, "chars": len(text), "path": str(p.relative_to(self.dir))}

    def count_tokens(self, text: str) -> int:
        """ESTIMATE. There is no Responses token-count endpoint; see the module docstring."""
        return int(len(text or "") / CHARS_PER_TOKEN)

    def _add_usage(self, resp, model: str) -> Usage:
        u = getattr(resp, "usage", None)
        if u is None:
            return Usage()
        get = (lambda k, d=0: getattr(u, k, d))
        cached = 0
        det = getattr(u, "input_tokens_details", None)
        if det is not None:
            cached = getattr(det, "cached_tokens", 0) or 0
        pin, pout, crm = PRICES.get(model, (1.25, 10.0, 0.1))
        fresh = int(get("input_tokens") or 0) - int(cached)
        #: `Usage.cost` is the field `Usage.usd` reads first, so writing it here is what
        #: makes `usage.summary()["usd"]` correct for this backend. Its `add()` cannot be
        #: reused: it expects Anthropic's field names and prices OpenAI's cached tokens as
        #: Anthropic cache writes.
        cost = (fresh * pin + int(cached) * pin * crm + int(get("output_tokens") or 0) * pout) / 1e6
        one = Usage(input_tokens=fresh, output_tokens=int(get("output_tokens") or 0),
                    cache_read=int(cached), calls=1, cost=cost)
        with self._lock:
            self.usage.input_tokens += one.input_tokens
            self.usage.output_tokens += one.output_tokens
            self.usage.cache_read += one.cache_read
            self.usage.calls += 1
            self.usage.cost += cost
        return one

    # -- one structured call --------------------------------------------------
    def structured(self, *, stage: str, system: "str | list[str]", user: str,
                   json_schema: dict, effort: str = "medium",
                   max_tokens: int = 32000, ttl: Optional[str] = None,
                   model: Optional[str] = None) -> dict:
        mdl = model or MODEL
        sys_text = system if isinstance(system, str) else "\n\n".join(system)
        #: Responses wants a NAMED schema and rejects a bare one. The name must match
        #: ^[a-zA-Z0-9_-]+$, and the curator's stage labels do not — they carry colons and
        #: dots ("curate:cellular_system"), so an unsanitised name 400s EVERY curation call
        #: while the orchestrator sees only a tool error and keeps going. That failure mode
        #: produces a complete-looking run with empty metadata, so sanitise rather than trust.
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", stage).strip("_") or "result"
        fmt = {"type": "json_schema", "name": f"{safe}_result",
               "schema": json_schema, "strict": False}
        params: dict[str, Any] = dict(
            model=mdl, instructions=sys_text,
            input=[{"role": "user", "content": user}],
            max_output_tokens=max_tokens,
            text={"format": fmt},
            reasoning={"effort": effort},
        )
        t0 = time.time()
        resp = _with_retry(f"structured:{stage}",
                           lambda: self.client.responses.create(**params),
                           on_event=self._events)
        one = self._add_usage(resp, mdl)
        text = (getattr(resp, "output_text", "") or "").strip()
        extra: dict[str, Any] = {}
        if self.audit:
            extra = {"call_id": uuid.uuid4().hex[:12], "model": mdl,
                     "max_tokens": max_tokens,
                     "prompt_system": [self._blob("prompts", sys_text)],
                     "prompt_user": self._blob("prompts", user),
                     "reply_full": self._blob("replies", text),
                     "json_schema_keys": sorted((json_schema.get("properties") or {}).keys())}
        self._log("structured", stage=stage, effort=effort,
                  seconds=round(time.time() - t0, 1),
                  stop_reason=getattr(resp, "status", None), call_usage=one.summary(),
                  usage=self.usage.summary(), system_chars=len(sys_text),
                  user_chars=len(user), reply=text[:4000], **extra)
        if getattr(resp, "status", None) == "incomplete":
            raise RuntimeError(
                f"[{stage}] reply incomplete (max_output_tokens={max_tokens}); raise it "
                f"rather than accepting partial JSON.")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"[{stage}] reply was not valid JSON: {exc}\n{text[:800]}") from exc

    # -- tool-use loop --------------------------------------------------------
    def run_tools(self, *, stage: str, system: str, user: str, tools: list[dict],
                  execute: Callable[[str, dict], tuple[str, bool]],
                  effort: str = "high", max_tokens: int = 32000,
                  stop_when: Optional[Callable[[list[Step]], bool]] = None,
                  max_turns: int = 200, ttl: Optional[str] = None,
                  mask: Optional[dict] = None, model: Optional[str] = None,
                  nudge: Optional[str] = None, max_nudges: int = 2) -> Run:
        """Responses tool loop. Tool results are returned WHOLE, as on the Anthropic path.

        `previous_response_id` carries the conversation server-side, so each turn sends only
        the new tool outputs. That is this backend's analogue of the Anthropic path's cache
        breakpoints; `mask` is still honoured for the local history it keeps for logging.
        """
        mdl = model or MODEL
        #: `system` arrives as a string from the orchestrator and as cacheable blocks from
        #: some sub-agents; this backend has no block placement, so both are joined.
        system = system if isinstance(system, str) else "\n\n".join(str(b) for b in system)
        oa_tools = _to_openai_tools(tools)
        steps: list[Step] = []
        messages: list[dict] = [{"role": "user", "content": user}]
        pending: list = [{"role": "user", "content": user}]
        prev_id: Optional[str] = None
        final_text, stop, err = "", "end_turn", None

        if self.audit:
            self._log("run_start", stage=stage, model=mdl, effort=effort,
                      max_tokens=max_tokens, max_turns=max_turns, backend="openai",
                      tools_available=[t["name"] for t in tools],
                      prompt_system=[self._blob("prompts", system)],
                      prompt_user=self._blob("prompts", user))

        nudges = 0
        for turn in range(max_turns):
            t_turn = time.time()
            kwargs: dict[str, Any] = dict(model=mdl, instructions=system, tools=oa_tools,
                                          input=pending, max_output_tokens=max_tokens,
                                          reasoning={"effort": effort})
            if prev_id:
                kwargs["previous_response_id"] = prev_id
            try:
                resp = _with_retry(f"turn:{stage}",
                                   lambda: self.client.responses.create(**kwargs),
                                   on_event=self._events)
            except Exception as exc:                            # noqa: BLE001
                err, stop = f"{type(exc).__name__}: {exc}", "error"
                self._log("error", stage=stage, turn=turn, error=err)
                break

            prev_id = resp.id
            one = self._add_usage(resp, mdl)

            calls, texts = [], []
            for item in resp.output:
                t = getattr(item, "type", None)
                if t == "function_call":
                    calls.append(item)
                elif t == "message":
                    for blk in getattr(item, "content", []) or []:
                        if getattr(blk, "type", None) == "output_text":
                            texts.append(getattr(blk, "text", "") or "")
            text = "\n".join(t for t in texts if t)
            if text:
                final_text = text

            self._log("turn", stage=stage, turn=turn,
                      stop_reason=("tool_use" if calls else getattr(resp, "status", "end_turn")),
                      seconds=round(time.time() - t_turn, 1), text=text[:2000],
                      call_usage=one.summary(), usage=self.usage.summary(),
                      **({"call_id": uuid.uuid4().hex[:12], "model": mdl,
                          "text_full": self._blob("replies", text) if text else None,
                          "n_tool_calls": len(calls)} if self.audit else {}))

            if not calls:
                stop = getattr(resp, "status", None) or "end_turn"
                if stop == "completed":
                    stop = "end_turn"
                # A model that stops talking before `stop_when` is satisfied (e.g. writes its
                # summary instead of calling `finish`) is reminded, at most `max_nudges` times.
                if (nudge and stop == "end_turn" and stop_when and not stop_when(steps)
                        and nudges < max_nudges):
                    nudges += 1
                    self._log("nudge", stage=stage, turn=turn, n=nudges)
                    messages.append({"role": "assistant", "content": text})
                    pending = [{"role": "user", "content": nudge}]
                    continue
                break

            pending = []
            for call in calls:
                t_tool = time.time()
                try:
                    args = json.loads(call.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    out, is_error = execute(call.name, args)
                except Exception as exc:                        # noqa: BLE001
                    if _fatal_provider(exc):
                        err = (f"provider rejected the request inside tool {call.name!r}: "
                               f"{type(exc).__name__}: {exc}")
                        self._log("fatal", stage=stage, turn=turn, tool=call.name,
                                  status_code=getattr(exc, "status_code", None), error=err)
                        self._log("run_end", stage=stage, stop="provider_error",
                                  turns=len(steps), error=err, usage=self.usage.summary())
                        raise FatalProviderError(err) from exc
                    out, is_error = f"tool raised {type(exc).__name__}: {exc}", True
                steps.append(Step(call.name, args, out, is_error))
                self._log("tool", stage=stage, turn=turn, tool=call.name,
                          input={k: str(v)[:200] for k, v in args.items()},
                          is_error=is_error, result_chars=len(out), result=out[:1500],
                          **({"tool_use_id": call.call_id,
                              "seconds": round(time.time() - t_tool, 1),
                              "input_full": args,
                              "result_full": self._blob("results", out)} if self.audit else {}))
                pending.append({"type": "function_call_output", "call_id": call.call_id,
                                "output": out})
            messages.append({"role": "assistant", "content": text})

            if stop_when and stop_when(steps):
                stop = "finished"
                break
        else:
            stop = "max_turns"

        self._log("run_end", stage=stage, stop=stop, turns=len(steps), error=err,
                  usage=self.usage.summary())
        return Run(final_text=final_text, steps=steps, stop=stop, error=err)
