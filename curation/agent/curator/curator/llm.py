"""Thin Anthropic client: one structured call, one manual tool-use loop, a transcript.

Deliberately not here: call caps, dollar caps, output clipping, context trimming,
retry-on-refusal ladders. The brief for this package is that the model reads whole
documents and whole tables and decides without a budget looking over its shoulder.
Usage is measured and reported, never enforced.

Model configuration is fixed by what Claude Opus 4.8 accepts:
  * adaptive thinking must be requested EXPLICITLY — on 4.8, omitting `thinking`
    means no thinking at all (unlike Opus 5, where it is the default);
  * `budget_tokens`, `temperature`, `top_p` and `top_k` are removed on 4.8 and
    return a 400 — depth is controlled with `output_config.effort`;
  * requests with a large `max_tokens` are streamed, or they hit the SDK's
    non-streaming HTTP ceiling.
"""

from __future__ import annotations

import json
import os
import random
import hashlib
import threading
import uuid
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import anthropic

#: Default orchestrator and sub-agent model of the Anthropic backend. `CURATOR_MODEL` overrides
#: it; the request shape below (explicit adaptive thinking, `output_config.effort`) is what
#: claude-opus-4-8 accepts.
MODEL = os.environ.get("CURATOR_MODEL", "claude-opus-4-8")

#: $ per million tokens (input, output, cache-read multiplier). Reporting only.
_PRICE = (5.0, 25.0)
#: Corrected 2026-10-14: Sonnet 5.5 is $2.00/$10.00 per MTok and Haiku 5.5 is $0.10/$0.50,
#: not the $3/$15 and $1/$5 recorded here before — those were the PREVIOUS generation's
#: prices (Sonnet 4.6, Haiku 4.5). The cache-read multiplier is 0.1 across the family
#: ($0.20 on both Sonnet 5.5 and Haiku 5.5). Reporting only: this table never affected a
#: request, but it inflated every `usage.summary()` cost the curator printed for a run whose
#: sub-agents are Sonnet, which is all of them.
PRICES = {"claude-opus-4-8": (5.0, 25.0, 0.1),
          "claude-opus-5-5": (4.0, 20.0, 0.05),
          "claude-sonnet-5-5": (2.0, 10.0, 0.1),
          "claude-haiku-5-5": (0.1, 0.5, 0.1)}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    calls: int = 0
    #: the part of `cache_write` written with the 1-hour TTL, billed at 2x rather than 1.25x
    cache_write_1h: int = 0
    #: dollars accumulated call by call at each call's own model price
    cost: float = 0.0

    def add(self, u, model: str = MODEL) -> None:
        self.calls += 1
        self.input_tokens += getattr(u, "input_tokens", 0) or 0
        self.output_tokens += getattr(u, "output_tokens", 0) or 0
        self.cache_read += getattr(u, "cache_read_input_tokens", 0) or 0
        self.cache_write += getattr(u, "cache_creation_input_tokens", 0) or 0
        cc = getattr(u, "cache_creation", None)
        w1h = (getattr(cc, "ephemeral_1h_input_tokens", 0) or 0) if cc else 0
        self.cache_write_1h += w1h
        pin, pout, crm = PRICES.get(model, (5.0, 25.0, 0.1))
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0
        self.cost += ((getattr(u, "input_tokens", 0) or 0)
                      + crm * (getattr(u, "cache_read_input_tokens", 0) or 0)
                      + 1.25 * (cw - w1h) + 2.0 * w1h) / 1e6 * pin \
            + (getattr(u, "output_tokens", 0) or 0) / 1e6 * pout

    @property
    def usd(self) -> float:
        if self.cost:
            return self.cost
        pin, pout = _PRICE
        w5 = self.cache_write - self.cache_write_1h
        billed_in = (self.input_tokens + 0.1 * self.cache_read + 1.25 * w5
                     + 2.0 * self.cache_write_1h)
        return billed_in / 1e6 * pin + self.output_tokens / 1e6 * pout

    def snapshot(self) -> "Usage":
        return Usage(self.input_tokens, self.output_tokens, self.cache_read,
                     self.cache_write, self.calls, self.cache_write_1h, self.cost)

    @staticmethod
    def of(u, model: str = MODEL) -> "Usage":
        """One call's own usage, so the transcript records what THIS call cost.

        Logging only the running total makes per-stage cost unrecoverable: the add and
        the log write take the lock separately, so under the parallel sub-agent pool a
        record's delta can belong to whichever call interleaved between them.
        """
        one = Usage()
        one.add(u, model)
        return one

    def summary(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cache_read": self.cache_read,
                "cache_write": self.cache_write, "cache_write_1h": self.cache_write_1h,
                "usd": round(self.usd, 2)}


@dataclass
class Step:
    tool: str
    input: dict
    result: str
    is_error: bool


@dataclass
class Run:
    final_text: str
    steps: list[Step] = field(default_factory=list)
    stop: str = "end_turn"
    error: Optional[str] = None


#: Transient API failures. A 529/500 is the service asking to be retried, not a fact
#: about the request — but the tool loop surfaced them as TOOL errors, so the brain read
#: "declare_screens raised InternalServerError" as "that tool is broken" and hammered it.
#: One smoke-test study logged 119 tool errors that way before giving up.
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
_MAX_ATTEMPTS = 6


class FatalProviderError(RuntimeError):
    """A provider 4xx raised inside a tool: the request is malformed, not the tool.

    These MUST abort the run rather than become a tool result. A 400 is a statement about
    how we are calling the API — a bad schema name, an unsupported parameter, an invalid
    model id — and it will recur identically on every subsequent call. Handing it to the
    orchestrator as `tool raised BadRequestError` tells it the tool is broken, so it works
    around the tool and finishes: one run reported `stop: finished`, `n_screens: 2`,
    `error: None` while EVERY curation call had 400'd, and shipped 2 non-empty metadata
    values. A pipeline meant to run unattended over dozens of studies cannot have a failure
    mode that reports success.

    429 and 5xx are excluded: those are the service asking to be retried and `_transient`
    already handles them.
    """


#: 4xx that mean "this request is wrong and will stay wrong". 408/409/429 are retryable and
#: are deliberately absent.
_FATAL_STATUS = {400, 401, 403, 404, 413, 414, 415, 422}


def _fatal_provider(exc: Exception) -> bool:
    """True for a provider 4xx that no retry or tool-level workaround can fix.

    Keyed on `status_code`, which both the Anthropic and OpenAI SDKs set on their
    `APIStatusError` subclasses, so this works for either backend without importing both.
    """
    return getattr(exc, "status_code", None) in _FATAL_STATUS


def _transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in _RETRY_STATUS:
        return True
    return isinstance(exc, (anthropic.APIConnectionError, anthropic.APITimeoutError,
                            anthropic.InternalServerError, anthropic.RateLimitError))


def _with_retry(what: str, call, on_event=None):
    """Run `call`, retrying transient API failures with exponential backoff.

    Deliberately generous: with several studies curating at once these calls are the
    only thing that fails, and a study abandoned at attempt two costs far more than
    waiting a minute.
    """
    last = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            return call()
        except Exception as exc:                                  # noqa: BLE001
            if not _transient(exc):
                raise
            last = exc
            if attempt == _MAX_ATTEMPTS - 1:
                break
            delay = min(60.0, 2.0 ** attempt) + random.uniform(0, 1.5)
            if on_event:
                on_event({"kind": "retry", "what": what, "attempt": attempt + 1,
                          "sleep": round(delay, 1), "error": f"{type(exc).__name__}: {exc}"[:200]})
            time.sleep(delay)
    raise last


class LLM:
    def __init__(self, transcript_dir: str | Path, on_event: Optional[Callable] = None,
                 audit: bool = False):
        """`audit=True` writes a complete, reviewable record of everything observable:
        the exact prompt of every call, the exact reply, every tool call's full
        arguments and full result, per-call usage, cost and latency.

        Prompts and large results go to content-addressed sidecar files under
        `audit/`, and the event records the digest and the path. Content addressing is
        what makes this affordable: a study's manuscript is byte-identical across every
        call of a run, so it is stored once and referenced by hash thereafter.

        What is deliberately NOT recorded: thinking blocks. The audit is of observable
        inputs, outputs and actions, not of the model's private deliberation.
        """
        self.client = anthropic.Anthropic()
        self.usage = Usage()
        self.dir = Path(transcript_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "transcript.jsonl"
        self.on_event = on_event
        self.audit = audit
        # Retries and transient API failures are part of the audit trail: a run that
        # took four attempts to get an answer is not the same run as one that took one.
        def _sink(rec: dict) -> None:
            r = dict(rec)
            self._log(r.pop("kind", "retry"), **r)
            if on_event:
                on_event(rec)
        self._events = _sink
        self.audit_dir = self.dir / "audit"
        if audit:
            for sub in ("prompts", "replies", "results"):
                (self.audit_dir / sub).mkdir(parents=True, exist_ok=True)
        # Sub-agent calls run concurrently; usage accounting and the transcript are
        # the only shared mutable state, so they are the only things locked.
        self._lock = threading.Lock()

    # -- plumbing -------------------------------------------------------------
    def _log(self, kind: str, **payload) -> None:
        rec = {"t": time.strftime("%H:%M:%S"), "kind": kind, **payload}
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        if self.on_event:
            self.on_event(rec)

    def _blob(self, kind: str, text: str) -> dict:
        """Store `text` once, keyed by its own digest; return a reference to it."""
        if not self.audit:
            return {"chars": len(text)}
        h = hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:16]
        path = self.audit_dir / kind / f"{h}.txt"
        if not path.exists():                       # identical content is written once
            path.write_text(text, encoding="utf-8")
        return {"chars": len(text), "sha1": h,
                "path": str(path.relative_to(self.dir))}

    def count_tokens(self, text: str) -> int:
        return _with_retry("count_tokens", lambda: self.client.messages.count_tokens(
            model=MODEL, messages=[{"role": "user", "content": text}]).input_tokens,
            on_event=self._events)

    @staticmethod
    def _cc(ttl: Optional[str]) -> dict:
        return {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}

    @staticmethod
    def _system(text: "str | list[str]", ttl: Optional[str] = None) -> list[dict]:
        """System prompt as cacheable blocks.

        Caching is a prefix match, so ordering is the whole game: callers pass the
        blocks most-stable-first (the manuscript and the data table, byte-identical on
        every call of a run) ahead of the ones that vary (the schema section, which
        changes per block). Each block gets a breakpoint, so a call that shares only
        the first two still reads them from cache. The API allows four breakpoints;
        blocks beyond that are sent uncached rather than dropped.

        Measured caveat, because it is not in the documented invalidation table:
        `output_config.format` participates in the cache prefix. Two calls with
        byte-identical system blocks but different JSON output schemas do NOT share a
        cache entry — the second re-writes the whole prefix. So extraction and
        validation, which necessarily return different shapes, hold one cache entry
        each rather than sharing one. Both stay warm as long as each is used inside the
        TTL, which alternating extract/validate calls does.
        """
        blocks = [text] if isinstance(text, str) else list(text)
        out = []
        for i, b in enumerate(blocks):
            block: dict = {"type": "text", "text": b}
            if i < 4:
                block["cache_control"] = LLM._cc(ttl)
            out.append(block)
        return out

    # -- one structured call --------------------------------------------------
    def structured(self, *, stage: str, system: "str | list[str]", user: str,
                   json_schema: dict, effort: str = "medium",
                   max_tokens: int = 32000, ttl: Optional[str] = None,
                   model: Optional[str] = None) -> dict:
        """A single call constrained to `json_schema`. Returns the parsed object.

        Uses `output_config.format`, not an assistant prefill — prefills return a 400
        on Opus 4.8.
        """
        params: dict[str, Any] = dict(
            model=model or MODEL, max_tokens=max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": effort,
                           "format": {"type": "json_schema", "schema": json_schema}},
            system=self._system(system, ttl),
            messages=[{"role": "user", "content": user}],
        )
        t0 = time.time()
        def _once():
            with self.client.messages.stream(**params) as s:
                return s.get_final_message()
        msg = _with_retry(f"structured:{stage}", _once, on_event=self._events)
        one = Usage.of(msg.usage, params["model"])
        with self._lock:
            self.usage.add(msg.usage, params["model"])
        text = "".join(b.text for b in msg.content if b.type == "text")
        extra: dict[str, Any] = {}
        if self.audit:
            extra = {
                "call_id": uuid.uuid4().hex[:12],
                "model": params["model"],
                "max_tokens": max_tokens,
                "cache_ttl": ttl,
                "prompt_system": [self._blob("prompts", b["text"]) for b in params["system"]],
                "prompt_user": self._blob("prompts", user),
                "reply_full": self._blob("replies", text),
                "json_schema_keys": sorted((json_schema.get("properties") or {}).keys()),
            }
        self._log("structured", stage=stage, effort=effort, seconds=round(time.time() - t0, 1),
                  stop_reason=msg.stop_reason, call_usage=one.summary(),
                  usage=self.usage.summary(),
                  system_chars=sum(len(b["text"]) for b in params["system"]),
                  user_chars=len(user), reply=text[:4000], **extra)
        if msg.stop_reason == "refusal":
            raise RuntimeError(f"[{stage}] model declined: {getattr(msg, 'stop_details', None)}")
        if msg.stop_reason == "max_tokens":
            raise RuntimeError(
                f"[{stage}] reply hit max_tokens={max_tokens} and is truncated JSON. "
                f"Raise max_tokens rather than accepting a partial record.")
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
        """Manual `while stop_reason == "tool_use"` loop.

        Tool results are returned WHOLE — no clipping. A tool that produces a large
        result is a tool the model asked for; silently truncating it is how a harness
        makes a model reason about a slice it does not know is a slice. `max_turns` is
        a runaway backstop set far above any real run, not a budget.
        """
        messages: list[dict] = [{"role": "user", "content": user}]
        steps: list[Step] = []
        final_text, stop, err = "", "end_turn", None

        if self.audit:
            sys_blocks = self._system(system, ttl)
            self._log("run_start", stage=stage, model=model or MODEL, effort=effort,
                      max_tokens=max_tokens, cache_ttl=ttl, max_turns=max_turns,
                      masking=mask or None,
                      tools_available=[t["name"] for t in tools],
                      prompt_system=[self._blob("prompts", b["text"]) for b in sys_blocks],
                      prompt_user=self._blob("prompts", user))

        masked_total = 0
        nudges = 0
        for turn in range(max_turns):
            t_turn = time.time()
            if mask:
                n = mask_stale_results(messages, steps_turns=mask.get("keep_last_turns", 3),
                                       min_chars=mask.get("min_chars", 3000),
                                       trigger_chars=mask.get("trigger_chars", 60000),
                                       protect=set(mask.get("protect", ())))
                if n:
                    masked_total += n
                    self._log("mask", stage=stage, turn=turn, masked_chars=n,
                              masked_total=masked_total)
            try:
                def _once():
                    with self.client.messages.stream(
                        model=model or MODEL, max_tokens=max_tokens,
                        thinking={"type": "adaptive"},
                        output_config={"effort": effort},
                        cache_control=self._cc(ttl),
                        system=self._system(system, ttl),
                        tools=tools, messages=_api_messages(messages),
                    ) as s:
                        return s.get_final_message()
                msg = _with_retry(f"turn:{stage}", _once, on_event=self._events)
            except Exception as exc:                          # noqa: BLE001
                err, stop = f"{type(exc).__name__}: {exc}", "error"
                self._log("error", stage=stage, turn=turn, error=err)
                break

            one = Usage.of(msg.usage, model or MODEL)
            with self._lock:
                self.usage.add(msg.usage, model or MODEL)
            text = "".join(b.text for b in msg.content if b.type == "text")
            if text:
                final_text = text
            turn_extra: dict[str, Any] = {}
            if self.audit:
                turn_extra = {"call_id": uuid.uuid4().hex[:12],
                              "model": model or MODEL,
                              "text_full": self._blob("replies", text) if text else None,
                              "n_tool_calls": sum(1 for b in msg.content
                                                  if b.type == "tool_use")}
            self._log("turn", stage=stage, turn=turn, stop_reason=msg.stop_reason,
                      seconds=round(time.time() - t_turn, 1),
                      text=text[:2000], call_usage=one.summary(),
                      usage=self.usage.summary(), **turn_extra)

            if msg.stop_reason == "refusal":
                err, stop = f"model declined: {getattr(msg, 'stop_details', None)}", "refusal"
                break
            if msg.stop_reason != "tool_use":
                stop = msg.stop_reason or "end_turn"
                # A model that stops talking before `stop_when` is satisfied (e.g. writes its
                # summary instead of calling `finish`) is reminded, at most `max_nudges` times.
                if (nudge and stop == "end_turn" and stop_when and not stop_when(steps)
                        and nudges < max_nudges):
                    nudges += 1
                    self._log("nudge", stage=stage, turn=turn, n=nudges)
                    messages.append({"role": "assistant", "content": msg.content})
                    messages.append({"role": "user", "content": nudge})
                    continue
                break

            messages.append({"role": "assistant", "content": msg.content})
            results = []
            for block in msg.content:
                if block.type != "tool_use":
                    continue
                t_tool = time.time()
                try:
                    out, is_error = execute(block.name, dict(block.input))
                except Exception as exc:                      # noqa: BLE001
                    if _fatal_provider(exc):
                        err = (f"provider rejected the request inside tool "
                               f"{block.name!r}: {type(exc).__name__}: {exc}")
                        stop = "provider_error"
                        self._log("fatal", stage=stage, turn=turn, tool=block.name,
                                  status_code=getattr(exc, "status_code", None), error=err)
                        self._log("run_end", stage=stage, stop=stop, turns=len(steps),
                                  error=err, usage=self.usage.summary())
                        raise FatalProviderError(err) from exc
                    out, is_error = f"tool raised {type(exc).__name__}: {exc}", True
                steps.append(Step(block.name, dict(block.input), out, is_error))
                tool_extra: dict[str, Any] = {}
                if self.audit:
                    tool_extra = {"tool_use_id": block.id,
                                  "seconds": round(time.time() - t_tool, 1),
                                  "input_full": dict(block.input),
                                  "result_full": self._blob("results", out)}
                self._log("tool", stage=stage, turn=turn, tool=block.name,
                          input={k: str(v)[:200] for k, v in dict(block.input).items()},
                          is_error=is_error, result_chars=len(out), result=out[:1500],
                          **tool_extra)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": out, "is_error": is_error,
                                # private bookkeeping for masking; stripped before sending
                                "_tool": block.name,
                                "_args": (json.dumps(dict(block.input))[:160]
                                          if block.input else "")})
            messages.append({"role": "user", "content": results})

            if stop_when and stop_when(steps):
                stop = "finished"
                break
        else:
            stop = "max_turns"

        self._log("run_end", stage=stage, stop=stop, turns=len(steps), error=err,
                  usage=self.usage.summary())
        return Run(final_text=final_text, steps=steps, stop=stop, error=err)


def mask_stale_results(messages: list[dict], *, steps_turns: int = 3, min_chars: int = 3000,
                       trigger_chars: int = 60000, protect: set = frozenset()) -> int:
    """Replace large, stale tool results with a placeholder, IN BATCHES. Returns chars removed.

    Observation masking, not summarisation: measured to match LLM summarisation at about
    half the cost, and it does not lengthen the trajectory (Lindenbauer et al. 2025). A
    result is stale when more than `steps_turns` assistant turns have followed it; it is
    only worth masking if it is large. Masking edits an earlier message, which invalidates
    the prompt cache from that point on, so nothing is masked until the stale total exceeds
    `trigger_chars` — then everything stale is masked at once, paying for one cache rewrite
    instead of one per turn. The placeholder names the tool and its arguments so the model
    can simply call it again; nothing is summarised or paraphrased.
    """
    user_idx = [i for i, m in enumerate(messages)
                if m.get("role") == "user" and isinstance(m.get("content"), list)]
    if len(user_idx) <= steps_turns:
        return 0
    stale = user_idx[:-steps_turns]
    cands = []
    for i in stale:
        for blk in messages[i]["content"]:
            if blk.get("type") != "tool_result" or blk.get("_masked"):
                continue
            content = blk.get("content")
            if isinstance(content, str) and len(content) >= min_chars:
                cands.append(blk)
    total = sum(len(b["content"]) for b in cands)
    if total < trigger_chars:
        return 0
    removed = 0
    for b in cands:
        tool = b.get("_tool", "tool")
        if tool in protect:
            continue
        n = len(b["content"])
        b["content"] = (f"[result cleared to save context: {n:,} characters from "
                        f"`{tool}`{b.get('_args', '')}. It was read in an earlier turn; "
                        f"call the tool again if you need it.]")
        b["_masked"] = True
        removed += n
    return removed


def _api_messages(messages: list[dict]) -> list:
    """The message list as the API must see it: private `_`-prefixed bookkeeping keys
    removed from every dict block. SDK content objects (assistant turns) pass unchanged."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = [({k: v for k, v in b.items() if not k.startswith("_")}
                  if isinstance(b, dict) else b) for b in c]
        out.append({k: (c if k == "content" else v) for k, v in m.items()
                    if not k.startswith("_")})
    return out
