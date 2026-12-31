"""The shared LLM client: structured-output calls, caching, budgets, provenance, graceful skip.

``LLMClient`` is the single Claude entry point all four resolver stages reuse. It is the place
where the cross-cutting guarantees live:

- **Graceful skip** — if the ``anthropic`` SDK is not installed, ``ANTHROPIC_API_KEY`` is unset,
  the LLM layer is disabled, or a budget is exhausted, every call returns ``None`` and the
  waterfall continues on its deterministic path. The LLM never aborts a run.
- **Caching / replay** — responses are cached on ``sha1(model | prompt_version | context_hash)``
  in ``outputs/cache/llm``; a re-run with identical inputs makes zero API calls and reproduces
  byte-identical outputs.
- **Budgets** — hard per-run / per-study call, token, and USD ceilings are enforced *before*
  each call; exceeding any one triggers a graceful skip, not a failure.
- **Provenance** — every call writes a replayable artifact to
  ``outputs/snippets/{study_id}/llm_{stage}.json`` (model, prompt/context versions, hashes,
  parsed + raw response, token usage, cache hit/miss).
- **Schema validation** — the model response is validated against the stage's Pydantic schema;
  a malformed response degrades to ``None`` (empty output) rather than raising.
"""

from __future__ import annotations

import json
import os
import time as _time
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from ...cache import Cache

T = TypeVar("T", bound=BaseModel)

# Published per-MTok pricing (input, output) for USD budget estimation. Default covers opus-tier.
_PRICE_PER_MTOK = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
}
_DEFAULT_PRICE = (5.0, 25.0)


def _anthropic_available() -> bool:
    try:
        import anthropic  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


# HTTP statuses worth retrying: rate limit, overloaded, and transient upstream/gateway errors.
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
# Exception class-name fragments that signal a transient condition even without a status code.
_TRANSIENT_NAMES = ("timeout", "connection", "ratelimit", "overloaded", "apistatus",
                    "internalserver", "serviceunavailable")


def _is_transient(exc: Exception) -> bool:
    """True when an LLM call failure is worth retrying (rate limit, overload, network blip, 5xx).

    Auth (401/403), bad-request (400/404/422), and validation errors are NOT transient — retrying
    them just burns budget, so the loop should give up and let the deterministic pipeline stand.
    """
    status = (getattr(exc, "status_code", None) or getattr(exc, "status", None)
              or getattr(getattr(exc, "response", None), "status_code", None))
    if isinstance(status, int):
        return status in _TRANSIENT_STATUS
    name = type(exc).__name__.lower()
    if any(frag in name for frag in _TRANSIENT_NAMES):
        return True
    blob = str(exc).lower()
    return any(w in blob for w in ("timed out", "timeout", "connection reset",
                                   "connection aborted", "temporarily unavailable", "overloaded"))


class LLMClient:
    """Config-gated, cached, budgeted Claude wrapper. Safe to construct unconditionally."""

    def __init__(self, cfg, log=None) -> None:
        self.cfg = cfg
        self.log = log
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get("llm", {}) or {}
        self.opts = opts
        self.enabled = bool(opts.get("enabled", False))
        self.model = opts.get("model", "claude-opus-4-8")
        self.effort = opts.get("effort", "medium")
        self.stages = list(opts.get("stages",
                                    ["classify", "extract_da", "recover", "expected", "planner"]))
        self.max_corpus_chars = int(opts.get("max_corpus_chars", 60000))
        self.max_tool_iterations = int(opts.get("max_tool_iterations", 8))
        self.allow_type_override = bool(opts.get("allow_type_override", False))
        # Resilience for the agentic tool_turn: transient API errors (rate limit, overload, 5xx,
        # network blip) are retried with exponential backoff instead of aborting the planner loop.
        self.tool_turn_max_retries = int(opts.get("tool_turn_max_retries", 4))
        self.tool_turn_backoff_base = float(opts.get("tool_turn_backoff_base", 2.0))
        self.tool_turn_backoff_cap = float(opts.get("tool_turn_backoff_cap", 30.0))
        # Outcome of the last tool_turn so the loop can distinguish a retryable error from a hard
        # stop (budget exhausted / client unavailable): one of ok | budget | unavailable | error.
        self.last_turn_status = "ok"
        self._sleep = _time.sleep  # injectable in tests to avoid real backoff sleeps
        # Which conditions wake the gap-triggered planner (see pipeline._planner_reasons).
        self.planner_triggers = list(opts.get("planner_triggers",
                                               ["gap", "fetch_failure", "unknown_publisher"]))
        # Gate for the LLM code-execution tool (scaffold only; full sandbox is a follow-up).
        self.allow_code_exec = bool(opts.get("allow_code_exec", False))

        # Budgets.
        self.max_calls_per_run = int(opts.get("max_calls_per_run", 50))
        self.max_calls_per_study = int(opts.get("max_calls_per_study", 20))
        self.max_input_tokens_per_run = int(opts.get("max_input_tokens_per_run", 200000))
        self.max_output_tokens_per_run = int(opts.get("max_output_tokens_per_run", 40000))
        self.max_usd_per_run = float(opts.get("max_usd_per_run", 10.0))

        # Counters.
        self.calls_run = 0
        self.calls_study = 0
        self.in_tokens_run = 0
        self.out_tokens_run = 0
        self.usd_run = 0.0
        self._budget_skipped = False

        self._cache = Cache(Path(cfg.outputs_dir) / "cache", enabled=True)
        self._sdk_ok = _anthropic_available()
        self._key_present = bool(os.environ.get("ANTHROPIC_API_KEY"))
        self._client = None  # lazily constructed

    # -- readiness / reporting -----------------------------------------------------
    @property
    def available(self) -> bool:
        """Whether a live call could actually be made right now."""
        return self.enabled and self._sdk_ok and self._key_present

    def readiness(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "sdk_installed": self._sdk_ok,
            "api_key_present": self._key_present,
            "model": self.model,
            "effort": self.effort,
            "stages": self.stages,
            "allow_type_override": self.allow_type_override,
            "budgets": {
                "max_calls_per_run": self.max_calls_per_run,
                "max_calls_per_study": self.max_calls_per_study,
                "max_input_tokens_per_run": self.max_input_tokens_per_run,
                "max_output_tokens_per_run": self.max_output_tokens_per_run,
                "max_usd_per_run": self.max_usd_per_run,
            },
        }

    def start_study(self) -> None:
        """Reset per-study counters (call once per study)."""
        self.calls_study = 0

    # -- budgets -------------------------------------------------------------------
    def _budget_ok(self) -> bool:
        if self.calls_run >= self.max_calls_per_run:
            return self._skip("max_calls_per_run")
        if self.calls_study >= self.max_calls_per_study:
            return self._skip("max_calls_per_study")
        if self.in_tokens_run >= self.max_input_tokens_per_run:
            return self._skip("max_input_tokens_per_run")
        if self.out_tokens_run >= self.max_output_tokens_per_run:
            return self._skip("max_output_tokens_per_run")
        if self.usd_run >= self.max_usd_per_run:
            return self._skip("max_usd_per_run")
        return True

    def _skip(self, reason: str) -> bool:
        if not self._budget_skipped:
            self._log("llm_budget_exceeded", reason=reason)
        self._budget_skipped = True
        return False

    def _account(self, usage) -> None:
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        self.in_tokens_run += in_tok
        self.out_tokens_run += out_tok
        pin, pout = _PRICE_PER_MTOK.get(self.model, _DEFAULT_PRICE)
        self.usd_run += in_tok / 1e6 * pin + out_tok / 1e6 * pout

    # -- the call ------------------------------------------------------------------
    def complete_structured(
        self,
        *,
        stage: str,
        prompt_version: str,
        context_version: str,
        context_hash: str,
        system: str,
        user: str,
        schema: Type[T],
        study_id: str,
        snippet_dir: Optional[Path] = None,
        max_tokens: int = 12000,
    ) -> Optional[T]:
        """Run one structured call. Returns a validated ``schema`` instance, or ``None``.

        ``None`` covers every degraded path: disabled, no SDK, no key, budget exhausted, cache-miss
        with a failed/ malformed response. The caller treats ``None`` as "no LLM contribution".
        """
        if stage not in self.stages:
            return None
        if not self.enabled:
            return None

        cache_key = Cache.make_key(self.model, prompt_version, context_version,
                                   context_hash, schema.__name__)

        cached = self._cache.get("llm", cache_key)
        if cached is not None:
            try:
                parsed = schema.model_validate(cached["parsed_response"])
            except (ValidationError, KeyError, TypeError):
                parsed = None
            self._write_artifact(snippet_dir, study_id, stage, prompt_version, context_version,
                                 context_hash, cache_key, parsed, cached.get("raw_response"),
                                 cached.get("token_usage", {}), cache_hit=True)
            return parsed

        if not self.available:
            return None
        if not self._budget_ok():
            return None

        try:
            parsed, raw_text, usage = self._invoke(system, user, schema, max_tokens)
        except Exception as exc:  # noqa: BLE001 - never let the LLM abort the run
            self._log("llm_call_error", stage=stage, error=str(exc))
            return None

        self.calls_run += 1
        self.calls_study += 1
        if usage is not None:
            self._account(usage)

        if parsed is None:
            self._log("llm_malformed_response", stage=stage)
            return None

        token_usage = {
            "input_tokens": int(getattr(usage, "input_tokens", 0) or 0) if usage else 0,
            "output_tokens": int(getattr(usage, "output_tokens", 0) or 0) if usage else 0,
        }
        token_usage["total_tokens"] = token_usage["input_tokens"] + token_usage["output_tokens"]
        self._cache.set("llm", cache_key, {
            "parsed_response": parsed.model_dump(),
            "raw_response": raw_text,
            "token_usage": token_usage,
        })
        self._write_artifact(snippet_dir, study_id, stage, prompt_version, context_version,
                             context_hash, cache_key, parsed, raw_text, token_usage,
                             cache_hit=False)
        return parsed

    def tool_turn(self, system: str, messages: list, tools: list, max_tokens: int = 8000):
        """One budgeted tool-use turn for the agentic planner. Returns the raw response or None.

        Unlike :meth:`complete_structured` (cached, schema-validated single shot), this is a live
        step in an agent loop, so it is not cached — but it is budgeted (counts against the same
        per-run/study call + token + USD ceilings).

        Resilience: a transient API failure (rate limit, overload, 5xx, network blip) is retried
        with exponential backoff up to ``tool_turn_max_retries`` times rather than aborting the
        loop; a non-transient error (auth, bad request) gives up immediately. The reason for a
        ``None`` return is recorded in ``self.last_turn_status`` (budget | unavailable | error) so
        the caller can tell a retryable stop from a hard one.
        """
        if not self.available:
            self.last_turn_status = "unavailable"
            return None
        if not self._budget_ok():
            self.last_turn_status = "budget"
            return None
        self.last_turn_status = "ok"
        attempts = max(1, self.tool_turn_max_retries + 1)
        for attempt in range(attempts):
            try:
                client = self._ensure_client()
                kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                              messages=messages, tools=tools)
                try:
                    resp = client.messages.create(
                        **kwargs, thinking={"type": "adaptive"},
                        output_config={"effort": self.effort})
                except TypeError:
                    resp = client.messages.create(**kwargs)
            except Exception as exc:  # noqa: BLE001
                transient = _is_transient(exc)
                self._log("llm_tool_turn_error", error=str(exc), attempt=attempt + 1,
                          transient=transient)
                if transient and attempt < attempts - 1:
                    delay = min(self.tool_turn_backoff_cap,
                                self.tool_turn_backoff_base * (2 ** attempt))
                    self._sleep(delay)
                    continue
                self.last_turn_status = "error"
                return None
            self.calls_run += 1
            self.calls_study += 1
            if getattr(resp, "usage", None) is not None:
                self._account(resp.usage)
            return resp
        self.last_turn_status = "error"
        return None

    def _invoke(self, system: str, user: str, schema: Type[T], max_tokens: int):
        """Make the live Claude call. Prefers messages.parse; falls back to create+json_schema."""
        client = self._ensure_client()
        messages = [{"role": "user", "content": user}]
        # Preferred path: SDK structured-output parse helper.
        if hasattr(client.messages, "parse"):
            kwargs = dict(model=self.model, max_tokens=max_tokens, system=system,
                          messages=messages, output_format=schema)
            try:
                resp = client.messages.parse(
                    **kwargs, thinking={"type": "adaptive"},
                    output_config={"effort": self.effort})
            except TypeError:
                resp = client.messages.parse(**kwargs)
            parsed = getattr(resp, "parsed_output", None)
            raw_text = parsed.model_dump_json() if parsed is not None else None
            return parsed, raw_text, getattr(resp, "usage", None)

        # Fallback: constrain via output_config.format and validate the returned JSON text.
        resp = client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages,
            output_config={"format": {"type": "json_schema", "schema": schema.model_json_schema()}},
        )
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), "")
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError:
            parsed = None
        return parsed, text, getattr(resp, "usage", None)

    def _ensure_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    # -- provenance ----------------------------------------------------------------
    def _write_artifact(self, snippet_dir, study_id, stage, prompt_version, context_version,
                        context_hash, request_hash, parsed, raw_response, token_usage, *, cache_hit):
        if not snippet_dir:
            return
        artifact = {
            "model": self.model,
            "stage": stage,
            "prompt_version": prompt_version,
            "context_version": context_version,
            "request_hash": request_hash,
            "context_hash": context_hash,
            "cache_hit": cache_hit,
            "token_usage": token_usage,
            "parsed_response": parsed.model_dump() if parsed is not None else None,
            "raw_response": raw_response,
        }
        try:
            d = Path(snippet_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"llm_{stage}.json").write_text(
                json.dumps(artifact, indent=2, default=str), encoding="utf-8")
        except OSError:
            pass

    def _log(self, event: str, **fields) -> None:
        if self.log is not None:
            try:
                self.log.log(event=event, **fields)
            except Exception:  # noqa: BLE001
                pass
