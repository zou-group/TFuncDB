"""Thin Anthropic client wrapper with caching and budget tracking.

Uses the official Anthropic Python SDK. The SDK is an optional dependency (``pip install
.[llm]``); importing this module without it is fine — the import is deferred until a call is
actually made, so the deterministic path never requires ``anthropic``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..cache import Cache
from ..logging_utils import JsonlLogger


class LLMBudgetExceeded(RuntimeError):
    """Raised when a configured token/cost cap would be exceeded."""


@dataclass
class LLMUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0


@dataclass
class LLMClient:
    """Wraps the Anthropic Messages API with caching, logging, and budget enforcement."""

    model: str
    api_key_env: str = "ANTHROPIC_API_KEY"
    max_tokens: int = 4096
    thinking: str = "adaptive"
    effort: str = "medium"
    prompt_version: str = "v0"
    cache: Optional[Cache] = None
    decision_log: Optional[JsonlLogger] = None
    max_tokens_budget: Optional[int] = None
    # Server-side prompt caching of the (large, repeated) system block. The relevance classifier
    # resends the same system prompt + calibration exemplars on every batch, so caching it cuts
    # input cost to the cached rate on all batches after the first.
    cache_system_prompt: bool = True
    usage: LLMUsage = field(default_factory=LLMUsage)
    _client: Any = field(default=None, init=False, repr=False)

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic  # noqa: WPS433 (deferred optional import)
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "The Anthropic SDK is required for LLM features. "
                    "Install with: pip install '.[llm]'"
                ) from exc
            # Resolves ANTHROPIC_API_KEY (or the configured env var) automatically.
            self._client = anthropic.Anthropic()
        return self._client

    def complete_json(
        self,
        system: str,
        user: str,
        cache_namespace: str = "llm",
        cache_parts: tuple = (),
    ) -> dict[str, Any]:
        """Run one Messages request and return the parsed first text block as JSON-ish text.

        Results are cached on (model, prompt_version, system, user, *cache_parts) so identical
        expansions are never regenerated. Returns ``{"text": <response text>}``.
        """
        key = None
        if self.cache is not None:
            key = self.cache.make_key(
                self.model, self.prompt_version, system, user, *cache_parts
            )
            cached = self.cache.get(cache_namespace, key)
            if cached is not None:
                self._log(cache_hit=True, cache_parts=cache_parts)
                return cached

        if self.max_tokens_budget is not None and self.usage.input_tokens >= self.max_tokens_budget:
            raise LLMBudgetExceeded(
                f"Input token budget {self.max_tokens_budget} reached for model {self.model}"
            )

        client = self._ensure_client()
        system_field: Any = system
        if self.cache_system_prompt and system:
            system_field = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_field,
            "messages": [{"role": "user", "content": user}],
        }
        if self.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        response = client.messages.create(**kwargs)
        text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")

        self.usage.calls += 1
        self.usage.input_tokens += getattr(response.usage, "input_tokens", 0)
        self.usage.output_tokens += getattr(response.usage, "output_tokens", 0)

        result = {"text": text}
        if self.cache is not None and key is not None:
            self.cache.set(cache_namespace, key, result)
        self._log(cache_hit=False, cache_parts=cache_parts)
        return result

    def _log(self, **fields: Any) -> None:
        if self.decision_log is not None:
            self.decision_log.log(
                event="llm_call",
                model=self.model,
                prompt_version=self.prompt_version,
                usage=self.usage.__dict__,
                **fields,
            )
