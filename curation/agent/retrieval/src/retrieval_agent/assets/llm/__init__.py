"""LLM resolver layer for the asset waterfall.

An advisory, config-gated, candidate-producer add-on to the deterministic asset waterfall. LLM
stages consume a deterministic, versioned context bundle and emit structured outputs validated
against stage-specific Pydantic schemas; their candidates flow through the same dedup / evidence /
validation machinery as every deterministic resolver and never override validated high-confidence
deterministic outputs unless explicitly configured.
"""

from __future__ import annotations

from .classify import classify_assets
from .client import LLMClient
from .planner import run_planner

__all__ = ["LLMClient", "classify_assets", "run_planner"]
