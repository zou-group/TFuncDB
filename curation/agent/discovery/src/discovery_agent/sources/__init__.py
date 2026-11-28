"""Source adapters. Each implements the common :class:`~discovery_agent.sources.base.Source` interface."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config
    from ..cache import Cache
    from ..logging_utils import JsonlLogger
    from .base import Source


def load_source(name: str, cfg: "Config", cache: "Cache", search_log: "JsonlLogger") -> "Source":
    """Instantiate a source adapter from its ``adapter`` dotted path in sources.yaml."""
    source_cfg = cfg.source_config(name)
    spec = source_cfg.get("adapter")
    if not spec:
        raise ValueError(f"Source {name!r} has no 'adapter' configured")
    module_path, _, class_name = spec.partition(":")
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(name=name, cfg=cfg, cache=cache, search_log=search_log)
