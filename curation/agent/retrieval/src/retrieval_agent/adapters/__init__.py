"""Source adapters. Each implements the common :class:`~retrieval_agent.adapters.base.Adapter`."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from ..config import Config
    from ..logging_utils import JsonlLogger
    from .base import Adapter, HttpClient


def load_adapter(name: str, cfg: "Config", http: "HttpClient", log: "JsonlLogger") -> "Adapter":
    """Instantiate an adapter from its ``adapter`` dotted path in sources.yaml."""
    source_cfg = cfg.source_config(name)
    spec = source_cfg.get("adapter")
    if not spec:
        raise ValueError(f"Source {name!r} has no 'adapter' configured")
    module_path, _, class_name = spec.partition(":")
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(name=name, cfg=cfg, http=http, log=log)
