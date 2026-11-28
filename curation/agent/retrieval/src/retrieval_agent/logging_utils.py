"""Structured logging for auditability.

Two surfaces, mirroring the discovery agent:
- a standard Python logger for human-readable console output, and
- a :class:`JsonlLogger` that appends machine-readable records (one JSON object per line) for
  resolution, enumeration, licensing, fetch, checksum, and Docling events.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def get_logger(name: str = "retrieval_agent", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger


class JsonlLogger:
    """Append-only JSON-lines log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, **fields: Any) -> None:
        fields.setdefault("ts", datetime.now(timezone.utc).isoformat())
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(fields, default=str) + "\n")
