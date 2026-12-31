"""Lenient JSON extraction from LLM responses.

Models often wrap JSON in Markdown code fences (```json ... ```) or surround it with a sentence
of prose, even when asked not to. A bare ``json.loads`` then throws and the suggestions are lost.
``extract_json`` recovers the payload from these common shapes.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

_FENCE_OPEN = re.compile(r"^```(?:json|javascript)?\s*", re.IGNORECASE)
_FENCE_CLOSE = re.compile(r"\s*```$")


def extract_json(text: Optional[str]) -> Optional[Any]:
    """Parse JSON from ``text``, tolerating code fences and surrounding prose.

    Returns the decoded object/list, or ``None`` if nothing parseable is found.
    """
    if not text:
        return None
    stripped = text.strip()

    candidates: list[str] = [stripped]
    # 1. Strip a wrapping ```json ... ``` (or plain ```) fence.
    if stripped.startswith("```"):
        inner = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", stripped))
        candidates.append(inner.strip())
    # 2. Fallback: slice from the first opening bracket to the last closing one.
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = stripped.find(opener), stripped.rfind(closer)
        if 0 <= i < j:
            candidates.append(stripped[i : j + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return None
