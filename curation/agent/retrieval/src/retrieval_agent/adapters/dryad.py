"""Dryad adapter (Phase-2 stub). Would enumerate dataset files via the Dryad API."""

from __future__ import annotations

from ._stub import StubAdapter


class DryadAdapter(StubAdapter):
    repo_hint = "datadryad"
