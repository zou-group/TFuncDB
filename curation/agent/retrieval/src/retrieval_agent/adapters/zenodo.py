"""Zenodo adapter (Phase-2 stub). Would enumerate record files via the Zenodo REST API."""

from __future__ import annotations

from ._stub import StubAdapter


class ZenodoAdapter(StubAdapter):
    repo_hint = "zenodo"
