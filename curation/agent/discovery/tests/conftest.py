"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from discovery_agent.config import default_base_dir, load_config


@pytest.fixture(scope="session")
def base_dir() -> Path:
    return default_base_dir()


@pytest.fixture()
def cfg(base_dir):
    return load_config(base_dir)
