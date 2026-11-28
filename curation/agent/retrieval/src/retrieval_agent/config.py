"""Configuration loading, validation, and hashing.

Deterministic: loads approved sources/adapters, extraction settings, licensing rules, and test
seeds from YAML. Computes a stable hash over the effective config so each run records exactly
which configuration produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = {
    "sources": "sources.yaml",
    "extraction": "extraction.yaml",
    "licensing_rules": "licensing_rules.yaml",
    "test_seeds": "test_seeds.yaml",
    "publisher_registry": "publisher_registry.yaml",
}


class ConfigError(ValueError):
    """Raised when configuration is missing or structurally invalid."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Missing config file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a mapping at the top level")
    return data


@dataclass
class Config:
    """The effective, validated configuration for a run."""

    base_dir: Path
    sources: dict[str, Any]
    extraction: dict[str, Any]
    licensing_rules: dict[str, Any]
    test_seeds: dict[str, Any]
    publisher_registry: dict[str, Any] = field(default_factory=dict)
    config_hash: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.config_hash = self._compute_hash()

    # -- convenience accessors -----------------------------------------------------
    @property
    def outputs_dir(self) -> Path:
        return self.base_dir / "outputs"

    def defaults(self) -> dict[str, Any]:
        return dict(self.sources.get("defaults", {}))

    def resolvers(self) -> dict[str, Any]:
        return dict(self.sources.get("resolvers", {}))

    def resolver_config(self, name: str) -> dict[str, Any]:
        try:
            return self.sources["resolvers"][name]
        except KeyError as exc:
            raise ConfigError(f"Unknown resolver: {name!r}") from exc

    def enabled_sources(self) -> list[str]:
        return [
            name
            for name, cfg in self.sources.get("sources", {}).items()
            if cfg.get("enabled", False)
        ]

    def source_config(self, name: str) -> dict[str, Any]:
        try:
            return self.sources["sources"][name]
        except KeyError as exc:
            raise ConfigError(f"Unknown source: {name!r}") from exc

    # -- hashing -------------------------------------------------------------------
    def _compute_hash(self) -> str:
        payload = {
            key: getattr(self, key)
            for key in ("sources", "extraction", "licensing_rules", "publisher_registry")
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _validate(cfg: Config) -> None:
    """Structural validation that fails fast with actionable messages."""
    if not cfg.sources.get("sources"):
        raise ConfigError("sources.yaml must define a 'sources' mapping")
    if not cfg.enabled_sources():
        raise ConfigError("No sources are enabled in sources.yaml")
    for name, scfg in cfg.sources["sources"].items():
        if "adapter" not in scfg:
            raise ConfigError(f"Source {name!r} is missing an 'adapter' dotted path")

    if "pdf" not in cfg.extraction:
        raise ConfigError("extraction.yaml must define a 'pdf' section")

    if not isinstance(cfg.licensing_rules.get("licenses"), list):
        raise ConfigError("licensing_rules.yaml must define a 'licenses' list")


def load_config(base_dir: str | Path) -> Config:
    """Load and validate all config files under ``base_dir/config``.

    ``base_dir`` is the package root (the directory containing ``config/`` and ``outputs/``).
    """
    base = Path(base_dir).resolve()
    config_dir = base / "config"
    # publisher_registry is optional: older deployments may not ship it.
    optional = {"publisher_registry"}
    loaded: dict[str, Any] = {}
    for key, fname in CONFIG_FILES.items():
        path = config_dir / fname
        if key in optional and not path.exists():
            loaded[key] = {}
        else:
            loaded[key] = _load_yaml(path)
    cfg = Config(base_dir=base, **loaded)
    _validate(cfg)
    return cfg


def default_base_dir() -> Path:
    """The package root, inferred from this file's location (src/retrieval_agent/config.py)."""
    return Path(__file__).resolve().parents[2]
