"""Configuration loading, validation, and hashing.

Deterministic: loads curated vocabularies, approved sources, query templates, relevance
rules, and LLM/test config from YAML. Computes a stable hash over the effective config so
every run records exactly which configuration produced it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

CONFIG_FILES = {
    "concepts": "concepts.yaml",
    "sources": "sources.yaml",
    "query_plan": "query_plan.yaml",
    "relevance_rules": "relevance_rules.yaml",
    "llm": "llm_query_expansion.yaml",
    "test_seeds": "test_seeds.yaml",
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
    concepts: dict[str, Any]
    sources: dict[str, Any]
    query_plan: dict[str, Any]
    relevance_rules: dict[str, Any]
    llm: dict[str, Any]
    test_seeds: dict[str, Any]
    config_hash: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.config_hash = self._compute_hash()

    # -- convenience accessors -----------------------------------------------------
    @property
    def vocabulary_version(self) -> str:
        return str(self.concepts.get("version", "unknown"))

    @property
    def outputs_dir(self) -> Path:
        return self.base_dir / "outputs"

    def concept_terms(self, concept: str) -> list[str]:
        node = self.concepts.get("concepts", {}).get(concept)
        if node is None:
            raise ConfigError(f"Unknown concept bucket: {concept!r}")
        return list(node.get("terms", []))

    def negative_signals(self) -> list[str]:
        return list(self.concepts.get("negative_signals", []))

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

    def source_defaults(self) -> dict[str, Any]:
        return dict(self.sources.get("defaults", {}))

    # -- LLM accessors -------------------------------------------------------------
    def llm_feature_enabled(self, feature: str) -> bool:
        """Whether an LLM feature (e.g. ``"query_expansion"``) is enabled in config."""
        node = self.llm.get("features", {}).get(feature, {})
        return bool(node.get("enabled", False))

    def llm_model_config(self) -> dict[str, Any]:
        return dict(self.llm.get("model", {}))

    def llm_budget(self) -> dict[str, Any]:
        return dict(self.llm.get("budget", {}))

    def exemplar_titles(self, limit: Optional[int] = None) -> list[str]:
        """Confirmed-study titles used as in-context-learning examples for query expansion."""
        items = self.llm.get("exemplar_studies", []) or []
        titles: list[str] = []
        for it in items:
            if isinstance(it, dict) and it.get("title"):
                titles.append(str(it["title"]).strip())
            elif isinstance(it, str) and it.strip():
                titles.append(it.strip())
        if limit is None:
            limit = int(self.llm_budget().get("max_exemplars", 40))
        return titles[:limit]

    @property
    def llm_prompt_version(self) -> str:
        return str(self.llm.get("prompt_version", "v0"))

    @property
    def llm_api_key_env(self) -> str:
        return str(self.llm_model_config().get("api_key_env", "ANTHROPIC_API_KEY"))

    # -- hashing -------------------------------------------------------------------
    def _compute_hash(self) -> str:
        payload = {
            key: getattr(self, key)
            for key in ("concepts", "sources", "query_plan", "relevance_rules", "llm")
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _validate(cfg: Config) -> None:
    """Structural validation that fails fast with actionable messages."""
    if not cfg.concepts.get("concepts"):
        raise ConfigError("concepts.yaml must define a 'concepts' mapping")
    for required in ("tcell", "perturbation", "phenotype"):
        if required not in cfg.concepts["concepts"]:
            raise ConfigError(f"concepts.yaml is missing the {required!r} bucket")

    if not cfg.sources.get("sources"):
        raise ConfigError("sources.yaml must define a 'sources' mapping")
    if not cfg.enabled_sources():
        raise ConfigError("No sources are enabled in sources.yaml")

    families = cfg.query_plan.get("families")
    if not families:
        raise ConfigError("query_plan.yaml must define at least one family")
    known_concepts = set(cfg.concepts["concepts"].keys())
    for fam in families:
        if "id" not in fam or "concepts" not in fam:
            raise ConfigError(f"Query family is missing 'id' or 'concepts': {fam!r}")
        unknown = set(fam["concepts"]) - known_concepts
        if unknown:
            raise ConfigError(
                f"Query family {fam['id']!r} references unknown concepts: {sorted(unknown)}"
            )


def load_config(base_dir: str | Path) -> Config:
    """Load and validate all config files under ``base_dir/config``.

    ``base_dir`` is the package root (the directory containing ``config/`` and ``outputs/``).
    """
    base = Path(base_dir).resolve()
    config_dir = base / "config"
    loaded = {key: _load_yaml(config_dir / fname) for key, fname in CONFIG_FILES.items()}

    # Optional in-context-learning exemplars, kept in their own file (regenerable) and merged
    # into the llm config so the config hash covers them.
    ex_path = config_dir / "exemplar_studies.yaml"
    if ex_path.exists():
        ex = yaml.safe_load(ex_path.read_text(encoding="utf-8")) or {}
        items = ex.get("exemplar_studies", ex) if isinstance(ex, dict) else ex
        loaded["llm"] = {**loaded["llm"], "exemplar_studies": items or []}

    cfg = Config(base_dir=base, **loaded)
    _validate(cfg)
    return cfg


def default_base_dir() -> Path:
    """The package root, inferred from this file's location (src/discovery_agent/config.py)."""
    return Path(__file__).resolve().parents[2]
