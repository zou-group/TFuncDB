"""Declarative PublisherRegistry: match a study to a publisher and generate candidate
supplement URLs / HTML hints from data (config/publisher_registry.yaml).

This generalizes the previously hard-coded Elsevier CDN logic into a table-driven resolver:
matching is by DOI prefix and/or host substrings, and supplement discovery is described by
``supplement_strategies`` (e.g. the Elsevier ``pii_mmc_cdn`` template or the PLOS file
template). The registry itself never touches the network — it only *generates* candidate URLs;
the waterfall resolver HEAD-probes them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

# Elsevier PII: "S" + 15 digits + check char.
_PII_RE = re.compile(r"(S\d{15}[\dX])", re.IGNORECASE)


@dataclass
class PublisherEntry:
    name: str
    raw: dict[str, Any]

    @property
    def supplement_strategies(self) -> list[dict[str, Any]]:
        return list(self.raw.get("supplement_strategies", []) or [])

    @property
    def link_hints(self) -> list[str]:
        return list((self.raw.get("html") or {}).get("link_hints", []) or [])

    @property
    def license_default(self) -> Optional[str]:
        return self.raw.get("license_default")

    def candidate_supplement_urls(self, *, doi: Optional[str] = None,
                                  pii: Optional[str] = None) -> list[dict[str, Any]]:
        """Generate (url, ext) candidate descriptors from this entry's strategies.

        Returns a flat list of ``{"url", "ext", "strategy", "index"}`` to be probed. For
        ``pii_mmc_cdn`` we emit mmc{N}.{ext} across the configured extensions; the resolver
        stops after the configured consecutive misses.
        """
        out: list[dict[str, Any]] = []
        for strat in self.supplement_strategies:
            stype = strat.get("type")
            if stype == "pii_mmc_cdn" and pii:
                base = strat.get("cdn_base", "https://ars.els-cdn.com/content/image/1-s2.0-")
                exts = strat.get("extensions", ["xlsx", "pdf", "zip"])
                for n in range(1, int(strat.get("mmc_max", 16)) + 1):
                    for ext in exts:
                        out.append({"url": f"{base}{pii}-mmc{n}.{ext}", "ext": ext,
                                    "strategy": stype, "index": n})
            elif stype == "plos_file_template" and doi:
                tmpl = strat.get("url_template", "")
                for n in range(1, int(strat.get("max_n", 20)) + 1):
                    out.append({"url": tmpl.format(doi=doi, n=n), "ext": None,
                                "strategy": stype, "index": n})
        return out

    def strategy_stop_after(self) -> int:
        for strat in self.supplement_strategies:
            if "stop_after_consecutive_misses" in strat:
                return int(strat["stop_after_consecutive_misses"])
        return 2


class PublisherRegistry:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data or {}
        self._publishers = self.data.get("publishers", {}) or {}

    @classmethod
    def from_config(cls, cfg) -> "PublisherRegistry":
        return cls(getattr(cfg, "publisher_registry", {}) or {})

    def match(self, *, doi: Optional[str] = None, urls: Optional[list[str]] = None
              ) -> Optional[PublisherEntry]:
        """Return the publisher entry matching a DOI prefix or any of ``urls``' hosts."""
        doi_l = (doi or "").lower()
        hosts = " ".join((u or "").lower() for u in (urls or []))
        for name, raw in self._publishers.items():
            match = raw.get("match", {}) or {}
            for prefix in match.get("doi_prefixes", []) or []:
                if doi_l.startswith(prefix.lower().rstrip("/") + "/") or doi_l.startswith(prefix.lower()):
                    return PublisherEntry(name, raw)
            for sub in match.get("host_substrings", []) or []:
                if sub.lower() in hosts:
                    return PublisherEntry(name, raw)
        return None

    @staticmethod
    def extract_pii(*candidates: Optional[str]) -> Optional[str]:
        """Find an Elsevier PII in any candidate URL/string."""
        for c in candidates:
            if not c:
                continue
            m = _PII_RE.search(c)
            if m:
                return m.group(1).upper()
        return None
