"""Download supplement / source-data / figure files that were discovered but left as URL pointers.

The JATS resolver and landing-page harvester surface supplements (e.g. a Nature MOESM file, a PMC
``…-supplement-Data_File_S1.xlsx``, a journal's "Data File S2") as :class:`ResearchAsset`s with a
concrete download URL — but nothing in the deterministic waterfall actually pulls those bytes
(Zenodo deposits, GEO/SRA samples, and publisher-registry probes each have their own fetcher; plain
supplement URLs fell through the cracks). This fetcher closes that gap: for every byte-valued asset
that has an ``http(s)`` URL and no local file yet, it downloads to ``outputs/raw`` so the bytes
validate like any other artifact. Requests go through the shared HttpClient.

Deterministic and guarded: a gated URL that returns an HTML interstitial simply fails validation
(downstream) and the asset stays a gap for the LLM planner to recover by another route.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

from .models import ResearchAsset
from .normalize import filename_from_url

# Roles whose value is the file bytes (mirror of completeness._BYTES_REQUIRED_TYPES, minus the
# pointer-y "table" which we never have a standalone URL for here).
_FETCH_TYPES = frozenset({"supplement", "source_data", "extended_data", "key_resources", "methods",
                          "figure"})


class SupplementFetcher:
    def __init__(self, cfg, http, log, raw_root: Path) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get(
            "supplement_fetch", {}) or {}
        self.enabled = bool(opts.get("enabled", True))
        self.max_files = int(opts.get("max_files", 40))
        self.max_file_bytes = int(opts.get("max_file_bytes", 100 * 1024 * 1024))
        self.http = http
        self.log = log
        self.raw_root = Path(raw_root)

    def fetch(self, study_id: str, assets: Iterable[ResearchAsset]) -> list[ResearchAsset]:
        """Download outstanding byte-valued supplement assets in place. Returns those attempted."""
        if not self.enabled:
            return []
        attempted: list[ResearchAsset] = []
        n_ok = 0
        for a in list(assets):
            if a.asset_type not in _FETCH_TYPES or a.local_path:
                continue
            url = a.url or ""
            if not url.lower().startswith("http"):
                continue
            if n_ok >= self.max_files:
                self._log("supplement_fetch_capped", max_files=self.max_files)
                break
            # Size guard via HEAD: record oversized files as concrete pointers, don't auto-pull.
            try:
                meta = self.http.head(url)
            except Exception:  # noqa: BLE001
                meta = {}
            size = meta.get("content_length")
            if size and int(size) > self.max_file_bytes:
                a.failure_reason = f"not_downloaded: {size} bytes > max_file_bytes ({self.max_file_bytes})"
                self._log("supplement_skipped_large", url=url, size=size)
                continue

            fn = filename_from_url(url) or (a.normalized_filename or a.asset_id)
            dest = self.raw_root / study_id / f"supp_{a.asset_id[:12]}__{fn}"
            attempted.append(a)
            if dest.exists() and dest.stat().st_size > 0:
                a.local_path = str(dest)
                n_ok += 1
                continue
            try:
                result = self.http.download(url, dest)
            except Exception as exc:  # noqa: BLE001 - never abort the manifest on a download hiccup
                a.failure_reason = str(exc)
                continue
            if not result.get("ok"):
                a.failure_reason = result.get("failure_reason")
                self._log("supplement_fetch_failed", url=url, reason=result.get("failure_reason"))
                continue
            a.local_path = result["local_path"]
            if result.get("sha256"):
                a.checksum = result["sha256"]
            if result.get("file_size") is not None:
                a.size_bytes = result["file_size"]
            n_ok += 1
        if attempted:
            self._log("supplements_fetched", n_attempted=len(attempted), n_downloaded=n_ok)
        return attempted

    def _log(self, event: str, **fields) -> None:
        try:
            self.log.log(event=event, **fields)
        except Exception:  # noqa: BLE001
            pass
