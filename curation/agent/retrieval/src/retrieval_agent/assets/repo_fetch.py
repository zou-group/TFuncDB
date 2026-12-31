"""Expand + fetch open data-repository deposits (Zenodo today) into concrete file assets.

The accession miner and JATS resolver surface a deposit as a single opaque pointer (e.g. the DOI
``10.5281/zenodo.7062819``). That pointer is not directly downloadable and never becomes a
validated asset. ``RepositoryFetcher`` resolves the deposit through the repository's own API,
emits one :class:`ResearchAsset` per contained file with a direct HTTPS download URL, and streams
the bytes to ``outputs/raw`` so they validate like any other fetched artifact.

This is a deterministic resolver (no LLM): repository IDs are mined deterministically; here we just
expand them. Zenodo is implemented; Figshare/Dryad share the same shape and are easy follow-ons.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from ..checksums import file_id_for  # noqa: F401  (parity with fetch.py id derivation)
from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url
from .validation import validate_file

# Map a file extension to the most specific role we can claim without reading the file.
_EXT_TYPE = {
    "h5ad": "sc_count_matrix", "loom": "sc_count_matrix", "mtx": "sc_count_matrix",
    "xlsx": "source_data", "xls": "source_data", "csv": "source_data", "tsv": "source_data",
}
# Accession/DOI form ("zenodo.7062819", "10.5281/zenodo.7062819") and URL form
# ("zenodo.org/records/7062819", ".../record/7062819").
_ZENODO_ID_RE = re.compile(r"zenodo\.(\d+)", re.IGNORECASE)
_ZENODO_URL_RE = re.compile(r"zenodo\.org/records?/(\d+)", re.IGNORECASE)


def _zenodo_record_id(asset: ResearchAsset) -> Optional[str]:
    """Extract a Zenodo record id from an asset's accession or URL, else None."""
    for hay in (asset.accession or "", asset.url or "", asset.canonical_url or ""):
        m = _ZENODO_ID_RE.search(hay) or _ZENODO_URL_RE.search(hay)
        if m:
            return m.group(1)
    return None


class RepositoryFetcher:
    def __init__(self, cfg, http, log, raw_root: Path) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get(
            "repository_fetch", {}) or {}
        self.enabled = bool(opts.get("enabled", True))
        self.max_files = int(opts.get("max_files", 25))
        # Skip downloading (but still record as a pointer) files larger than this. Repository
        # deposits can be huge (e.g. a 44 GB raw-data tarball) — we don't auto-pull those.
        self.max_file_bytes = int(opts.get("max_file_bytes", 250 * 1024 * 1024))
        self.api_base = opts.get("zenodo_api", "https://zenodo.org/api/records").rstrip("/")
        self.http = http
        self.log = log
        self.raw_root = Path(raw_root)

    def expand(self, study_id: str, assets: Iterable[ResearchAsset]) -> list[ResearchAsset]:
        """Return new child file assets (downloaded where possible) for any Zenodo deposits."""
        if not self.enabled:
            return []
        out: list[ResearchAsset] = []
        seen_records: set[str] = set()
        n_fetched = 0
        for a in list(assets):
            zid = _zenodo_record_id(a)
            if not zid or zid in seen_records:
                continue
            seen_records.add(zid)
            try:
                files = self._zenodo_files(zid)
            except Exception as exc:  # noqa: BLE001 - never abort the manifest on a repo hiccup
                self._log("repo_expand_error", repository="zenodo", record=zid, error=str(exc))
                continue
            for fmeta in files:
                if n_fetched >= self.max_files:
                    self._log("repo_fetch_capped", record=zid, max_files=self.max_files)
                    break
                child = self._fetch_file(study_id, a.parent_article_id, zid, fmeta)
                if child is not None:
                    out.append(child)
                    n_fetched += int(child.local_path is not None)
        if out:
            self._log("repo_expanded", n_assets=len(out), n_records=len(seen_records))
        return out

    # -- zenodo --------------------------------------------------------------------
    def _zenodo_files(self, record_id: str) -> list[dict]:
        data, _ = self.http.get_json(f"{self.api_base}/{record_id}", namespace="zenodo_api")
        if not isinstance(data, dict):
            return []
        files = data.get("files") or []
        out: list[dict] = []
        for f in files:
            links = f.get("links") or {}
            url = links.get("self") or links.get("download")
            key = f.get("key") or f.get("filename")
            if url and key:
                out.append({"url": url, "key": key, "size": f.get("size")})
        return out

    def _fetch_file(self, study_id, article_id, record_id, fmeta) -> Optional[ResearchAsset]:
        url = fmeta["url"]
        key = fmeta["key"]
        size = fmeta.get("size")
        ext = key.rsplit(".", 1)[-1].lower() if "." in key else None
        atype = _EXT_TYPE.get(ext or "", "processed_data_repo")
        cu = canonical_url(url)
        asset = ResearchAsset(
            asset_id=asset_id_for(article_id, atype, cu or url),
            parent_article_id=article_id,
            label=key, title=None, asset_type=atype, url=url, source="zenodo",
            file_type=ext or "repository", accession=f"zenodo.{record_id}",
            access_status="open", confidence=0.85, canonical_url=cu,
            size_bytes=size, normalized_filename=None,
            evidence=[AssetEvidence(source="zenodo", detail=f"zenodo record {record_id}",
                                    locator=f"zenodo:{record_id}/{key}", url=url, confidence=0.85)],
        )
        # Size guard: record oversized files as concrete (open) pointers but don't auto-download.
        if size is not None and size > self.max_file_bytes:
            asset.failure_reason = f"not_downloaded: {size} bytes > max_file_bytes ({self.max_file_bytes})"
            self._log("repo_file_skipped_large", record=record_id, key=key, size=size)
            return asset
        dest = self.raw_root / study_id / f"zenodo_{record_id}__{key}"
        if dest.exists() and dest.stat().st_size > 0:
            self._finalize(asset, dest)
            return asset
        result = self.http.download(url, dest)
        if not result.get("ok"):
            self._log("repo_file_failed", record=record_id, key=key,
                      reason=result.get("failure_reason"))
            asset.validated = False
            asset.failure_reason = result.get("failure_reason")
            return asset
        self._finalize(asset, Path(result["local_path"]), sha=result.get("sha256"),
                       size=result.get("file_size"))
        self._log("repo_file_ok", record=record_id, key=key, bytes=asset.size_bytes)
        return asset

    @staticmethod
    def _finalize(asset: ResearchAsset, path: Path, sha: Optional[str] = None,
                  size: Optional[int] = None) -> None:
        asset.local_path = str(path)
        if sha:
            asset.checksum = sha
        if size is not None:
            asset.size_bytes = size
        # Validate the downloaded bytes (magic-byte / parseability check).
        res = validate_file(path, declared_type=asset.file_type)
        asset.validated = res.validated
        if res.checksum:
            asset.checksum = res.checksum
        if res.size_bytes is not None:
            asset.size_bytes = res.size_bytes
        if res.detected_type:
            asset.file_type = res.detected_type
        if not res.validated:
            asset.failure_reason = res.failure_reason

    def _log(self, event: str, **fields) -> None:
        try:
            self.log.log(event=event, **fields)
        except Exception:  # noqa: BLE001
            pass
