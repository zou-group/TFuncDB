"""Expand a GEO Series (GSE) into its per-sample (GSM) supplementary files.

The accession miner surfaces a GEO Series as one pointer and the legacy fetcher grabs the
series-level ``GSE…_RAW.tar`` — but that archive often holds only aggregate matrices, while the
real per-sample raw files live as separate GSM records (e.g. GSE193736 lists 44 GSM samples whose
files are not in the series RAW.tar). This expander enumerates the samples and their supplementary
files via GEO's SOFT text endpoint, then either lists them or downloads them, per config:

- ``mode: inventory`` (default) — emit one *pointer* asset per sample file (URL + role, no bytes),
  so the curated INDEX shows the full data inventory without pulling potentially many GB.
- ``mode: full`` — additionally download each file (size-capped; oversized ones stay pointers),
  validated like any other artifact.

Deterministic (no LLM). GEO serves its FTP paths over HTTPS too, so we rewrite ``ftp://`` →
``https://`` (the cluster blocks outbound FTP).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url
from .validation import validate_file

_GSE_RE = re.compile(r"\bGSE\d+\b", re.IGNORECASE)
_SAMPLE_HDR_RE = re.compile(r"\^SAMPLE\s*=\s*(GSM\d+)", re.IGNORECASE)
_SUPPL_RE = re.compile(r"!Sample_supplementary_file(?:_\d+)?\s*=\s*(\S+)", re.IGNORECASE)
# BioProject / SRA accession a Series links its raw reads to (for the ENA expander).
_SRA_LINK_RE = re.compile(r"\b(PRJNA\d+|PRJEB\d+|PRJDB\d+|SRP\d+|ERP\d+)\b", re.IGNORECASE)
_ACC_BASE = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
# Extension -> role (same coarse mapping the repo fetcher uses).
_EXT_TYPE = {
    "h5ad": "sc_count_matrix", "loom": "sc_count_matrix", "mtx": "sc_count_matrix",
    "h5": "sc_count_matrix", "csv": "processed_data_accession", "tsv": "processed_data_accession",
    "txt": "processed_data_accession", "gz": "raw_data_accession", "tar": "raw_data_accession",
    "bam": "raw_data_accession", "fastq": "raw_data_accession", "cel": "raw_data_accession",
}


def _ftp_to_https(url: str) -> str:
    return re.sub(r"^ftp://ftp\.ncbi\.nlm\.nih\.gov", "https://ftp.ncbi.nlm.nih.gov", url, flags=re.I)


def _role_for(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if name.lower().endswith((".csv.gz", ".tsv.gz", ".txt.gz", ".mtx.gz")):
        return "processed_data_accession"
    return _EXT_TYPE.get(ext, "raw_data_accession")


class GEOSeriesExpander:
    def __init__(self, cfg, http, log) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get(
            "geo_expand", {}) or {}
        self.enabled = bool(opts.get("enabled", True))
        self.mode = str(opts.get("mode", "inventory")).lower()       # inventory | full
        self.max_samples = int(opts.get("max_samples", 300))
        self.max_files = int(opts.get("max_files", 500))
        self.max_file_bytes = int(opts.get("max_file_bytes", 250 * 1024 * 1024))
        self.raw_root = Path(cfg.outputs_dir) / "raw"
        self.http = http
        self.log = log

    def expand(self, study_id: str, article_id: str, assets: Iterable[ResearchAsset],
               accessions: Optional[Iterable[str]] = None) -> list[ResearchAsset]:
        if not self.enabled or self.mode not in ("inventory", "full"):
            return []
        series = self._series_ids(assets, accessions)
        if not series:
            return []
        out: list[ResearchAsset] = []
        n_files = 0
        for gse in series:
            try:
                pairs = self._series_sample_files(gse)   # one bulk request per series
            except Exception as exc:  # noqa: BLE001 - never abort the manifest
                self._log("geo_series_error", series=gse, error=str(exc))
                continue
            n_samples = len({g for g, _ in pairs})
            self._log("geo_series_samples", series=gse, n_samples=n_samples, n_files=len(pairs))
            for gsm, url in pairs[: self.max_files]:
                if n_files >= self.max_files:
                    self._log("geo_expand_capped", series=gse, max_files=self.max_files)
                    break
                out.append(self._make(study_id, article_id, gse, gsm, url))
                n_files += 1
            # Surface the linked BioProject/SRA so the ENA expander can list the raw reads
            # (the per-sample GEO files are usually just NONE — the reads live in SRA).
            link = self._series_sra_link(gse)
            if link:
                out.append(self._sra_pointer(article_id, gse, link))
        if out:
            downloaded = sum(1 for a in out if a.local_path)
            self._log("geo_expanded", n_series=len(series), n_assets=len(out),
                      downloaded=downloaded, mode=self.mode)
        return out

    # -- enumeration ---------------------------------------------------------------
    def _series_ids(self, assets, accessions) -> list[str]:
        seen: list[str] = []
        hay = list(accessions or [])
        for a in assets:
            hay += [a.accession or "", a.url or "", a.label or ""]
        for h in hay:
            for m in _GSE_RE.findall(h or ""):
                gse = m.upper()
                if gse not in seen:
                    seen.append(gse)
        return seen

    def _series_sample_files(self, gse: str) -> list[tuple]:
        """All (GSM, file_url) pairs for a series via a SINGLE ``targ=gsm`` SOFT request.

        One request returns every sample record, so we avoid 1-request-per-sample (which NCBI
        rate-limits). Samples with ``= NONE`` (raw reads only in SRA) contribute nothing.
        """
        params = {"acc": gse, "targ": "gsm", "form": "text", "view": "brief"}
        text, _ = self.http.get_text(_ACC_BASE, params=params, namespace="geo_soft")
        out: list[tuple] = []
        seen: set = set()
        cur: Optional[str] = None
        for line in (text or "").splitlines():
            hdr = _SAMPLE_HDR_RE.match(line.strip())
            if hdr:
                cur = hdr.group(1).upper()
                continue
            m = _SUPPL_RE.match(line.strip())
            if m and cur:
                url = _ftp_to_https(m.group(1).strip())
                if url.lower().startswith("http") and (cur, url) not in seen:
                    seen.add((cur, url))
                    out.append((cur, url))
        return out

    def _series_sra_link(self, gse: str) -> Optional[str]:
        """The BioProject/SRA accession a Series links to (from its self SOFT), if any."""
        params = {"acc": gse, "targ": "self", "form": "text", "view": "brief"}
        text, _ = self.http.get_text(_ACC_BASE, params=params, namespace="geo_soft")
        for line in (text or "").splitlines():
            if "series_relation" in line.lower():
                m = _SRA_LINK_RE.search(line)
                if m:
                    return m.group(1).upper()
        return None

    def _sra_pointer(self, article_id, gse, acc) -> ResearchAsset:
        url = f"https://www.ncbi.nlm.nih.gov/bioproject/{acc}"
        return ResearchAsset(
            asset_id=asset_id_for(article_id, "raw_data_accession", acc),
            parent_article_id=article_id, label=f"{acc} (raw reads — see SRA/ENA)",
            asset_type="raw_data_accession", url=url, source="geo", accession=acc,
            access_status="open", confidence=0.7, failure_reason="raw reads in SRA; see ENA expander",
            evidence=[AssetEvidence(source="geo", detail=f"{gse} BioProject {acc}",
                                    locator=f"geo:{gse}", url=url, confidence=0.7)])

    # -- asset creation ------------------------------------------------------------
    def _make(self, study_id, article_id, gse, gsm, url) -> ResearchAsset:
        name = url.rsplit("/", 1)[-1]
        atype = _role_for(name)
        cu = canonical_url(url)
        asset = ResearchAsset(
            asset_id=asset_id_for(article_id, atype, cu or url),
            parent_article_id=article_id, label=name, asset_type=atype, url=url,
            source="geo", file_type=(name.rsplit(".", 1)[-1].lower() if "." in name else None),
            accession=gsm, access_status="open", confidence=0.8, canonical_url=cu,
            evidence=[AssetEvidence(source="geo", detail=f"GEO {gse} sample {gsm}",
                                    locator=f"geo:{gse}/{gsm}", url=url, confidence=0.8)],
        )
        if self.mode == "inventory":
            asset.failure_reason = "listed (inventory mode; not downloaded)"
            return asset
        # full mode: download (size-capped).
        dest = self.raw_root / study_id / f"geo_{gsm}__{name}"
        if dest.exists() and dest.stat().st_size > 0:
            self._finalize(asset, dest)
            return asset
        result = self.http.download(url, dest)
        if not result.get("ok"):
            asset.validated = False
            asset.failure_reason = result.get("failure_reason")
            self._log("geo_file_failed", sample=gsm, name=name, reason=result.get("failure_reason"))
            return asset
        size = result.get("file_size")
        if size is not None and size > self.max_file_bytes:
            asset.size_bytes = size
            asset.failure_reason = (f"not_kept: {size} bytes > max_file_bytes "
                                    f"({self.max_file_bytes})")
            Path(result["local_path"]).unlink(missing_ok=True)
            return asset
        self._finalize(asset, Path(result["local_path"]), sha=result.get("sha256"), size=size)
        return asset

    @staticmethod
    def _finalize(asset, path: Path, sha=None, size=None) -> None:
        asset.local_path = str(path)
        res = validate_file(path, declared_type=asset.file_type)
        asset.validated = res.validated
        asset.checksum = res.checksum or sha
        asset.size_bytes = res.size_bytes if res.size_bytes is not None else size
        if res.detected_type:
            asset.file_type = res.detected_type
        if not res.validated:
            asset.failure_reason = res.failure_reason

    def _log(self, event: str, **fields) -> None:
        try:
            self.log.log(event=event, **fields)
        except Exception:  # noqa: BLE001
            pass
