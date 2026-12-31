"""Expand SRA / BioProject accessions into per-run sequencing files via ENA.

GEO stores only processed matrices; the raw reads for every sample live in SRA (linked from the
GEO Series as a BioProject). ENA mirrors SRA and exposes one tidy ``filereport`` endpoint that
returns every run's FASTQ URLs *and sizes* in a single request — far better than scraping SRA.

Like the GEO expander this has two modes (``assets.ena_expand``):

- ``mode: inventory`` (default) — list every run FASTQ as a pointer (URL + size), no download.
  Raw reads are typically many GB per run, so this is almost always what you want.
- ``mode: full`` — additionally download each file, size-capped.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional

from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url
from .validation import validate_file

# Study/run accessions ENA's filereport accepts. (GSE is handled by the GEO expander.)
_SRA_ACC_RE = re.compile(
    r"\b(?:PRJNA|PRJEB|PRJDB|SRP|ERP|DRP|SRX|ERX|SRR|ERR|DRR|SRS|ERS)\d+\b", re.IGNORECASE)
_FILEREPORT = "https://www.ebi.ac.uk/ena/portal/api/filereport"
_FIELDS = "run_accession,fastq_ftp,fastq_bytes,sample_title,sample_accession"


def _https(url: str) -> str:
    url = url.strip()
    if url.startswith(("http://", "https://")):
        return url
    if url.startswith("ftp://"):
        return "https://" + url[len("ftp://"):]
    return "https://" + url            # ENA gives bare "ftp.sra.ebi.ac.uk/vol1/..." hosts


class ENAExpander:
    def __init__(self, cfg, http, log) -> None:
        opts = ((getattr(cfg, "extraction", {}) or {}).get("assets", {}) or {}).get(
            "ena_expand", {}) or {}
        self.enabled = bool(opts.get("enabled", True))
        self.mode = str(opts.get("mode", "inventory")).lower()
        self.max_files = int(opts.get("max_files", 1000))
        self.max_file_bytes = int(opts.get("max_file_bytes", 5 * 1024 * 1024 * 1024))
        self.raw_root = Path(cfg.outputs_dir) / "raw"
        self.http = http
        self.log = log

    def expand(self, study_id, article_id, assets: Iterable[ResearchAsset],
               accessions: Optional[Iterable[str]] = None) -> list[ResearchAsset]:
        if not self.enabled or self.mode not in ("inventory", "full"):
            return []
        accs = self._sra_accessions(assets, accessions)
        if not accs:
            return []
        out: list[ResearchAsset] = []
        n_files = 0
        for acc in accs:
            try:
                runs = self._filereport(acc)
            except Exception as exc:  # noqa: BLE001 - never abort the manifest
                self._log("ena_filereport_error", accession=acc, error=str(exc))
                continue
            self._log("ena_filereport", accession=acc, n_files=len(runs))
            for run, url, size in runs:
                if n_files >= self.max_files:
                    self._log("ena_expand_capped", accession=acc, max_files=self.max_files)
                    break
                out.append(self._make(study_id, article_id, acc, run, url, size))
                n_files += 1
        if out:
            self._log("ena_expanded", n_accessions=len(accs), n_assets=len(out),
                      downloaded=sum(1 for a in out if a.local_path), mode=self.mode)
        return out

    def _sra_accessions(self, assets, accessions) -> list[str]:
        seen: list[str] = []
        hay = list(accessions or [])
        for a in assets:
            hay += [a.accession or "", a.url or "", a.label or ""]
        for h in hay:
            for m in _SRA_ACC_RE.findall(h or ""):
                acc = m.upper()
                if acc not in seen:
                    seen.append(acc)
        return seen

    def _filereport(self, accession: str) -> list[tuple]:
        params = {"accession": accession, "result": "read_run", "fields": _FIELDS,
                  "format": "tsv", "limit": "0"}
        text, _ = self.http.get_text(_FILEREPORT, params=params, namespace="ena_filereport")
        rows = (text or "").splitlines()
        if len(rows) < 2:
            return []
        header = rows[0].split("\t")
        try:
            i_run, i_ftp, i_bytes = (header.index("run_accession"), header.index("fastq_ftp"),
                                     header.index("fastq_bytes"))
        except ValueError:
            return []
        out: list[tuple] = []
        for line in rows[1:]:
            cols = line.split("\t")
            if len(cols) <= max(i_run, i_ftp, i_bytes):
                continue
            run = cols[i_run].strip()
            urls = [u for u in cols[i_ftp].split(";") if u.strip()]
            sizes = cols[i_bytes].split(";")
            for j, u in enumerate(urls):
                size = None
                try:
                    size = int(sizes[j]) if j < len(sizes) and sizes[j].strip() else None
                except ValueError:
                    size = None
                out.append((run, _https(u), size))
        return out

    def _make(self, study_id, article_id, project, run, url, size) -> ResearchAsset:
        name = url.rsplit("/", 1)[-1]
        cu = canonical_url(url)
        asset = ResearchAsset(
            asset_id=asset_id_for(article_id, "raw_data_accession", cu or url),
            parent_article_id=article_id, label=name, asset_type="raw_data_accession", url=url,
            source="ena", file_type="fastq", accession=run, access_status="open",
            confidence=0.8, canonical_url=cu, size_bytes=size,
            evidence=[AssetEvidence(source="ena", detail=f"ENA {project} run {run}",
                                    locator=f"ena:{project}/{run}", url=url, confidence=0.8)])
        if self.mode == "inventory":
            asset.failure_reason = "listed (inventory mode; not downloaded)"
            return asset
        if size is not None and size > self.max_file_bytes:
            asset.failure_reason = (f"not_kept: {size} bytes > max_file_bytes "
                                    f"({self.max_file_bytes})")
            return asset
        dest = self.raw_root / study_id / f"ena_{run}__{name}"
        if dest.exists() and dest.stat().st_size > 0:
            self._finalize(asset, dest)
            return asset
        result = self.http.download(url, dest)
        if not result.get("ok"):
            asset.validated = False
            asset.failure_reason = result.get("failure_reason")
            return asset
        self._finalize(asset, Path(result["local_path"]), sha=result.get("sha256"),
                       size=result.get("file_size"))
        return asset

    @staticmethod
    def _finalize(asset, path: Path, sha=None, size=None) -> None:
        asset.local_path = str(path)
        res = validate_file(path, declared_type=asset.file_type)
        asset.validated = res.validated
        asset.checksum = res.checksum or sha
        asset.size_bytes = res.size_bytes if res.size_bytes is not None else size
        if not res.validated:
            asset.failure_reason = res.failure_reason

    def _log(self, event: str, **fields) -> None:
        try:
            self.log.log(event=event, **fields)
        except Exception:  # noqa: BLE001
            pass
