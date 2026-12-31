"""Step 7: file normalization.

Infers a coarse file type from extension + MIME, derives a clean filename, and flags archives.
Archive *unpacking* (and the parent/child artifact bookkeeping) is driven by the orchestrator
using :mod:`retrieval_agent.parsers.zip`; this module supplies the per-file metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlsplit

from .models import FetchedFile
from .parsers import xlsx as xlsx_parser
from .parsers import zip as zip_parser

# Extension -> coarse inferred type.
_EXT_TYPE = {
    ".pdf": "pdf",
    ".xml": "xml",
    ".json": "json",
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "text",
    ".md": "markdown",
    ".html": "html",
    ".htm": "html",
    ".xlsx": "xlsx",
    ".xls": "xls",
    ".zip": "zip",
    ".tar": "tar",
    ".gz": "gzip",
    ".tgz": "tar.gz",
    ".h5": "hdf5",
    ".h5ad": "h5ad",
    ".gtf": "gtf",
    ".gff": "gff",
    ".bed": "bed",
    ".fastq": "fastq",
    ".fq": "fastq",
    ".bam": "bam",
}

_MIME_TYPE = {
    "application/pdf": "pdf",
    "application/xml": "xml",
    "text/xml": "xml",
    "application/json": "json",
    "text/csv": "csv",
    "text/tab-separated-values": "tsv",
    "text/plain": "text",
    "text/html": "html",
    "application/zip": "zip",
    "application/x-tar": "tar",
    "application/gzip": "gzip",
    "application/x-gzip": "gzip",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.ms-excel": "xls",
}


def filename_from_url(url: Optional[str], fallback: str) -> str:
    if not url:
        return fallback
    path = urlsplit(url).path
    base = unquote(Path(path).name).strip()
    base = base.replace("/", "_").replace("\\", "_")
    return base or fallback


def infer_type(filename: str, mime: Optional[str]) -> str:
    suffixes = [s.lower() for s in Path(filename).suffixes]
    if suffixes[-2:] == [".tar", ".gz"]:
        return "tar.gz"
    ext = suffixes[-1] if suffixes else ""
    if ext in _EXT_TYPE:
        return _EXT_TYPE[ext]
    if mime:
        m = mime.split(";")[0].strip().lower()
        if m in _MIME_TYPE:
            return _MIME_TYPE[m]
    return "binary"


def annotate(fetched: FetchedFile, *, source_url: Optional[str]) -> FetchedFile:
    """Fill ``inferred_type``, ``normalized_filename``, and ``is_archive`` on a fetched file."""
    fallback = f"{fetched.file_id or fetched.artifact_id}.bin"
    name = filename_from_url(source_url or fetched.resolved_url or fetched.requested_url, fallback)
    fetched.normalized_filename = name
    fetched.inferred_type = infer_type(name, fetched.mime_type)

    if fetched.local_path:
        try:
            # Office formats (xlsx/docx) are zip containers but must NOT be treated as
            # unpackable archives — detect them first and keep their real type.
            if xlsx_parser.is_xlsx(fetched.local_path):
                fetched.inferred_type = "xlsx"
                fetched.is_archive = False
            elif zip_parser.is_archive(fetched.local_path):
                fetched.is_archive = True
                if fetched.inferred_type not in ("zip", "tar", "tar.gz"):
                    fetched.inferred_type = (
                        "tar.gz"
                        if str(fetched.local_path).endswith((".tar.gz", ".tgz"))
                        else "archive"
                    )
        except OSError:
            pass
    return fetched
