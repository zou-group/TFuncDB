"""Download validation: a URL does not count as fetched until the bytes are validated.

For each downloaded asset we check HTTP status, final URL, content-type, extension, magic
bytes, nonzero size, and parseability (PDF/XLSX/CSV/ZIP). Crucially we detect the common
failure mode where a "download" is actually an HTML login / paywall / error / CAPTCHA /
JavaScript-redirect page. On failure we set ``validated=False``, ``failure_reason``, and an
appropriate ``access_status`` so the gap is explicit rather than a false success.

Marking the *record* is not enough: the bad bytes must also leave the data path. An HTML block
page saved as ``…MOESM9_ESM.xlsx`` is invisible to any consumer that globs ``raw/*.xlsx`` — three
such files sit in the MIC-003 sources and a naive glob returns a coin flip between a real workbook
and an error page (audit L0). :func:`quarantine_invalid` therefore MOVES failed bytes to a sibling
``_invalid/`` directory and repoints ``local_path``, so the asset keeps its forensic trail while
nothing downstream can mistake it for data.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..checksums import sha256_file
from .models import ResearchAsset

# Magic-byte signatures.
_PDF_MAGIC = b"%PDF"
_ZIP_MAGIC = b"PK\x03\x04"
_GZIP_MAGIC = b"\x1f\x8b"
_OLE_MAGIC = b"\xd0\xcf\x11\xe0"  # legacy .xls/.doc

# Substrings that betray an HTML block/login/captcha page served instead of a file.
_HTML_MARKERS = (b"<!doctype html", b"<html", b"<head", b"<body")
_BLOCK_MARKERS = {
    "login_or_paywall": (b"sign in", b"log in", b"login", b"institutional access",
                         b"purchase", b"subscribe", b"get access", b"paywall"),
    "captcha": (b"captcha", b"are you a robot", b"verify you are human", b"cf-challenge",
                b"recaptcha"),
    "js_redirect": (b"window.location", b"http-equiv=\"refresh\"", b"please enable javascript"),
    "error_page": (b"404 not found", b"page not found", b"access denied", b"forbidden",
                   b"503 service"),
}


@dataclass
class ValidationResult:
    validated: bool
    detected_type: Optional[str]
    failure_reason: Optional[str] = None
    access_status: Optional[str] = None
    checksum: Optional[str] = None
    size_bytes: Optional[int] = None


def sniff_magic(head: bytes) -> Optional[str]:
    """Identify a file type from its leading bytes (zip-family disambiguated by caller)."""
    if head.startswith(_PDF_MAGIC):
        return "pdf"
    if head.startswith(_GZIP_MAGIC):
        return "gzip"
    if head.startswith(_OLE_MAGIC):
        return "ole"  # xls/doc legacy
    if head.startswith(_ZIP_MAGIC):
        return "zip"  # may be xlsx/docx; refined by inspecting members
    lowered = head[:2048].lower()
    stripped = lowered.lstrip()
    # XML / JATS full text before the HTML heuristic: JATS uses <article>...<body>, which would
    # otherwise trip the "<body" HTML marker. Real XHTML carries an <html> root, so exclude that.
    if (stripped.startswith(b"<?xml") or stripped.startswith(b"<article")
            or stripped.startswith(b"<!doctype article")
            or b"//nlm//dtd" in lowered or b"//dtd jats" in lowered):
        if b"<html" not in lowered:
            return "xml"
    if any(m in lowered for m in _HTML_MARKERS):
        return "html"
    return None


def detect_block_page(data: bytes) -> Optional[str]:
    """If ``data`` looks like an HTML block page, return the reason category, else None."""
    lowered = data[:8192].lower()
    if not any(m in lowered for m in _HTML_MARKERS):
        return None
    for reason, markers in _BLOCK_MARKERS.items():
        if any(m in lowered for m in markers):
            return reason
    return "html_page"  # HTML where a file was expected, no specific marker


def _refine_zip(path: Path) -> str:
    """Distinguish xlsx/docx/pptx containers from plain zip archives."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return "zip"
    if "[Content_Types].xml" in names:
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        if any(n.startswith("word/") for n in names):
            return "docx"
        if any(n.startswith("ppt/") for n in names):
            return "pptx"
    return "zip"


def _parseable(path: Path, detected: str) -> tuple[bool, Optional[str]]:
    """Light parseability check for the formats we care about downstream."""
    try:
        if detected == "pdf":
            with path.open("rb") as fh:
                if not fh.read(5).startswith(_PDF_MAGIC):
                    return False, "pdf_bad_header"
            return True, None
        if detected in ("zip", "xlsx", "docx", "pptx"):
            if not zipfile.is_zipfile(path):
                return False, "zip_not_parseable"
            with zipfile.ZipFile(path) as zf:
                if zf.namelist() == []:
                    return False, "zip_empty"
            return True, None
        if detected == "csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                sample = fh.read(8192)
            if not sample.strip():
                return False, "csv_empty"
            try:
                csv.Sniffer().sniff(sample)
            except csv.Error:
                # Single-column CSVs are valid even if the sniffer can't find a delimiter.
                if "\n" not in sample and "," not in sample:
                    return False, "csv_unparseable"
            return True, None
    except OSError as exc:
        return False, f"read_error: {exc}"
    return True, None


def validate_file(
    path: str | Path,
    *,
    declared_type: Optional[str] = None,
    content_type: Optional[str] = None,
    http_status: Optional[int] = None,
) -> ValidationResult:
    """Validate a downloaded file on disk. Pure function over (bytes + metadata)."""
    p = Path(path)
    if http_status is not None and http_status >= 400:
        access = "not_found" if http_status == 404 else (
            "requires_institution" if http_status in (401, 403) else "unknown")
        return ValidationResult(False, None, f"http_{http_status}", access)
    if not p.exists():
        return ValidationResult(False, None, "file_missing", "not_found")
    size = p.stat().st_size
    if size == 0:
        return ValidationResult(False, None, "empty_file", "not_found", size_bytes=0)

    with p.open("rb") as fh:
        head = fh.read(8192)

    detected = sniff_magic(head)
    if detected == "zip":
        detected = _refine_zip(p)

    # XML that is actually a service error response (e.g. EPMC "Article … is not open access",
    # NCBI eutils errors) is not a usable file — reject it instead of curating a 164-byte stub.
    if detected == "xml":
        low = head[:4096].lower()
        if (b"<errorbean" in low or b"<errcode" in low or b"<errmsg" in low
                or b"not open access" in low or (b"<error" in low and size < 2048)):
            return ValidationResult(False, "xml", "error_response", "not_found", size_bytes=size)

    # HTML where a real file was expected -> a block/login/error/captcha page.
    if detected == "html" or (content_type and "text/html" in content_type.lower()
                              and declared_type not in (None, "html")):
        with p.open("rb") as fh:
            block = detect_block_page(fh.read(16384))
        reason = block or "html_instead_of_file"
        access = {
            "login_or_paywall": "requires_institution",
            "captcha": "requires_authorization",
            "error_page": "not_found",
            "js_redirect": "requires_institution",
        }.get(block or "", "requires_institution")
        return ValidationResult(False, "html", reason, access, size_bytes=size)

    # Parseability for the format we believe we got (prefer detected, fall back to declared).
    check_type = detected or declared_type
    if check_type in ("pdf", "zip", "xlsx", "docx", "pptx", "csv"):
        ok, reason = _parseable(p, check_type)
        if not ok:
            return ValidationResult(False, check_type, reason, "unknown", size_bytes=size)

    checksum = sha256_file(p)
    return ValidationResult(True, detected or declared_type, None, "open", checksum, size)


def quarantine_invalid(asset: ResearchAsset) -> Optional[str]:
    """Move a failed asset's bytes out of the data path. Returns the new path, or None.

    The file goes to ``<parent>/_invalid/<name>`` and ``local_path`` is repointed there, so the
    bytes remain inspectable (they are the evidence for *why* retrieval failed) while a consumer
    globbing ``raw/*.xlsx`` can no longer pick up an HTML block page. A no-op for assets that
    validated, that have no bytes, or whose move fails — quarantine must never abort a run.
    """
    if asset.validated is not False or not asset.local_path:
        return None
    src = Path(asset.local_path)
    if not src.exists() or src.parent.name == "_invalid":
        return None
    try:
        dest_dir = src.parent / "_invalid"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        if dest.exists():
            dest.unlink()
        src.replace(dest)
    except OSError:
        return None
    asset.local_path = str(dest)
    return str(dest)


def validate_asset(
    asset: ResearchAsset,
    *,
    content_type: Optional[str] = None,
    http_status: Optional[int] = None,
    quarantine: bool = True,
) -> ResearchAsset:
    """Validate an asset's downloaded bytes in place and update its access/license fields.

    Only meaningful for assets with a ``local_path`` (something was actually fetched). Accession/
    repository pointer assets are left untouched (they have no local bytes to validate).

    ``quarantine`` moves failed bytes to ``_invalid/`` (see :func:`quarantine_invalid`); pass
    False to validate without touching the filesystem.
    """
    if not asset.local_path:
        return asset
    res = validate_file(asset.local_path, declared_type=asset.file_type,
                        content_type=content_type, http_status=http_status)
    asset.validated = res.validated
    asset.failure_reason = res.failure_reason
    if res.checksum:
        asset.checksum = res.checksum
    if res.size_bytes is not None:
        asset.size_bytes = res.size_bytes
    if res.detected_type:
        asset.file_type = res.detected_type
    # Validation refines access at the asset level; only downgrade openness on a real failure.
    if res.validated:
        if asset.access_status in ("unknown", "open"):
            asset.access_status = "open"
    elif res.access_status:
        asset.access_status = res.access_status
    # Settle the record first, then move the bytes — quarantine repoints local_path.
    if quarantine:
        quarantine_invalid(asset)
    return asset
