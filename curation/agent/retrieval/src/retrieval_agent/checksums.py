"""Deterministic identity layer: stable IDs, checksums, URL normalization, artifact factory.

The schema mandates content/identity-derived IDs (never random UUIDs):

    study_id    = "study_"    + sha1(best_canonical_identifier)[:12]
    artifact_id = "artifact_" + sha1(study_id|kind|normalized_url|label)[:12]
    file_id     = "file_"     + sha256(file_bytes)[:16]

URL normalization also lives here because it feeds ``artifact_id`` (so identity stays stable
across cosmetic URL variation) and is dependency-free.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from .models import ArtifactKind, ArtifactRecord

# --------------------------------------------------------------------------------------
# Hashing primitives
# --------------------------------------------------------------------------------------
_CHUNK = 1 << 20  # 1 MiB


def sha1_hex(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# URL normalization
# --------------------------------------------------------------------------------------
def normalize_url(url: Optional[str]) -> Optional[str]:
    """Canonicalize a URL for stable identity + de-duplication.

    Lowercases scheme/host, drops the fragment, strips a trailing slash on the path, and
    normalizes ``ftp://ftp.ncbi.nlm.nih.gov`` to its HTTPS mirror. Query strings are preserved
    (they often carry the accession, e.g. GEO ``acc.cgi?acc=GSE...``).
    """
    if not url:
        return None
    url = url.strip()
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path
    # Prefer the HTTPS mirror for NCBI's FTP host so OA-service ftp:// links normalize cleanly.
    if scheme == "ftp" and netloc in ("ftp.ncbi.nlm.nih.gov", "ftp.ncbi.nih.gov"):
        scheme = "https"
        netloc = "ftp.ncbi.nlm.nih.gov"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, ""))


# --------------------------------------------------------------------------------------
# Stable IDs
# --------------------------------------------------------------------------------------
def study_id_for(best_canonical_identifier: str) -> str:
    return "study_" + sha1_hex(best_canonical_identifier.strip().lower())[:12]


def artifact_id_for(study_id: str, kind: str, normalized_url: str, label: str) -> str:
    key = "|".join([study_id, kind, normalized_url or "", label or ""])
    return "artifact_" + sha1_hex(key)[:12]


def file_id_for(sha256_hex: str) -> str:
    return "file_" + sha256_hex[:16]


# --------------------------------------------------------------------------------------
# Artifact factory
# --------------------------------------------------------------------------------------
def make_artifact(
    *,
    study_id: str,
    kind: ArtifactKind,
    source_adapter: str,
    url: Optional[str] = None,
    label: Optional[str] = None,
    discovered_via: Optional[str] = None,
    parent_artifact_id: Optional[str] = None,
    license_name_hint: Optional[str] = None,
    license_url_hint: Optional[str] = None,
    access_hint: Optional[str] = None,
    notes: Optional[str] = None,
) -> ArtifactRecord:
    """Construct an :class:`ArtifactRecord` with a deterministic ``artifact_id``.

    Adapters use this so every artifact gets a stable, content-addressed identity without each
    adapter re-implementing the ID/URL-normalization rules.
    """
    normalized = normalize_url(url)
    aid = artifact_id_for(study_id, kind, normalized or "", label or "")
    return ArtifactRecord(
        artifact_id=aid,
        study_id=study_id,
        kind=kind,
        label=label,
        url=url,
        normalized_url=normalized,
        source_adapter=source_adapter,
        discovered_via=discovered_via,
        parent_artifact_id=parent_artifact_id,
        license_name_hint=license_name_hint,
        license_url_hint=license_url_hint,
        access_hint=access_hint,
        notes=notes,
    )


# Identifier shape recognizers, shared across adapters/resolution.
_GEO_RE = re.compile(r"\bG(SE|SM|PL|DS)\d+\b", re.IGNORECASE)
_SRA_RE = re.compile(r"\b(SR[APRSXZ]\d+|ERR\d+|DRR\d+)\b", re.IGNORECASE)
_BIOPROJECT_RE = re.compile(r"\bPRJ[A-Z]{2}\d+\b", re.IGNORECASE)
_BIOSAMPLE_RE = re.compile(r"\bSAM[NED][A-Z]?\d+\b", re.IGNORECASE)


def classify_accession(acc: str) -> Optional[str]:
    """Map an accession string to a coarse repository family, or ``None`` if unrecognized."""
    acc = acc.strip()
    if _GEO_RE.fullmatch(acc):
        return "geo"
    if _BIOPROJECT_RE.fullmatch(acc):
        return "bioproject"
    if _BIOSAMPLE_RE.fullmatch(acc):
        return "biosample"
    if _SRA_RE.fullmatch(acc):
        return "sra"
    return None
