"""Deterministic identifier and metadata normalization helpers.

Per-source parsing lives in each adapter's ``normalize()``; this module provides the shared,
source-agnostic cleaning of identifiers used across adapters and dedup.
"""

from __future__ import annotations

import re
from typing import Optional

_DOI_PREFIX_RE = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)", re.IGNORECASE)
_PMID_RE = re.compile(r"\d+")
_PMCID_RE = re.compile(r"PMC\d+", re.IGNORECASE)


def normalize_doi(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    doi = _DOI_PREFIX_RE.sub("", value.strip()).lower()
    doi = doi.rstrip(".")
    return doi or None


def normalize_pmid(value: Optional[str | int]) -> Optional[str]:
    if value is None:
        return None
    match = _PMID_RE.search(str(value))
    return match.group(0) if match else None


def normalize_pmcid(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    match = _PMCID_RE.search(str(value))
    if not match:
        return None
    return "PMC" + re.sub(r"\D", "", match.group(0))


def normalize_year(value: Optional[str | int]) -> Optional[int]:
    if value is None:
        return None
    match = re.search(r"(19|20)\d{2}", str(value))
    return int(match.group(0)) if match else None


def normalize_title(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return re.sub(r"\s+", " ", value).strip()


def title_key(title: Optional[str]) -> str:
    """A loose key for title-similarity comparisons: lowercased, alnum-only."""
    if not title:
        return ""
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def is_preprint_doi(doi: Optional[str]) -> bool:
    if not doi:
        return False
    return any(tag in doi for tag in ("10.1101/", "biorxiv", "medrxiv", "arxiv"))
