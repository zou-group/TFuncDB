"""Normalization helpers for asset dedup, matching, and identity.

These functions make labels, filenames, and URLs comparable across publisher / PMC /
repository / preprint mirrors so the same file discovered from several sources collapses
to one ``ResearchAsset``. They are deterministic and dependency-free.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import unquote, urlsplit, urlunsplit

from ..checksums import sha1_hex

# "Table S1" ≡ "Supplementary Table 1" ≡ "Supp. Table 1" ≡ "Table S 1".
# We reduce a label to a canonical "<kind><number>" token, e.g. "tables1", "datas2",
# "figs3", "movies1", "extendeddatafig4".
_LABEL_NOISE_RE = re.compile(r"[\s._\-:#()]+")
_SUPP_WORD_RE = re.compile(r"supp(?:l(?:ementary|ementa?l)?)?", re.IGNORECASE)

# Canonical "kind" synonyms -> token stem.
_KIND_SYNONYMS = {
    "table": "table",
    "tbl": "table",
    "data": "data",
    "dataset": "data",
    "figure": "fig",
    "fig": "fig",
    "movie": "movie",
    "video": "movie",
    "audio": "audio",
    "appendix": "appendix",
    "exhibit": "exhibit",
    "file": "file",
    "extendeddata": "extdata",
    "sourcedata": "sourcedata",
    "mmc": "mmc",
}

# An optional "source data"/"extended data" modifier that prefixes the real kind.
_MODIFIER_RE = re.compile(r"(sourcedata|extendeddata)", re.IGNORECASE)
_MODIFIER_TOKEN = {"sourcedata": "sourcedata", "extendeddata": "extdata"}

# A label like "Table S1", "Supplementary Table 1", "Data S2", "Figure S3a", "mmc4".
_LABEL_PARSE_RE = re.compile(
    r"(?P<kind>table|tbl|dataset|data|figure|fig|movie|video|"
    r"audio|appendix|exhibit|file|mmc)\s*"
    r"(?P<s>s)?\s*"
    r"(?P<num>\d+)"
    # A panel letter must touch the number and stand alone ("Fig. 3a"): the "d" of a link's
    # trailing "(download XLSX)" is not a panel, so "Supplementary Table 1 (download XLSX)"
    # stays "tables1" and matches the paper's "Supplementary Table 1".
    r"(?P<suffix>[a-z](?![a-z]))?",
    re.IGNORECASE,
)


def normalize_label(label: Optional[str]) -> Optional[str]:
    """Reduce a human label to a canonical comparison token.

    ``"Supplementary Table 1"`` -> ``"tables1"``; ``"Table S1"`` -> ``"tables1"``;
    ``"Data S2"`` -> ``"datas2"``; ``"Source Data Fig. 3"`` -> ``"sourcedatafigs3"``;
    ``"Extended Data Fig 4"`` -> ``"extdatafigs4"``; ``"mmc4"`` -> ``"mmcs4"``; a main
    ``"Figure 2"`` -> ``"fig2"``. Returns ``None`` if nothing recognizable is present.
    """
    if not label:
        return None
    text = label.strip().lower()
    supplementary = bool(_SUPP_WORD_RE.search(text))
    # Drop a leading "supplementary"/"supplemental" qualifier so it doesn't change identity.
    text = _SUPP_WORD_RE.sub(" ", text)
    text = _LABEL_NOISE_RE.sub(" ", text).strip()
    # Collapse the two-word "source data"/"extended data" modifiers.
    text = text.replace("source data", "sourcedata").replace("extended data", "extendeddata")
    # Keep ALL modifiers in order: "Source Data Extended Data Fig 1" -> "sourcedataextdata...",
    # which must stay distinct from "Source Data Fig 1" ("sourcedata...") so the two source-data
    # files (one per the main figure, one per the extended-data figure) don't collide and merge.
    seen: list[str] = []
    for mm in _MODIFIER_RE.findall(text):
        tok = _MODIFIER_TOKEN[mm.lower()]
        if tok not in seen:
            seen.append(tok)
    modifier = "".join(seen)
    m = _LABEL_PARSE_RE.search(text)
    if not m:
        return None
    kind = _KIND_SYNONYMS.get(m.group("kind").lower(), m.group("kind").lower())
    num = str(int(m.group("num")))  # strip leading zeros
    suffix = (m.group("suffix") or "").lower()
    if kind == "fig" and not (supplementary or modifier or m.group("s")):
        # A plain "Figure 1" is the main figure: keep it apart from "Supplementary Figure 1"
        # ("figs1"), otherwise dedup merges the two files and the gap check confuses them.
        return f"fig{num}{suffix}"
    return f"{modifier}{kind}s{num}{suffix}"


_PANEL_RE = re.compile(r"^(.*figs?\d+)[a-z]$")


def parent_label(label: Optional[str]) -> Optional[str]:
    """The whole-figure label for a panel label (``"extdatafigs1a"`` -> ``"extdatafigs1"``), else None."""
    m = _PANEL_RE.match(label or "")
    return m.group(1) if m else None


_FNAME_NOISE_RE = re.compile(r"[\s._\-]+")


def normalize_filename(name: Optional[str]) -> Optional[str]:
    """Lowercase a filename and strip separators for fuzzy mirror matching."""
    if not name:
        return None
    base = unquote(name).strip().lower()
    base = base.replace("/", " ").replace("\\", " ")
    base = _FNAME_NOISE_RE.sub("", base)
    return base or None


def filename_from_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    path = urlsplit(url).path
    name = unquote(PurePosixPath(path).name).strip()
    return name or None


# Tracking / cosmetic query params we drop when canonicalizing for dedup.
_DROP_QUERY_PREFIXES = ("utm_", "ref_", "ref=", "fbclid", "gclid")
_DROP_QUERY_KEYS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "ref", "ref_src", "via",
})


def canonical_url(url: Optional[str]) -> Optional[str]:
    """A stronger canonicalization than ``checksums.normalize_url`` for dedup.

    Lowercases scheme/host, drops fragment + tracking params, removes a leading ``www.``,
    collapses ``dx.doi.org`` -> ``doi.org``, and strips a trailing slash. Other query
    params are preserved and sorted for stability.
    """
    if not url:
        return None
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    if netloc == "dx.doi.org":
        netloc = "doi.org"
    path = parts.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    # Keep meaningful query params (accession ids etc.), drop trackers, sort the rest.
    kept = []
    for pair in parts.query.split("&"):
        if not pair:
            continue
        key = pair.split("=", 1)[0].lower()
        if key in _DROP_QUERY_KEYS or any(key.startswith(p) for p in _DROP_QUERY_PREFIXES):
            continue
        kept.append(pair)
    query = "&".join(sorted(kept))
    return urlunsplit((scheme, netloc, path, query, ""))


def asset_id_for(article_id: str, asset_type: str, key: str) -> str:
    """Deterministic asset id from the article + asset_type + the best stable key.

    ``key`` is the canonical URL, accession, normalized label, or checksum — whatever the
    caller has that most stably identifies the asset.
    """
    return "asset_" + sha1_hex("|".join([article_id, asset_type, key]))[:12]
