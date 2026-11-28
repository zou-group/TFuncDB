"""Accession + repository mining as a first-class resolver.

``AccessionRepositoryMiner`` scans every available text source (title/abstract, JATS,
publisher HTML, PDF-extracted text, figure captions, STAR Methods, Data Availability,
parsed supplements) for biomedical data/code/protocol accessions and repository links,
normalizes them, and emits :class:`ResearchAsset` objects with evidence.

Detection is deterministic regex over a declarative registry, so adding a repository is
a one-line table entry. Each registry entry knows the asset_type, canonical URL, default
access status, and how to normalize a raw match into a stable accession string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

from .models import AssetEvidence, ResearchAsset
from .normalize import asset_id_for, canonical_url


@dataclass(frozen=True)
class TextSource:
    """One named chunk of text to mine, with provenance for evidence."""

    name: str  # title, abstract, jats, html, pdf_text, caption, star_methods, data_availability, supplement
    text: str
    locator: Optional[str] = None  # e.g. file path, XML path, section heading


@dataclass(frozen=True)
class _RepoSpec:
    name: str
    pattern: re.Pattern[str]
    asset_type: str
    family: str
    url_template: Optional[str] = None  # uses {acc}
    url_func: Optional[Callable[[str], str]] = None
    access_status: str = "open"
    file_type: str = "accession"
    # Map a regex match to a normalized accession string.
    normalize: Callable[[re.Match[str]], str] = lambda m: m.group(0).upper()
    base_confidence: float = 0.8


def _norm_upper(m: re.Match[str]) -> str:
    return m.group(0).upper().strip()


def _norm_zenodo(m: re.Match[str]) -> str:
    return "zenodo." + m.group("id")


def _norm_dryad(m: re.Match[str]) -> str:
    return "10.5061/dryad." + m.group("id").lower()


# Declarative repository registry. Order matters only for evidence aesthetics, not identity.
_SPECS: tuple[_RepoSpec, ...] = (
    # --- NCBI / EBI sequencing + expression ---
    _RepoSpec("geo_series", re.compile(r"\bGSE\d{1,9}\b"), "processed_data_accession", "geo",
              "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}", normalize=_norm_upper),
    _RepoSpec("geo_sample", re.compile(r"\bGSM\d{1,9}\b"), "processed_data_accession", "geo",
              "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}", normalize=_norm_upper,
              base_confidence=0.7),
    _RepoSpec("sra_study", re.compile(r"\bSRP\d{4,9}\b"), "raw_data_accession", "sra",
              "https://www.ncbi.nlm.nih.gov/sra/?term={acc}", normalize=_norm_upper),
    _RepoSpec("sra_run", re.compile(r"\b(?:SRR|ERR|DRR)\d{4,9}\b"), "raw_data_accession", "sra",
              "https://www.ncbi.nlm.nih.gov/sra/?term={acc}", normalize=_norm_upper,
              base_confidence=0.7),
    _RepoSpec("sra_other", re.compile(r"\b(?:SRX|SRS|SRA)\d{4,9}\b"), "raw_data_accession", "sra",
              "https://www.ncbi.nlm.nih.gov/sra/?term={acc}", normalize=_norm_upper,
              base_confidence=0.7),
    _RepoSpec("bioproject", re.compile(r"\bPRJ(?:NA|EB|DB)\d{3,9}\b"), "raw_data_accession", "bioproject",
              "https://www.ncbi.nlm.nih.gov/bioproject/{acc}", normalize=_norm_upper),
    _RepoSpec("arrayexpress", re.compile(r"\bE-[A-Z]{4}-\d{1,7}\b"), "processed_data_accession",
              "arrayexpress",
              "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/{acc}", normalize=_norm_upper),
    _RepoSpec("ega", re.compile(r"\bEGA[SD]\d{6,12}\b"), "raw_data_accession", "ega",
              "https://ega-archive.org/studies/{acc}", access_status="controlled_access",
              normalize=_norm_upper),
    _RepoSpec("pride", re.compile(r"\bPXD\d{4,9}\b"), "processed_data_accession", "pride",
              "https://www.ebi.ac.uk/pride/archive/projects/{acc}", normalize=_norm_upper),
    _RepoSpec("dbgap", re.compile(r"\bphs\d{6}(?:\.v\d+\.p\d+)?\b", re.IGNORECASE),
              "raw_data_accession", "dbgap",
              "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id={acc}",
              access_status="controlled_access", normalize=lambda m: m.group(0).lower()),
    _RepoSpec("immport", re.compile(r"\bSDY\d{2,6}\b"), "processed_data_accession", "immport",
              "https://www.immport.org/shared/study/{acc}",
              access_status="requires_free_account", normalize=_norm_upper),
    _RepoSpec("flowrepository", re.compile(r"\bFR-FCM-[A-Z0-9]{4,6}\b", re.IGNORECASE),
              "processed_data_accession", "flowrepository",
              "https://flowrepository.org/id/{acc}", normalize=_norm_upper),
    # --- General-purpose data/code repositories (DOI + URL forms) ---
    _RepoSpec("zenodo_doi", re.compile(r"\b10\.5281/zenodo\.(?P<id>\d+)\b", re.IGNORECASE),
              "processed_data_repo", "zenodo",
              url_func=lambda acc: f"https://doi.org/10.5281/{acc}", normalize=_norm_zenodo,
              file_type="repository"),
    _RepoSpec("zenodo_url", re.compile(r"\bzenodo\.org/records?/(?P<id>\d+)\b", re.IGNORECASE),
              "processed_data_repo", "zenodo",
              url_func=lambda acc: f"https://zenodo.org/records/{acc.split('.')[-1]}",
              normalize=_norm_zenodo, file_type="repository", base_confidence=0.7),
    _RepoSpec("figshare_doi", re.compile(r"\b10\.6084/m9\.figshare\.\d+(?:\.v\d+)?\b", re.IGNORECASE),
              "processed_data_repo", "figshare",
              url_func=lambda acc: f"https://doi.org/{acc.lower()}",
              normalize=lambda m: m.group(0).lower(), file_type="repository"),
    _RepoSpec("figshare_url", re.compile(r"\bfigshare\.com/[^\s\"'<>)]+", re.IGNORECASE),
              "processed_data_repo", "figshare",
              url_func=lambda acc: "https://" + acc if not acc.startswith("http") else acc,
              normalize=lambda m: m.group(0).rstrip(".,);"), file_type="repository",
              base_confidence=0.6),
    _RepoSpec("dryad_doi", re.compile(r"\b10\.5061/dryad\.(?P<id>[a-z0-9.]+)\b", re.IGNORECASE),
              "processed_data_repo", "dryad",
              url_func=lambda acc: f"https://doi.org/{acc}", normalize=_norm_dryad,
              file_type="repository"),
    _RepoSpec("osf", re.compile(r"\bosf\.io/(?P<id>[a-z0-9]{5})\b", re.IGNORECASE),
              "processed_data_repo", "osf",
              url_func=lambda acc: f"https://osf.io/{acc.split('/')[-1]}",
              normalize=lambda m: "osf.io/" + m.group("id").lower(), file_type="repository",
              base_confidence=0.7),
    # --- Code ---
    _RepoSpec("github", re.compile(r"\b(?:https?://)?github\.com/[\w.\-]+/[\w.\-]+", re.IGNORECASE),
              "code_repository", "github",
              url_func=lambda acc: acc if acc.startswith("http") else "https://" + acc,
              normalize=lambda m: _norm_repo_url(m.group(0)), file_type="repository"),
    _RepoSpec("gitlab", re.compile(r"\b(?:https?://)?gitlab\.com/[\w.\-]+/[\w.\-]+", re.IGNORECASE),
              "code_repository", "gitlab",
              url_func=lambda acc: acc if acc.startswith("http") else "https://" + acc,
              normalize=lambda m: _norm_repo_url(m.group(0)), file_type="repository"),
    _RepoSpec("bitbucket", re.compile(r"\b(?:https?://)?bitbucket\.org/[\w.\-]+/[\w.\-]+", re.IGNORECASE),
              "code_repository", "bitbucket",
              url_func=lambda acc: acc if acc.startswith("http") else "https://" + acc,
              normalize=lambda m: _norm_repo_url(m.group(0)), file_type="repository"),
    # --- Reagents / protocols / trials ---
    _RepoSpec("addgene", re.compile(r"\bAddgene\b[^.\n]{0,40}?#?\s*(?P<id>\d{4,8})", re.IGNORECASE),
              "screen_library", "addgene",
              url_func=lambda acc: f"https://www.addgene.org/{acc.split('#')[-1]}",
              normalize=lambda m: "addgene#" + m.group("id"), file_type="repository",
              base_confidence=0.6),
    _RepoSpec("protocols_io", re.compile(r"\b(?:dx\.)?(?:doi\.org/)?10\.17504/protocols\.io\.[\w.\-]+",
                                          re.IGNORECASE),
              "protocol_repository", "protocols_io",
              url_func=lambda acc: f"https://doi.org/{acc}",
              normalize=lambda m: re.sub(r"^.*?(10\.17504)", r"\1", m.group(0)).lower(),
              file_type="repository", base_confidence=0.7),
    _RepoSpec("clinicaltrials", re.compile(r"\bNCT\d{8}\b"), "clinical_trial", "clinicaltrials",
              "https://clinicaltrials.gov/study/{acc}", normalize=_norm_upper),
)


def _norm_repo_url(raw: str) -> str:
    """Normalize a code-host URL to ``host/owner/repo`` (drop scheme, trailing junk, .git)."""
    raw = raw.strip().rstrip(".,);")
    raw = re.sub(r"^https?://", "", raw, flags=re.IGNORECASE)
    raw = raw[4:] if raw.lower().startswith("www.") else raw
    parts = raw.split("/")
    if len(parts) >= 3:
        repo = parts[2]
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        return "/".join([parts[0].lower(), parts[1], repo])
    return raw.lower()


class AccessionRepositoryMiner:
    """Mine accessions/repository links from text sources into ``ResearchAsset`` objects."""

    def __init__(self, specs: Iterable[_RepoSpec] = _SPECS) -> None:
        self.specs = tuple(specs)

    def mine_text(self, text: str, source: str, locator: Optional[str] = None) -> list[dict]:
        """Return raw detections from one text blob (low-level; used by tests + mine)."""
        hits: list[dict] = []
        if not text:
            return hits
        for spec in self.specs:
            for m in spec.pattern.finditer(text):
                acc = spec.normalize(m)
                if not acc:
                    continue
                url = spec.url_template.format(acc=acc) if spec.url_template else (
                    spec.url_func(acc) if spec.url_func else None
                )
                start = max(0, m.start() - 30)
                end = min(len(text), m.end() + 30)
                hits.append({
                    "spec": spec.name,
                    "accession": acc,
                    "asset_type": spec.asset_type,
                    "family": spec.family,
                    "url": url,
                    "access_status": spec.access_status,
                    "file_type": spec.file_type,
                    "confidence": spec.base_confidence,
                    "source": source,
                    "locator": locator,
                    "snippet": text[start:end].strip(),
                })
        return hits

    def mine(self, article_id: str, sources: Iterable[TextSource]) -> list[ResearchAsset]:
        """Mine all sources and return deduplicated assets (one per unique accession).

        An accession seen in several sources collapses to one asset; each occurrence adds an
        evidence entry and bumps confidence (corroboration across sources is meaningful).
        """
        by_key: dict[str, ResearchAsset] = {}
        for src in sources:
            for hit in self.mine_text(src.text, src.name, src.locator):
                key = f"{hit['family']}:{hit['accession']}"
                ev = AssetEvidence(
                    source="accession_miner", detail=f"{hit['spec']} in {src.name}",
                    locator=src.locator or src.name, snippet=hit["snippet"],
                    confidence=hit["confidence"],
                )
                existing = by_key.get(key)
                if existing is None:
                    aid = asset_id_for(article_id, hit["asset_type"], key)
                    by_key[key] = ResearchAsset(
                        asset_id=aid, parent_article_id=article_id,
                        label=hit["accession"], title=None, asset_type=hit["asset_type"],
                        url=hit["url"], source="accession_miner",
                        file_type=hit["file_type"], accession=hit["accession"],
                        access_status=hit["access_status"], confidence=hit["confidence"],
                        evidence=[ev], canonical_url=canonical_url(hit["url"]),
                    )
                else:
                    existing.evidence.append(ev)
                    # Corroboration across distinct sources raises confidence (capped at 0.99).
                    sources_seen = {e.locator for e in existing.evidence}
                    existing.confidence = min(0.99, existing.confidence + 0.05 * (len(sources_seen) - 1))
        return list(by_key.values())
