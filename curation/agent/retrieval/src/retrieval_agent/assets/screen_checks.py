"""Domain-specific completeness checks for CRISPR / single-cell screen papers.

Generic supplement recall is not enough for the immune/T-cell screen curation project: a
pooled CRISPR or Perturb-seq/CROP-seq paper can have a "complete" supplement count yet still
be missing the assets curation actually needs (sgRNA library, guide- and gene-level result
tables, count matrices, guide assignments, etc.).

``ScreenAssetCompletenessChecker`` infers the screen modality from the available text/assets,
then flags which domain-critical assets are present vs missing, emitting warnings when a paper
that *looks* like a screen lacks them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

from .models import ResearchAsset

# Modality detection: which kind(s) of screen does this paper look like?
_MODALITIES = {
    "pooled_crispr": re.compile(
        r"pooled\s+crispr|crispr\s+screen|sgrna\s+librar|guide\s+rna\s+librar|"
        r"genome[\s-]wide\s+screen|loss[\s-]of[\s-]function\s+screen|mageck", re.IGNORECASE),
    "perturb_seq": re.compile(r"perturb[\s-]?seq", re.IGNORECASE),
    "crop_seq": re.compile(r"crop[\s-]?seq", re.IGNORECASE),
    "single_cell_screen": re.compile(
        r"single[\s-]cell\s+crispr|sc[\s-]?crispr|eccite[\s-]?seq|crispr.{0,15}single[\s-]cell",
        re.IGNORECASE),
}


@dataclass(frozen=True)
class _Requirement:
    key: str
    description: str
    pattern: re.Pattern[str]
    asset_types: tuple[str, ...]  # asset_type values that directly satisfy it
    modalities: tuple[str, ...]   # which modalities this is required for ("*" = any screen)
    severity: str = "high"


_REQUIREMENTS: tuple[_Requirement, ...] = (
    _Requirement("sgrna_library", "sgRNA library table",
                 re.compile(r"sgrna\s+librar|guide\s+rna\s+librar|crispr\s+librar|library\s+design",
                            re.IGNORECASE),
                 ("screen_library",), ("pooled_crispr", "perturb_seq", "crop_seq")),
    _Requirement("guide_level_result", "guide-level screen result table",
                 re.compile(r"guide[\s-]level|sgrna\b.{0,20}(count|enrich|score|lfc|fold)|"
                            r"per[\s-]guide", re.IGNORECASE),
                 ("guide_level_result",), ("pooled_crispr",)),
    _Requirement("gene_level_result", "gene-level screen result table",
                 re.compile(r"gene[\s-]level|mageck|robust\s+rank|\brra\b|drugz|castle|bagel|"
                            r"gene.{0,10}(enrich|score)", re.IGNORECASE),
                 ("gene_level_result",), ("pooled_crispr",)),
    _Requirement("facs_gating", "FACS/sorting/gating details",
                 re.compile(r"facs|flow\s+cytometr|fluorescence[\s-]activated|sort(ed|ing)|"
                            r"gat(e|ing)", re.IGNORECASE),
                 (), ("pooled_crispr", "perturb_seq", "crop_seq", "single_cell_screen"),
                 severity="medium"),
    _Requirement("phenotype_table", "phenotype definition table",
                 re.compile(r"phenotyp|readout|reporter|marker.{0,10}express", re.IGNORECASE),
                 (), ("pooled_crispr",), severity="medium"),
    _Requirement("raw_seq_accession", "raw sequencing accession",
                 re.compile(r"\bGSE\d+|\bSRP\d+|\bPRJ(NA|EB)\d+|\bSRR\d+|sequenc.{0,15}deposit",
                            re.IGNORECASE),
                 ("raw_data_accession", "sequencing_accession"), ("*",)),
    _Requirement("processed_count_matrix", "processed count matrix",
                 re.compile(r"count\s+matri|read\s+counts?\s+(table|matri)|umi\s+count|"
                            r"counts?\.(txt|csv|tsv)", re.IGNORECASE),
                 ("processed_data_accession", "sc_count_matrix"), ("pooled_crispr",),
                 severity="medium"),
    _Requirement("mageck_rra_files", "MAGeCK/RRA result files",
                 re.compile(r"mageck|\brra\b|\.gene_summary|\.sgrna_summary|robust\s+rank",
                            re.IGNORECASE),
                 (), ("pooled_crispr",), severity="medium"),
    _Requirement("sc_expression_matrix", "single-cell expression matrix",
                 re.compile(r"expression\s+matri|cellranger|cell\s+ranger|10x|\.h5ad|\.loom|"
                            r"\.mtx|scanpy|seurat", re.IGNORECASE),
                 ("sc_count_matrix",), ("perturb_seq", "crop_seq", "single_cell_screen")),
    _Requirement("guide_assignment", "guide assignment table",
                 re.compile(r"guide\s+assign|grna\s+assign|guide\s+call|guide\s+identit|"
                            r"cell.{0,10}guide", re.IGNORECASE),
                 ("guide_assignment",), ("perturb_seq", "crop_seq", "single_cell_screen")),
    _Requirement("cell_metadata", "cell metadata table",
                 re.compile(r"cell\s+metadata|cell\s+annotat|metadata\s+table|per[\s-]cell",
                            re.IGNORECASE),
                 ("cell_metadata",), ("perturb_seq", "crop_seq", "single_cell_screen"),
                 severity="medium"),
    _Requirement("code_repository", "code repository or analysis scripts",
                 re.compile(r"github|gitlab|bitbucket|zenodo|analysis\s+(code|scripts)|"
                            r"code\s+(is\s+)?available", re.IGNORECASE),
                 ("code_repository", "code_repo"), ("*",), severity="medium"),
)


class ScreenAssetCompletenessChecker:
    def check(self, assets: Iterable[ResearchAsset], text: str = "") -> dict:
        assets = list(assets)
        corpus = self._corpus(assets, text)
        present_types = {a.asset_type for a in assets}

        modalities = [name for name, rx in _MODALITIES.items() if rx.search(corpus)]
        is_screen = bool(modalities)

        checks: dict[str, dict] = {}
        missing: list[str] = []
        warnings: list[str] = []
        for req in _REQUIREMENTS:
            applicable = is_screen and (
                "*" in req.modalities or any(m in req.modalities for m in modalities)
            )
            by_type = bool(set(req.asset_types) & present_types)
            by_text = bool(req.pattern.search(corpus))
            present = by_type or by_text
            checks[req.key] = {
                "description": req.description,
                "applicable": applicable,
                "present": present,
                "evidence": ("asset_type" if by_type else ("text" if by_text else None)),
                "severity": req.severity,
            }
            if applicable and not present:
                missing.append(req.key)

        if is_screen and missing:
            label = ", ".join(sorted(modalities))
            for key in missing:
                req = next(r for r in _REQUIREMENTS if r.key == key)
                warnings.append(
                    f"{label} paper appears to be missing: {req.description} "
                    f"(severity={req.severity})"
                )

        return {
            "is_screen": is_screen,
            "modalities": modalities,
            "checks": checks,
            "missing": missing,
            "warnings": warnings,
        }

    @staticmethod
    def _corpus(assets: list[ResearchAsset], text: str) -> str:
        parts = [text or ""]
        for a in assets:
            parts.extend(filter(None, [a.label, a.title, a.normalized_filename, a.accession,
                                       a.url, a.asset_type]))
        return "\n".join(parts)
