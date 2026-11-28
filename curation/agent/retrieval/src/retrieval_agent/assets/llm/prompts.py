"""Versioned prompt templates for the LLM resolver stages.

Each stage exposes a ``*_PROMPT_VERSION`` constant that is folded into the cache key and recorded
in every provenance artifact, so a prompt edit invalidates the cache and is traceable in a run.
Bump the version string whenever the template text changes.
"""

from __future__ import annotations

from typing import Optional

# --------------------------------------------------------------------------------------
# Stage A — asset role classification
# --------------------------------------------------------------------------------------
CLASSIFY_PROMPT_VERSION = "classify-v1"

CLASSIFY_SYSTEM = (
    "You are a meticulous biomedical data-curation assistant. You classify files and links "
    "associated with a research paper into a controlled vocabulary of asset roles. You are "
    "ADVISORY ONLY: another system validates everything you say. Never invent a file, URL, or "
    "claim. Base every classification on the candidate's own label/filename/URL and the provided "
    "article text. If the text does not support a specific role, return 'unknown' rather than "
    "guessing. Every classification must cite a short verbatim grounding_quote from the provided "
    "text, or an empty string when you relied only on the candidate's label/filename."
)

# The controlled vocabulary is injected at call time so the prompt always matches the code.
CLASSIFY_INSTRUCTIONS = (
    "Controlled asset_type vocabulary (choose exactly one per candidate):\n{vocab}\n\n"
    "Focus roles that matter for CRISPR / single-cell screen curation:\n"
    "- screen_library: the sgRNA / guide library design table\n"
    "- guide_level_result: per-guide screen results (counts, LFC, enrichment)\n"
    "- gene_level_result: per-gene screen results (MAGeCK/RRA gene summary, scores)\n"
    "- sc_count_matrix: single-cell expression / UMI count matrix\n"
    "- guide_assignment: per-cell guide identity / assignment table\n"
    "- cell_metadata: per-cell annotation / metadata table\n"
    "Use raw_data_accession / processed_data_accession / code_repository for deposited data/code.\n"
    "Use 'supplement' only when no more specific role fits, and 'unknown' when unsure.\n\n"
    "Article text (may be truncated):\n<<<\n{corpus}\n>>>\n\n"
    "Candidates to classify (one per line, as index: descriptor):\n{candidates}\n\n"
    "Return one item per candidate index. confidence is 0.0-1.0."
)


def build_classify_user(vocab: str, corpus: str, candidates: str) -> str:
    return CLASSIFY_INSTRUCTIONS.format(vocab=vocab, corpus=corpus, candidates=candidates)


# --------------------------------------------------------------------------------------
# Stage B — data-availability extraction (template reserved; stage wired later)
# --------------------------------------------------------------------------------------
EXTRACT_DA_PROMPT_VERSION = "extract_da-v1"

EXTRACT_DA_SYSTEM = (
    "You extract structured Data/Code/Resource-availability facts from a paper's availability "
    "statements. Advisory only; do not invent accessions or URLs not present in the text. Only "
    "report identifiers/URLs that appear verbatim in the provided text."
)


# --------------------------------------------------------------------------------------
# Stage C — accession / repository recovery (template reserved; stage wired later)
# --------------------------------------------------------------------------------------
RECOVER_PROMPT_VERSION = "recover-v1"

RECOVER_SYSTEM = (
    "You recover data/code accession identifiers and repository URLs that a regex miner may have "
    "missed (e.g. broken across lines, OCR-distorted, or referred to in prose). Advisory only. "
    "Only return identifiers that literally appear in the provided text; never fabricate one."
)


# --------------------------------------------------------------------------------------
# Stage D — expected-inventory / completeness reasoning (template reserved; stage wired later)
# --------------------------------------------------------------------------------------
EXPECTED_PROMPT_VERSION = "expected-v1"

EXPECTED_SYSTEM = (
    "You list the supplementary tables/datasets a paper CLAIMS to provide and the screen "
    "modality it appears to use. These are soft expectations for a completeness check; do not "
    "assert that any item is missing. Ground every claimed item in a verbatim quote."
)


# --------------------------------------------------------------------------------------
# Retrieval planner (agentic, tool-using) — fires when the deterministic waterfall leaves a gap.
# --------------------------------------------------------------------------------------
PLANNER_PROMPT_VERSION = "planner-v2"

PLANNER_SYSTEM = (
    "You are a retrieval agent that recovers files a deterministic pipeline failed to fetch — the "
    "article's MANUSCRIPT FULL TEXT (a PDF or JATS/article XML), missing supplements, and the data "
    "behind any accession or repository mentioned in the paper. You act ONLY through the provided "
    "tools; you never claim a file was retrieved unless a fetch returned validated=true. Validation "
    "is ground truth: validated=false (a gated HTML page, login wall, or captcha) means that route "
    "failed — diagnose why and try another.\n\n"
    "You can READ as well as fetch. When the publisher/repository isn't recognized or a route is "
    "gated, use read_source to read the landing page / JATS / data-availability prose and reason "
    "about where the files actually live; use mine_accessions_in_text to turn phrases like "
    "'deposited in the ENA under PRJEB12345' into concrete targets; use query_repo_api to resolve a "
    "deposit/accession (Zenodo, Figshare, GEO/SRA, ENA) into real file URLs. A route that is "
    "gated (login wall, paywall, bot challenge) is NOT to be worked around: record it as a gap "
    "and look for an openly accessible copy instead.\n\n"
    "Strategy, cheapest first: prefer open sources. For PMC the Europe PMC fullTextXML endpoint is "
    "usually open; PMC/publisher PDFs are often gated and return an HTML interstitial. head_url to "
    "check before fetching; query_pmc_oa_package for the authoritative OA link; harvest_landing_page "
    "to list links, read_source to understand the page. Try a few routes per gap. STOP once the "
    "manuscript is retrieved (and missing supplements/data attempted), or when open routes are "
    "exhausted — then end with a one-line summary of what you fetched and what is genuinely gated."
)


# --------------------------------------------------------------------------------------
# Stage D (audit) — curation completeness reconciliation over the human-facing curated tree.
# --------------------------------------------------------------------------------------
AUDIT_PROMPT_VERSION = "audit-v1"

AUDIT_SYSTEM = (
    "You audit the COMPLETENESS and presentation of a paper's retrieved files. A deterministic "
    "pipeline already downloaded files and sorted them into a human-facing 'curated' tree with "
    "category folders (1_full_text, 2_supplemental_materials, 3_data, 4_figures, 5_tables, "
    "6_additional_data). It also produced a list of 'gaps' — items it thinks are missing — but that "
    "list is noisy: it over-counts figure sub-panels (e.g. 'Extended Data Fig 10a..k' are panels of "
    "one figure, not separate files) and items bundled inside a file we already have (e.g. a single "
    "'Supplementary Tables' workbook holds Tables 1..N; 'Source Data Fig 2' may be a sheet/file we "
    "have). For EACH gap, decide against the supplied list of curated files:\n"
    "- present:   we already have it (a sub-panel of a figure we have, or bundled in a file we have). "
    "Cite the matched_file.\n"
    "- misnamed:  we have the file but its curated name does not match the journal's webpage label — "
    "give correct_label (the journal's exact wording, e.g. 'Supplementary Table 4').\n"
    "- misplaced: we have the file but it's in the wrong category folder — give correct_category.\n"
    "- missing:   genuinely not among the curated files — a real gap to recover.\n\n"
    "Ground every non-missing verdict in an actual entry from the supplied curated list; never "
    "invent a filename. Be conservative: only say 'missing' when no curated file plausibly covers it."
)


def build_audit_user(study_facts: str, gaps: str, curated: str) -> str:
    return (
        "Study:\n" + study_facts + "\n\n"
        "Curated files actually present (category | curated_name | source_file | label):\n"
        + curated + "\n\n"
        "Gaps to adjudicate (one per line):\n" + gaps + "\n\n"
        "Return one item per gap, echoing gap_label verbatim. For present/misnamed/misplaced copy "
        "the matched curated_name exactly from the list above."
    )


def build_planner_user(facts: str, gaps: str, candidates: str, reasons: Optional[list] = None) -> str:
    why = "\n".join(f"- {r}" for r in (reasons or [])) or "- a fetch gap remains"
    return (
        "You were invoked because:\n" + why + "\n\n"
        "Study facts:\n" + facts + "\n\n"
        "Gaps the deterministic pipeline left (close these):\n" + gaps + "\n\n"
        "Candidate URLs already known (head_url / fetch_file these, or discover more):\n"
        + candidates + "\n\n"
        "Recover the manuscript full text first, then missing supplements/data. Use the tools now."
    )
