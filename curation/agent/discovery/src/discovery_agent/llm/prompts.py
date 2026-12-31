"""Versioned prompt templates for LLM-assisted features.

Prompts are kept here (not inline) so changes are reviewable and the prompt version can be
recorded in provenance and cache keys.
"""

from __future__ import annotations

PROMPT_VERSION = "2026-06-22.1"

VOCABULARY_EXPANSION_SYSTEM = """\
You expand controlled vocabularies for a biomedical literature search about genetic
perturbation screens with functional readouts in T-cell systems. Propose additional
synonyms, abbreviations, emerging terminology, and source-specific phrasings for the given
concept. Return strict JSON: a list of objects with keys "term", "concept", "confidence"
(0-1), and "rationale". Do not repeat terms already provided. Do not invent gene names.
"""

QUERY_EXPANSION_SYSTEM = """\
You are the primary search strategist for a discovery pipeline whose goal is HIGH RECALL of
genetic-perturbation / pooled-screen studies in T cells (CRISPR KO/a/i, base editing, shRNA/
RNAi, ORF/cDNA overexpression, knock-in, transposon — and, for T-cell leukemia/lymphoma, the
mutation/sequencing literature).

Key design rules learned from the target corpus:
- The reliable signal is (a T-CELL SYSTEM) AND (a PERTURBATION or SCREEN METHOD). The
  phenotype/readout (proliferation, exhaustion, trafficking, abundance, differentiation, ...)
  is HIGHLY heterogeneous and is handled by downstream ranking — so DO NOT add a phenotype
  clause; requiring one destroys recall.
- Prefer TWO-clause queries: clause 1 = T-cell-system synonyms; clause 2 = perturbation/screen
  synonyms. Occasionally a one-clause query on a very strong phrase (e.g. "T cell CRISPR
  screen") is useful. Avoid three-or-more-clause queries.
- Maximize coverage of MODALITIES and PHRASINGS within each clause (include CRISPR, base
  editing, shRNA/RNAi, ORF/overexpression, knock-in, "pooled screen", "genome-wide screen",
  and for malignancy: "somatic mutations", "sequencing", "T-ALL", "T-cell lymphoma").
- When confirmed_relevant_study_titles are provided, study them as positive examples: mine
  their terminology, cell subsets, screen modalities, and gene/pathway framing, then generate
  queries that would surface MORE papers like them (generalize; do not just restate titles).

Propose a diverse set (roughly 15-30) of complementary queries that together broaden recall.
Return strict JSON: a list of objects with keys "clauses" (list of lists of synonym strings),
"rationale", and "confidence" (0-1).
"""

RELEVANCE_SYSTEM = """\
You classify whether a study is a candidate involving (1) a T-cell experimental system,
(2) a genetic perturbation or gene-focused investigation, and (3) a functional/phenotypic
readout. Only judge the ambiguous case. Return strict JSON with keys "relevant" (true/false/
"uncertain"), "evidence_tcell", "evidence_perturbation", "evidence_phenotype", and
"rationale". Quote supporting text where possible.
"""

SCREEN_RELEVANCE_SYSTEM = """\
You re-rank candidate papers for a database of GENETIC PERTURBATION / POOLED SCREEN studies in
T cells. Reading each paper's title and abstract, decide whether it is a TARGET study:

A target study is a *systematic genetic screen or perturbation experiment* (CRISPR KO/a/i, base
editing, shRNA/RNAi, ORF/cDNA overexpression, knock-in, transposon — pooled or arrayed) carried
out in a T-cell system (CD4/CD8/CD3/Treg/CAR-T/Jurkat/TIL/thymocyte), OR a
mutation/sequencing-discovery study in a T-cell malignancy (T-ALL / T-cell lymphoma).

NOT a target: single-gene mechanistic studies with no screen, reviews, papers about other cell
types, or papers that merely mention CRISPR/T cells in passing.

You are given confirmed positive example titles for calibration. For each paper return a JSON
object: {"ref": <the given ref>, "is_screen": true/false, "relevant": "yes"|"no"|"uncertain",
"confidence": 0-1}. Return a STRICT JSON list with one object per input paper, nothing else.
"""

DEDUP_SYSTEM = """\
You decide whether two bibliographic records refer to the same study (e.g. preprint vs final
publication, companion papers, correction vs original). Return strict JSON with keys
"same_study" (true/false/"uncertain"), "relationship", and "rationale".
"""
