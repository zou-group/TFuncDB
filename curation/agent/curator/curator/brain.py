"""The central orchestrator.

Opus 4.8 at high effort, carrying the entire SCHEMA.md as its (cached) system prompt.
It drives the run through tools: triage the supplement, read the chosen table and the
whole manuscript, decide how many screens the study contains by applying the schema's
own splitting rule, curate each screen block by block through the extraction and
validation sub-agents, then build the database.

The screen-count decision is the brain's, and it is the one decision this package is
really about. It is not inferred from a column, a filename, or a merge heuristic: the
brain states, per screen, which schema rule makes it a separate screen and which rows
of the source table belong to it. `db.py` then applies that statement mechanically.
"""

from __future__ import annotations

import json
import re
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from concurrent.futures import ThreadPoolExecutor

from . import db, genes, mappings, sources
from .agents import extract as extract_agent
from .agents import resolve as resolve_agent
from .agents import triage as triage_agent

#: Concurrent sub-agent calls. Sub-agent work is embarrassingly parallel — extractions
#: are mutually independent and each validation depends only on its own extraction — and
#: the first run spent 31 of its 35 minutes doing it one call at a time. Kept modest
#: because every call carries a ~53k-token prefix and the ceiling is the org's token
#: rate limit, not CPU.
CONCURRENCY = int(os.environ.get("CURATOR_CONCURRENCY", "6"))

#: The ONLY reasons an in-scope inventory item may be left undeclared. Every one says the item
#: is not a screen this schema curates. None says "its numbers are missing".
#:
#: Data availability is deliberately absent. A screen whose per-target values are unpublished,
#: partial, per-donor, unsummarised or without a p-value/FDR is still a screen — SCHEMA records
#: it as `identified_not_curated` precisely so that it stays findable. Before this vocabulary
#: the reason was free text and the finish gate accepted any non-empty string, so on goodman the
#: agent found 20 in-scope arms, curated the 6 that had LFC + p + FDR, and excluded the other 14
#: with reasons like "not declared because the per-domain cytokine table provides log2 fold
#: changes/ranks but no p-value" — dropping CD69, IL-2, IFN-gamma and proliferation from the
#: inventory entirely, and passing the gate.
EXCLUSION_CATEGORIES = {
    # There is deliberately no "arrayed" category. SCHEMA.md admits
    # `intervention_library_mode = "arrayed"` and gates scope only on the 10-target
    # floor, so being arrayed is a property to RECORD, never a reason to exclude.
    # Offering it as a category is how Chen 2025 came back with zero screens while
    # Hiatt 2022's arrayed 90-gene panel -- log2FC, Wilcoxon p, FDR and SE per gene
    # across three timepoints -- was curated in the same batch, from the same rules.
    "below_target_floor": "fewer than 10 distinct targets perturbed",
    "not_t_cells": "the library went into cells that are not T cells",
    "molecular_profiling": "single-cell / bulk transcriptomic or proteomic profiling readout",
    "not_an_experiment": "a reproducibility, method-validation or re-analysis statement "
                         "about another screen (donor-vs-donor correlation, a re-analysis of "
                         "published data), not a separate experiment. NOT for a dropout / "
                         "fitness comparison of the library against plasmid, input or "
                         "unsorted cells: that is a readout even when labelled QC",
    "duplicate": "the same results are already declared from another table (§5.5)",
    "no_library_wide_result": "the paper reports NO per-target result for this arm anywhere — "
                              "no table column and no figure plotting the library's targets; "
                              "only a Methods mention, a follow-up of one or a few hit "
                              "constructs, or a summary of the top-N hits. NOT for arms "
                              "whose results are figure-only, per-donor only, or lack a "
                              "p-value: those are data-less readouts (§5.4)",
}

#: SCOPE OF A RUN.
#:   "functional"  (default) the scope of SCHEMA.md and of the corpus: pooled AND arrayed
#:                 functional screens with at least 10 targets. "arrayed" is therefore not an
#:                 exclusion category.
#:   "pooled"      pooled screens only. This is the scope the benchmark reference was curated
#:                 with and the published comparison was run under; `prompts/brief_v16.md` is
#:                 written for it. Arrayed experiments are out of scope and are excluded under
#:                 their own category.
SCOPES = ("functional", "pooled")
_ARRAYED = {"arrayed": "one perturbation per well / per culture, not a pooled screen"}


def exclusion_categories(scope: str = "functional") -> dict:
    """The exclusion vocabulary of a scope ("arrayed" first under `pooled`)."""
    return {**_ARRAYED, **EXCLUSION_CATEGORIES} if scope == "pooled" else EXCLUSION_CATEGORIES



def _parallel(items: list, work, *, warm_first: bool = False) -> list:
    """Map `work` over `items` with a thread pool, preserving input order.

    `warm_first` runs the first item alone. Concurrent requests sharing a prefix that is
    not yet cached all miss and all pay the write premium, so one call goes ahead to
    write the entry and the rest read it.
    """
    if not items:
        return []
    out = []
    rest = items
    if warm_first:
        out.append(work(items[0]))
        rest = items[1:]
    if rest:
        with ThreadPoolExecutor(max_workers=max(1, CONCURRENCY)) as pool:
            out.extend(pool.map(work, rest))
    return out

BRIEF = """\
You are curating one published study into a screen-metadata database. The complete \
schema you are curating to is reproduced above, verbatim — it is the authority on what \
a screen is, what a readout is, which fields exist, which are mandatory, and which \
values each field may take.

Work in this order:

1. `run_triage` — find which supplementary sheet holds the per-target effect data.
2. The manuscript is reproduced in full above, after the schema — read it there; \
`read_manuscript` only points back to it. `read_table` returns a small table verbatim and \
a large one as its COMPLETE structure: every column, every distinct value of every \
low-cardinality column with its exact row count, and every combination of those columns \
with its row count — all computed over every row, so the experimental axes that decide \
the screen count are never sampled. To check anything about the rows — how many targets \
an arm has, whether a column is constant within a group, which values co-occur — use \
`query_table` (SQL over the whole sheet) rather than reading rows and counting by eye. \
`read_rows` shows literal rows when you need to see them.
3. `declare_screens` — decide how many screens this study contains, and say why. \
Apply the schema's own rule: differences in the cellular system or the intervention \
make separate screens; differences in the assay or the phenotype are readouts within \
one screen. For each screen say where its numbers are and which rows are its own, and \
list its readouts. Screens are not obliged to share a sheet: if one lives in a \
different workbook, give that screen its own `file` and `sheet`. If a sheet is wide — \
one column of effect values per readout rather than one block of rows — give each \
readout its `effect_columns` instead of a row filter. Under-splitting is the damaging \
error, because two arms folded into one screen collide on the primary key and one is \
lost; say in your rationale which rule you applied and to what.
4. `curate_all` — runs an extraction sub-agent over each schema block of each screen. \
Read what comes back: it reports which mandatory fields were filled and which were not, \
with the reason.
5. `check_must_fields` — the mandatory fields still empty, across every screen. Nothing \
audits your extractions for you; this is where you do it. For each gap, decide: do the \
sources actually support a value the sub-agent missed? If so `recurate_block` and say in \
the guidance exactly where the evidence is. If not, the gap is a finding, and you will \
report it at `finish`.
6. `check_mappings` — confirm every per-row column mapping actually resolves against \
the sheets. A mapping names a column, a file and an operation; if any of them is not \
real the field is not empty-because-unreported, it is broken, and the build will refuse \
to report success. Fix it with `recurate_block` on `effect` before going on — do NOT \
re-run `curate_all` to repair one block: it re-extracts every block of every screen. \
Re-declare screens only if the screen partition itself was wrong. \
Re-declaring does NOT discard curation: screens whose data source is unchanged keep \
their curated blocks (the reply lists which were kept), and `curate_all` then curates \
only what is missing.
7. `resolve_targets` — resolve each screen's target labels to Ensembl identifiers. This \
MUST come after curation, because it uses each screen's curated organism.
8. `build_database`, then `finish`. If the build comes back `status: "incomplete"`, it \
has unresolved mappings: repair them and build again rather than finishing on it. \
`finish` requires `unfilled_must_fields` to account for every mandatory field you are \
leaving empty — it refuses while any is unexplained. An empty mandatory field is a \
finding worth reporting; an unremarked one is indistinguishable from an oversight.

Some mandatory fields are NOT extracted and will not appear in what the sub-agents \
return: identifiers the schema defines as a hash, counts over the curated data, the \
expected-effect pair the schema derives from the intervention mode, and the annotation \
release. They are computed after everything else, from the decisions you and the \
sub-agents make. Do not treat them as gaps.

You are not on a budget. Read whole documents. If you are unsure whether a table holds \
what you think it holds, page through its rows and look."""

BRIEF_V3 = """\
You are curating one published study into a screen-metadata database. The complete \
schema you are curating to is reproduced above, verbatim — it is the authority on what \
a screen is, what a readout is, which fields exist and which values each may take.

SCOPE: curate the study's FUNCTIONAL SCREENS — genome-wide or library screens, including \
secondary or validation mini-pools, sublibraries and in vivo screens, every condition and \
readout of each. BOTH pooled and ARRAYED screens are in scope: `intervention_library_mode` \
takes `"pooled"` or `"arrayed"`, and SCHEMA.md sets no other gate on how the perturbations \
were delivered. Record which one it was in that field and curate either. An arrayed panel \
of 90 genes with a log fold change, a p-value and an FDR per gene is a screen; do not \
discard it for lacking pooled competition. OUT of scope: single-cell / Perturb-seq / \
CROP-seq / transcriptomic or chromatin profiling (the readout is a molecular profile, not \
one effect per target), and experiments with FEWER THAN 10 distinct targets — that floor \
is the only scale rule, and it is the one in SCHEMA.md §scope-scale. An in-scope screen \
whose mandatory effect fields cannot be filled is NOT dropped: it is declared with \
`screen_curation_status` of `"identified_not_curated"` and a reason, so it stays \
discoverable. Declaring zero screens is right only when the study contains no screen at all.

Your job is the STRUCTURE of the study and WHERE its numbers are. Descriptive metadata is \
filled afterwards by sub-agents. Work in this order:

1. `inventory_screens` — a list, read from the MANUSCRIPT, of every screen x readout x \
condition the paper describes, each marked in or out of scope. This is your checklist: \
at `finish`, every in-scope item must be covered by a declared screen or readout, or \
listed in `excluded_inventory` with a reason.
2. `run_triage` lists every sheet of every supplementary file. The manuscript is in your \
instructions above. Use `read_table` (complete structure of a sheet) and `query_table` \
(SQL over every row) to find where each inventory item's per-target results are.
3. `declare_screens` — one call. Differences in cellular system or intervention make \
separate screens; differences in assay, phenotype or condition are readouts of one \
screen. For every readout that HAS a per-target table, give its rows (file/sheet/\
row_filter) AND its `effect_columns`: which column holds effect_logfc, effect_pvalue, \
effect_fdr (whichever the study publishes; omit what it does not). The reply checks every \
mapping against the real sheet; fix any it rejects before curating. For an in-scope \
screen whose per-target results are NOT published, or only in a form the schema cannot \
hold (e.g. per-donor values with no per-target summary, which you must not average), \
still declare it — set `data: "none"`, give `not_curated_reason`, and list its readouts. \
Tag every screen or readout with the `inventory_id`(s) it covers.
4. `curate_all` — sub-agents fill the descriptive metadata of every screen.
5. `check_must_fields`; `recurate_block` with guidance only where the sources support a \
value a sub-agent missed.
6. `resolve_targets`, `build_database`, `finish` (accounting for every empty mandatory \
field and every in-scope inventory item).

Re-declaring keeps the curation of unchanged screens; avoid it unless the partition was \
wrong. Some mandatory fields are computed after everything else (hash ids, counts, the \
expected-effect pair, the annotation release) — they are not gaps."""

TOOLS = [
    {"name": "inventory_screens",
     "description": "Read the manuscript and list every screen x readout x condition it "
                    "describes, each marked in or out of scope with a reason and an "
                    "evidence quote, and where its per-target results are said to be. "
                    "Your checklist for declare_screens and finish.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_sources",
     "description": "List every source file provided for this study, with sizes.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "read_manuscript",
     "description": "The manuscript is already in your instructions, in full, after the "
                    "schema. This tool only says so.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "query_table",
     "description": "Run a read-only SQL query (DuckDB dialect) over EVERY row of one "
                    "sheet, registered as table `t`. Quote column names with double "
                    "quotes. Use it to count, group and verify: e.g. SELECT \"Arm\", "
                    "count(*), count(DISTINCT \"Gene\") FROM t GROUP BY ALL. Answers of "
                    "more than 200 rows are cut and the reply says so, with the true size.",
     "input_schema": {"type": "object",
                      "properties": {"file": {"type": "string"},
                                     "sheet": {"type": "string"},
                                     "sql": {"type": "string"}},
                      "required": ["file", "sql"]}},
    {"name": "run_triage",
     "description": "Run the triage sub-agent over every supplementary sheet: which "
                    "hold per-target screen effect data, and which is primary.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "sheet_index",
     "description": "Sheet names, row/column counts and the first row as stored, for one file.",
     "input_schema": {"type": "object",
                      "properties": {"file": {"type": "string"}}, "required": ["file"]}},
    {"name": "read_table",
     "description": "Read a sheet. Returns every row verbatim when the table fits the "
                    "token budget, otherwise a complete structural description (every "
                    "column, every distinct value of every low-cardinality column with "
                    "exact row counts, every combination of those columns with its row "
                    "count). The reply states which mode you got.",
     "input_schema": {"type": "object",
                      "properties": {"file": {"type": "string"}, "sheet": {"type": "string"}},
                      "required": ["file"]}},
    {"name": "read_rows",
     "description": "Literal rows from a sheet: offset and limit (default 50, at most "
                    "500 per call; the reply gives the total and the next offset). To "
                    "count or check rows use `query_table` instead.",
     "input_schema": {"type": "object",
                      "properties": {"file": {"type": "string"}, "sheet": {"type": "string"},
                                     "offset": {"type": "integer"},
                                     "limit": {"type": "integer"}},
                      "required": ["file"]}},
    {"name": "set_table_header",
     "description": "Declare which row of a sheet holds the column names (0-based; "
                    "header=1 means row 2). Use it when a sheet's columns come back as "
                    "'Unnamed: N', or when read_table warns the header offset looks "
                    "wrong: that means the publisher put the table's title in row 1 and "
                    "the real header is sitting in the first data row. Returns the "
                    "corrected column names. Every later read of that sheet, including "
                    "the one the build maps, uses the offset you set, so set it BEFORE "
                    "declaring mappings and then name the real column names.",
     "input_schema": {"type": "object",
                      "properties": {"file": {"type": "string"},
                                     "sheet": {"type": "string"},
                                     "header": {"type": "integer"}},
                      "required": ["file", "header"]}},
    {"name": "declare_screens",
     "description": "State how many screens this study contains and where each one's "
                    "numbers live. Required before curation.\n"
                    "A screen or a readout may sit in a different file or sheet from the "
                    "study default — give it its own `file`/`sheet` and it will be read "
                    "from there. If a table is WIDE, one column of effect values per "
                    "readout, give each readout an `effect_columns` mapping instead of a "
                    "row filter. Anything you omit is inherited: readout, then screen, "
                    "then the study default.",
     "input_schema": {
         "type": "object",
         "properties": {
             "primary_file": {"type": "string",
                              "description": "default file, for screens that do not "
                                             "name their own"},
             "primary_sheet": {"type": "string"},
             "target_column": {"type": "string",
                               "description": "the column holding the perturbed target"},
             "screens": {
                 "type": "array",
                 "items": {
                     "type": "object",
                     "properties": {
                         "screen_key": {"type": "string"},
                         "title": {"type": "string"},
                         "rationale": {"type": "string",
                                       "description": "which schema rule makes this a "
                                                      "separate screen, and from what"},
                         "file": {"type": "string",
                                  "description": "only if this screen's rows are NOT in "
                                                 "the primary file"},
                         "sheet": {"type": "string"},
                         "target_column": {"type": "string",
                                           "description": "only if it differs here"},
                         "row_filter": {"type": "object",
                                        "description": "column -> value; selects this "
                                                       "screen's rows from its sheet. "
                                                       "Empty when the whole sheet is "
                                                       "the screen."},
                         "data": {"type": "string",
                                  "description": "`table` (default) or `none` — the "
                                                 "screen's per-target results are not "
                                                 "published in a curatable form; it is "
                                                 "recorded as identified_not_curated"},
                         "not_curated_reason": {"type": "string"},
                         "inventory_ids": {"type": "array", "items": {"type": "string"}},
                         "readouts": {
                             "type": "array",
                             "items": {
                                 "type": "object",
                                 "properties": {
                                     "readout_key": {"type": "string"},
                                     "inventory_ids": {"type": "array",
                                                       "items": {"type": "string"}},
                                     "file": {"type": "string"},
                                     "sheet": {"type": "string"},
                                     "target_column": {"type": "string"},
                                     "row_filter": {"type": "object"},
                                     "row_grain": {
                                         "type": "string",
                                         "description":
                                             "`one_row_per_target` (default) — each "
                                             "selected row is one target. "
                                             "`repeated_per_target` — the sheet has one "
                                             "row per GUIDE but the effect columns "
                                             "already hold the gene-level value repeated "
                                             "on every guide row of that gene; the build "
                                             "keeps one row per target, after verifying "
                                             "the values really are identical within "
                                             "each target. Use this instead of leaving "
                                             "duplicate rows to collide on the primary "
                                             "key."},
                                     "effect_columns": {
                                         "type": "object",
                                         "description":
                                             "schema effect field -> where THIS "
                                             "readout's value comes from. Either a bare "
                                             "column name in this readout's own sheet, "
                                             "e.g. {\"effect_logfc\": \"lfc_IL2\"}, "
                                             "or the structured form: {\"source\": "
                                             "{\"file\": \"out_screen_pval.csv\"}, "
                                             "\"value\": {\"operation\": \"column\", "
                                             "\"column\": \"il4\"}, \"join\": "
                                             "{\"left_key\": \"gene\", \"right_key\": "
                                             "\"gene\", \"cardinality\": "
                                             "\"one_to_one\"}}. `value.operation` may "
                                             "also be `choose_by_sign` with "
                                             "direction_column / negative_column / "
                                             "positive_column / zero_policy. A file "
                                             "name written into a column string is not "
                                             "parsed — it is a column that does not "
                                             "exist. `value.transform` undoes a log "
                                             "scale AFTER the column is read: use "
                                             "\"pow10\" for a column stored as log10(p) "
                                             "(values <= 0, e.g. `logFDR.*`) and "
                                             "\"neg_pow10\" for -log10(p) (values >= 0). "
                                             "Use it rather than leaving a published "
                                             "p-value or FDR unmapped; a mandatory "
                                             "effect field left empty withholds the "
                                             "whole screen. It composes with "
                                             "choose_by_sign, which is what a source "
                                             "with one log column per tail needs."},
                                 },
                                 "required": ["readout_key"],
                             },
                         },
                     },
                     "required": ["screen_key", "title", "rationale", "row_filter"],
                 },
             },
             "excluded": {"type": "string",
                          "description": "rows or sheets deliberately NOT curated, and why"},
             "excluded_inventory": {
                 "type": "array",
                 "description": "in-scope inventory items deliberately not declared, and why. "
                                "ONLY for an item that is not a curatable screen at all — "
                                "see `category`. An item whose per-target numbers are "
                                "missing, partial, per-donor, unsummarised or lack a "
                                "p-value/FDR is NOT excluded: declare it as a screen or "
                                "readout with `data: \"none\"` and that reason.",
                 "items": {"type": "object",
                           "properties": {
                               "inventory_id": {"type": "string"},
                               "category": {"type": "string", "enum": list(EXCLUSION_CATEGORIES),
                                            "description": "why this is not a screen to "
                                            "curate: " + "; ".join(
                                                f"`{k}` = {v}" for k, v in
                                                EXCLUSION_CATEGORIES.items())},
                               "reason": {"type": "string"}},
                           "required": ["inventory_id", "category", "reason"]}},
         },
         "required": ["primary_file", "primary_sheet", "target_column", "screens"]}},
    {"name": "check_mappings",
     "description": "Validate every declared column mapping against the real sheets: "
                    "does the file exist, the sheet, every named column; is the "
                    "operation supported; does a foreign table declare a join whose "
                    "keys exist and whose cardinality holds. Reports what will not run, "
                    "and how many output rows depend on it.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "check_must_fields",
     "description": "Every mandatory field that is still empty, across every screen and "
                    "readout, with the reason the extraction sub-agent gave for it. "
                    "Deterministic and free. Run this after curation: `finish` refuses "
                    "until every gap has been either filled or accounted for.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "curate_all",
     "description": "Curate every declared screen that is not yet curated: one batched "
                    "extraction call per schema block. Screens kept across a "
                    "re-declaration are skipped, so after re-declaring this only pays for "
                    "what changed. Effect mappings are checked against the real sheets "
                    "and a broken one is re-extracted once with the error. Returns "
                    "per-block mandatory-field coverage.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "curate_screen",
     "description": "Curate one declared screen only. Use for a targeted re-run; "
                    "`curate_all` is the normal path.",
     "input_schema": {"type": "object",
                      "properties": {"screen_key": {"type": "string"}},
                      "required": ["screen_key"]}},
    {"name": "resolve_targets",
     "description": "Resolve every screen's target labels to Ensembl gene identifiers, "
                    "using that screen's CURATED organism. Must run after curation. A "
                    "sub-agent adjudicates any label the lookup cannot place — aliases, "
                    "multi-gene constructs, controls, non-gene units — and reports "
                    "whether the screen's perturbed unit is a gene at all.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "recurate_block",
     "description": "Re-run extraction and validation for one block of one screen, with "
                    "extra guidance you supply.",
     "input_schema": {"type": "object",
                      "properties": {"screen_key": {"type": "string"},
                                     "block": {"type": "string"},
                                     "guidance": {"type": "string"}},
                      "required": ["screen_key", "block", "guidance"]}},
    {"name": "build_database",
     "description": "Build the DuckDB from the declared screens and the curated blocks.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "finish",
     "description": "End the run with a summary of what was curated and what is "
                    "uncertain. Refused while any mandatory field is empty and "
                    "unaccounted for, or while the last build is incomplete.",
     "input_schema": {
         "type": "object",
         "properties": {
             "summary": {"type": "string"},
             "unfilled_must_fields": {
                 "type": "array",
                 "description": "Every mandatory field you are leaving empty, and why "
                                "the study does not support a value. Must cover every "
                                "gap `check_must_fields` reports.",
                 "items": {
                     "type": "object",
                     "properties": {
                         "screen_key": {"type": "string"},
                         "block": {"type": "string"},
                         "readout": {"type": "string",
                                     "description": "empty for a screen-scoped block"},
                         "field": {"type": "string"},
                         "reason": {"type": "string",
                                    "description": "what you looked at, and why it does "
                                                   "not support a value"},
                     },
                     "required": ["screen_key", "block", "readout", "field", "reason"],
                     "additionalProperties": False,
                 },
             },
         },
         "required": ["summary"]}},
]

#: SCHEMA.md §screen-splitting: `cellular_system_*` and `intervention_*` are
#: screen-constant, `assay_*` and `phenotype_*` vary along the readout axis. So the
#: screen-constant blocks are curated once per screen and the readout blocks once per
#: readout. Curating assay/phenotype per screen would flatten exactly the axis the
#: schema uses to distinguish two readouts of one screen.
SCREEN_BLOCKS = ("screen", "cellular_system", "intervention", "target", "effect")
READOUT_BLOCKS = ("assay", "phenotype")
BLOCK_ORDER = SCREEN_BLOCKS + READOUT_BLOCKS
#: v3, screens with more than one readout: the `effect` block is ALSO curated once per
#: readout, for its descriptive fields (`effect_control_definition`,
#: `effect_statistical_test`). The comparison a readout is computed against and the test that
#: scores it routinely differ between readouts of one screen — a chronic-vs-acute contrast and
#: a tumour-vs-input contrast; a mixed model for expansion and DESeq2 for a FlowSeq sort — and a
#: single screen-level sentence either picks one or lists all of them for every readout
#: (11-study run: 32 of 64 control definitions scored vacuous/underspecified, most of them
#: "readout-specific: X uses ..., Y uses ..."). The screen-level block stays the fallback.
READOUT_EFFECT = ("effect",)


@dataclass
class State:
    sources_dir: Path
    manuscript_path: Path
    out_dir: Path
    table_budget: int = 600_000
    #: Budget for the table view that goes in EVERY sub-agent's cached prefix.
    #: Deliberately far below `table_budget`: the brain reads a table once, but this text
    #: is re-read on every one of ~100 sub-agent calls. Freimer's sheet fitted the 600k
    #: budget, so it went out verbatim — 386k characters, 292k cached tokens per call,
    #: $13.70 of that run spent re-reading gene rows no metadata field is extracted from.
    #: A sub-agent maps columns; it needs the structure, not 1,348 rows of it.
    subagent_table_budget: int = 25_000
    #: `--notes`: a human curator's statement about this study's sources, verbatim. Goes
    #: to the orchestrator's user turn and to the target-resolution sub-agent; it is
    #: never a curated value and never overrides the schema.
    notes: str = ""
    #: one extraction call per block covering every unit, instead of one per unit
    batch_extract: bool = True
    extract_effort: str = "medium"
    #: curation lessons distilled from expert feedback on earlier studies (self-improvement)
    playbook: str = ""
    #: sha1(block, unit context, table view, playbook) -> extraction, for incremental re-curation
    extract_cache: dict = field(default_factory=dict)
    #: v3: orchestrator declares structure + mappings; a cheap model fills metadata
    v3: bool = False
    scope: str = "functional"
    metadata_model: Optional[str] = None
    inventory: Optional[dict] = None
    manuscript: str = ""
    files: list[dict] = field(default_factory=list)
    triage: Optional[dict] = None
    declaration: Optional[dict] = None
    table_view_text: str = ""
    #: screen_key -> {"screen": n, "readouts": {rk: n}} measured at declaration time
    row_counts: dict[str, dict] = field(default_factory=dict)
    #: screen_key -> {block -> curated block}
    curated: dict[str, dict] = field(default_factory=dict)
    #: screen_key -> target resolution (Ensembl ids, release, verdict)
    resolutions: dict[str, dict] = field(default_factory=dict)
    db_result: Optional[dict] = None
    #: mandatory fields left empty, as accounted for at `finish`
    must_gaps: list = field(default_factory=list)
    must_checked: bool = False
    finished: bool = False
    summary: str = ""


def _resolve(state: State, name: Optional[str]) -> Optional[str]:
    """Match a model-supplied file reference to a real path, by name or suffix."""
    if not name:
        return None
    # An exact name or path wins over a suffix match: with only the suffix test,
    # `TableS1.xlsx` resolved to `Supplementary_TableS1.xlsx` whenever that sorted first.
    for f in state.files:
        if name in (f["name"], f["path"]):
            return f["path"]
    for f in state.files:
        if f["path"].endswith(name) or f["name"].endswith(name):
            return f["path"]
    return None


def must_gaps(schema, state: "State", only: Optional[str] = None) -> list[dict]:
    """Every mandatory field that is empty, with the reason extraction gave for it.

    This is a fact about the record, not a judgement about it, so it is computed rather
    than asked of a model. Derived fields are excluded: they are filled at build time
    from the declarations and are not gaps.

    The extractor's own `must_field_report` supplies the reason. That report was always
    the better half of what the validator produced — when the two overlapped, the
    validator was usually restating it in different words.
    """
    from . import derived
    out: list[dict] = []

    specs = {sp["screen_key"]: sp for sp in (state.declaration or {}).get("screens", [])}
    PER_ROW = {"target_name", "effect_logfc", "effect_pvalue", "effect_fdr",
               "effect_standard_error"}

    def declared_maps(screen_key) -> set:
        """v3: per-row fields the orchestrator mapped in the declaration itself."""
        sp = specs.get(screen_key) or {}
        out = {"target_name"} if not db.is_data_less(sp) else set()
        for r in db.readouts_of(sp) if sp else []:
            out |= set((r.get("effect_columns") or {}).keys())
        return out

    def scan(screen_key, block, readout, blk):
        scope = [f for f in schema.block(block).must if f not in derived.DERIVED]
        sp = specs.get(screen_key) or {}
        if db.is_data_less(sp):
            # identified_not_curated: per-row fields cannot exist and are not gaps
            scope = [f for f in scope if f not in PER_ROW]
        filled = {f["field"] for f in (blk or {}).get("fields", [])
                  if str(f.get("value", "")).strip()}
        mapped = {m.get("schema_field") for m in (blk or {}).get("column_mapping", [])}
        if getattr(state, "v3", False):
            # a statistic the study does not publish is legitimately unmapped; only the
            # effect size itself is required of a data-bearing screen
            dm = declared_maps(screen_key)
            mapped |= dm
            if block == "effect" and not db.is_data_less(sp) and dm & PER_ROW:
                scope = [f for f in scope if f not in PER_ROW or f in dm
                         or f == "effect_logfc"]
        reasons = {r.get("field"): r.get("reason", "")
                   for r in (blk or {}).get("must_field_report", [])
                   if str(r.get("status", "")).startswith("unavailable")}
        for f in scope:
            if f in filled or f in mapped:
                continue
            out.append({"screen_key": screen_key, "block": block,
                        "readout": readout or "", "field": f,
                        "extractor_reason": reasons.get(
                            f, "(the extraction sub-agent did not say)")})

    for key, entry in (state.curated or {}).items():
        if only and key != only:
            continue
        for block, blk in (entry.get("blocks") or {}).items():
            scan(key, block, "", blk)
        for rk, blocks in (entry.get("readouts") or {}).items():
            for block, blk in (blocks or {}).items():
                if block in READOUT_EFFECT:
                    continue            # a per-readout refinement; the screen block is audited
                scan(key, block, rk, blk)
    return out


def _resolve_mapping_files(state: State, spec) -> list[str]:
    """Turn a mapping's declared `file` into a real path, in place.

    The model names a file; only the orchestrator knows where the study's files are. An
    unresolvable name is returned rather than raised, so the caller can report every bad
    reference at once instead of one per round trip.
    """
    if not isinstance(spec, dict):
        return []
    unknown = []
    for holder in (spec, spec.get("source") if isinstance(spec.get("source"), dict) else None):
        if not holder or not holder.get("file"):
            continue
        path = _resolve(state, holder["file"])
        if path:
            holder["path"] = path
        elif not holder.get("path"):
            unknown.append(holder["file"])
    return unknown


def _resolve_all_mapping_files(state: State) -> list[str]:
    """Every mapping an extraction sub-agent produced, across every screen and readout."""
    unknown: list[str] = []
    for entry in state.curated.values():
        slots = [entry.get("blocks", {})] + list(entry.get("readouts", {}).values())
        for slot in slots:
            for blk in (slot or {}).values():
                for m in (blk or {}).get("column_mapping", []):
                    unknown += _resolve_mapping_files(state, m)
    return unknown


INVENTORY_SCHEMA = {"type": "object", "properties": {"items": {"type": "array", "items": {
    "type": "object", "properties": {
        "inventory_id": {"type": "string", "description": "short id, e.g. inv01"},
        "experiment": {"type": "string", "description": "what was screened, in which cells"},
        "readout": {"type": "string"},
        "condition": {"type": "string", "description": "the arm/condition/selection, if any"},
        "format": {"type": "string",
                   "description": "pooled | arrayed | single_cell_or_omics | other"},
        "n_targets_stated": {"type": "string"},
        "in_scope": {"type": "boolean"},
        "scope_reason": {"type": "string"},
        "where_results_are": {"type": "string",
                              "description": "which supplementary table/sheet holds its "
                                             "per-target results, or 'not published'"},
        "evidence_quote": {"type": "string"}},
    "required": ["inventory_id", "experiment", "readout", "condition", "format",
                 "n_targets_stated", "in_scope", "scope_reason", "where_results_are",
                 "evidence_quote"],
    "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False}

INVENTORY_PROMPT = """\
List every screen the manuscript describes, one item per screen x readout x condition \
(each sorted marker, each selection condition, each cell context is its own item). Mark \
an item in_scope when it is a functional screen with at least 10 distinct targets — \
genome-wide or library screens, secondary/validation mini-pools, sublibraries, in vivo \
screens — whether the perturbations were delivered POOLED or ARRAYED. Both are in scope; \
which one it was belongs in `intervention_library_mode`, not in the scope decision. Mark \
OUT of scope: single-cell / Perturb-seq / CROP-seq / transcriptomic or chromatin \
profiling, and anything with fewer than 10 distinct targets. Quote the sentence that \
establishes each item. Say \
where its per-target results are (which supplementary table/sheet, as named in the \
sheet list, or which figure panel), or 'not published'.

EVIDENCE TEST. An arm is an item only if the paper reports a per-target result for it \
ACROSS THE LIBRARY somewhere: a table column, or a figure panel plotting the library's \
targets one by one (volcano, rank plot, scatter of every target, heat map of every member). \
Figure-only is fine. Mark OUT of scope, with scope_reason starting \
"no library-wide result:", an arm that has none — a condition mentioned only in Methods \
(e.g. a CD19-negative co-culture arm for which no per-target cytokine values are shown), \
a follow-up of one or a few hit constructs over timepoints or doses (one construct's \
fold change at weeks 1, 2, 3 is not three library readouts — the library readout is the \
timepoint the volcano shows), or a summary of top hits (box plots of the top-100 hits at \
higher stimulation levels). A dropout / fitness comparison of the library against the \
plasmid, input or unsorted population IS an item even when the paper presents it as \
quality control, because it is a per-target result for the whole library. Sentences such \
as "dropout of essential genes confirmed the screen quality (fig. S5)" or "genes with a \
significant fitness defect were removed from the gene list" announce one — the \
comparison was computed for every target — so list it as its own item (one per screen it \
was computed for), with the figure as where_results_are. The composition of the input or \
baseline library itself (barcode representation, evenness, per-construct knock-in \
efficiency before any selection) is NOT an item: it is the comparator other readouts are \
computed against, with no selection applied."""

_SCOPE_FUNCTIONAL = """\
an item in_scope when it is a functional screen with at least 10 distinct targets — \
genome-wide or library screens, secondary/validation mini-pools, sublibraries, in vivo \
screens — whether the perturbations were delivered POOLED or ARRAYED. Both are in scope; \
which one it was belongs in `intervention_library_mode`, not in the scope decision. Mark \
OUT of scope: single-cell / Perturb-seq / CROP-seq / transcriptomic or chromatin \
profiling, and anything with fewer than 10 distinct targets. Quote the sentence that \
establishes each item. Say \
"""
_SCOPE_POOLED = """\
an item in_scope when it is a POOLED functional screen with at least 10 targets — \
genome-wide or library screens, pooled secondary/validation mini-pools, sublibraries, \
pooled in vivo screens. Mark OUT of scope: arrayed experiments (one perturbation per \
well), single-cell / Perturb-seq / CROP-seq / transcriptomic or chromatin profiling, and \
anything with fewer than 10 targets. Quote the sentence that establishes each item. Say \
"""
assert INVENTORY_PROMPT.count(_SCOPE_FUNCTIONAL) == 1


def inventory_prompt(scope: str = "functional") -> str:
    """The inventory instructions for a scope; only the in-scope paragraph differs."""
    if scope == "pooled":
        return INVENTORY_PROMPT.replace(_SCOPE_FUNCTIONAL, _SCOPE_POOLED)
    return INVENTORY_PROMPT


def _tools(scope: str = "functional") -> list:
    """TOOLS with the exclusion vocabulary of `scope` in `declare_screens`."""
    if scope != "pooled":
        return TOOLS
    import copy
    cats, base = exclusion_categories(scope), list(EXCLUSION_CATEGORIES)
    tools, patched = copy.deepcopy(TOOLS), 0

    def walk(node):
        nonlocal patched
        if isinstance(node, dict):
            if node.get("enum") == base:
                node["enum"] = list(cats)
                node["description"] = ("why this is not a screen to curate: "
                                       + "; ".join(f"`{k}` = {v}" for k, v in cats.items()))
                patched += 1
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(tools)
    assert patched == 1, patched
    return tools


def _inventory(llm, state) -> dict:
    sheets = "\n".join(
        f"- {f['name']} / {sh.get('sheet')}: {sh.get('n_rows')} rows; first row: "
        f"{', '.join(str(c) for c in (sh.get('first_row_as_stored') or [])[:30])}"
        for f in state.files if f.get("is_table") for sh in sources.sheet_index(f["path"]))
    res = llm.structured(
        stage="inventory", system=["=== MANUSCRIPT (full text) ===\n" + state.manuscript,
                                   inventory_prompt(state.scope)],
        user="=== SUPPLEMENTARY SHEETS ===\n" + sheets + "\n\nReturn the inventory.",
        json_schema=INVENTORY_SCHEMA, effort="medium", max_tokens=32000,
        model=state.metadata_model)
    items = res.get("items", [])
    return {"n_items": len(items), "n_in_scope": sum(1 for i in items if i.get("in_scope")),
            "items": items}


def _inventory_coverage(decl: dict, inventory: Optional[dict],
                        categories: Optional[dict] = None) -> dict:
    """Which in-scope inventory items no declared screen/readout claims, and none excludes."""
    inv = inventory or {}
    in_scope = {i["inventory_id"] for i in inv.get("items", []) if i.get("in_scope")}
    #: An inventory item is one measured arm, i.e. one readout. In a screen that declares
    #: readouts, an item counts as covered only when a READOUT claims it; a screen-level tag is
    #: not enough. Without this, the exclusion fix was bypassed on its first run: goodman tagged
    #: all nine of each subset's arms onto the screen's `inventory_ids`, declared readouts only
    #: for relative expansion, and passed — CTV proliferation, IL-2, IFN-gamma and CD69 were
    #: "claimed" by a screen with no readout for any of them. A screen with no `readouts` list is
    #: a single implicit readout, so its own tags still count.
    claimed = set()
    for sp in decl.get("screens", []):
        ros = sp.get("readouts") or []
        if not ros:
            claimed |= set(sp.get("inventory_ids") or [])
        for r in ros:
            claimed |= set(r.get("inventory_ids") or [])
    #: An exclusion only counts when its category is one of the scope reasons. One without a
    #: valid category — including any that justifies itself by missing or incomplete numbers —
    #: leaves the item uncovered, so `finish` refuses until it is declared data-less.
    #: `no_library_wide_result` is the one category the INVENTORY can contradict. The inventory
    #: sub-agent records where each item's per-target results are; when it names a figure, a
    #: per-target result exists and the item is a data-less readout (§5.4), not an exclusion.
    #: Schmidt's two dropout screens are the case: fig. S5 C-D is "gene scatter plot of log2-fold
    #: change from plasmid pool to CD4+ and CD4- unsorted populations" — every gene in the
    #: library — and the run excluded them as `no_library_wide_result` because no supplementary
    #: TABLE holds them, losing 2 of the study's 9 reference records.
    where = {i["inventory_id"]: str(i.get("where_results_are") or "")
             for i in inv.get("items", [])}
    FIGURE = ("fig", "panel", "extended data", "volcano", "scatter", "heatmap", "heat map")
    excluded, rejected = set(), []
    for e in decl.get("excluded_inventory") or []:
        iid, cat = e.get("inventory_id"), str(e.get("category", "")).strip()
        if not str(e.get("reason", "")).strip():
            continue
        w = where.get(iid, "").lower()
        if (cat == "no_library_wide_result" and iid in in_scope
                and any(k in w for k in FIGURE) and "not published" not in w):
            rejected.append({"inventory_id": iid, "category": cat,
                             "reason": str(e.get("reason"))[:200],
                             "contradicted_by_inventory": where.get(iid)})
        elif cat in (categories or EXCLUSION_CATEGORIES):
            excluded.add(iid)
        elif iid in in_scope:
            rejected.append({"inventory_id": iid, "category": cat or "(none)",
                             "reason": str(e.get("reason"))[:200]})
    unc = sorted(in_scope - claimed - excluded)
    out = {"in_scope": len(in_scope), "covered": len(in_scope & claimed),
           "excluded_with_reason": len(in_scope & excluded),
           "uncovered_in_scope": [i for i in inv.get("items", [])
                                  if i["inventory_id"] in unc]}
    if rejected:
        out["rejected_exclusions"] = rejected
        out["why_rejected"] = (
            "An in-scope item may be excluded only as one of: "
            + ", ".join(categories or EXCLUSION_CATEGORIES) + ". Missing, partial, per-donor or "
            "unsummarised numbers are not a reason to drop a screen or readout: declare it "
            "with `data: \"none\"` and put that reason in `not_curated_reason`. Where "
            "`contradicted_by_inventory` is shown, the inventory located this item's per-target "
            "results in a FIGURE, which is a library-wide result: declare it as a readout with "
            "`data: \"none\"` naming that figure, not as an exclusion.")
    return out


def _duplicate_result_sets(decl) -> list[dict]:
    """Readouts whose declared effect size resolves to the SAME numbers as another's.

    §5.5 ("several tables hold the same results") is a judgement the orchestrator makes from
    sheet names, and sheet names lie. Goodman deposits its three CTV sorts twice — once as
    `fig2c_rel_abund` (Sort Name CTV1/2/3) and once as `figs2a_volcano` (Sort Assay Name
    "Initial Proliferation"/"Relative Expansion") — and the run declared both sets, six
    readouts for three result sets. The same study's `figs2b_cd19_pos_neg_scaled`, whose name
    promises the antigen-negative comparison, is byte-identical to `figs2a_volcano`
    (240/240 rows), so an antigen-negative readout declared from it is a duplicate of the
    antigen-positive one.

    The check is deterministic: resolve each data-bearing readout's effect size per target
    label and compare the vectors. Identical values over the same targets cannot be two
    measurements, whatever the sheets are called.
    """
    import pandas as pd
    frames_ = mappings.Frames()
    vecs: list[tuple[str, pd.Series]] = []
    for sp in decl.get("screens", []):
        if db.is_data_less(sp):
            continue
        for r in db.readouts_of(sp):
            src = db.source_of(decl, sp, r)
            ec = src.get("effect_columns") or {}
            fld = next((f for f in ("effect_logfc", "effect_score", "effect_pvalue")
                        if f in ec), None)
            if not fld:
                continue
            try:
                df = frames_.get(src["path"], src["sheet"])
                if any(c not in df.columns for c in src["row_filter"]) or \
                        src["target_column"] not in df.columns:
                    continue
                sel = df[db.mask(df, src["row_filter"], src["target_column"])]
                label = sel[src["target_column"]].astype(str).str.strip()
                m = mappings.normalise(ec[fld], schema_field=fld)
                v, rp = mappings.resolve(m, sel=sel, label=label, frames=frames_,
                                         screen_key=sp["screen_key"],
                                         readout_key=r["readout_key"])
                if not rp.resolved or v is None:
                    continue
                s = pd.Series(list(pd.to_numeric(pd.Series(list(v)), errors="coerce")),
                              index=list(label)).groupby(level=0).first().dropna()
            except Exception:                                  # noqa: BLE001
                continue
            if len(s) >= 5:
                vecs.append((f"{sp['screen_key']}::{r['readout_key']}", s))
    dups = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            (ka, a), (kb, b) = vecs[i], vecs[j]
            common = a.index.intersection(b.index)
            if len(common) < 5 or len(common) < 0.8 * min(len(a), len(b)):
                continue
            x, y = a.loc[common], b.loc[common]
            if ((x - y).abs() <= 1e-9 * (1 + x.abs())).all():
                dups.append({"readouts": [ka, kb], "targets_compared": int(len(common)),
                             "identical_values": True})
    return dups


def build_tools(llm, schema, state: State):
    """Returns `execute(name, input) -> (result_text, is_error)`."""

    def _json(obj) -> str:
        return json.dumps(obj, indent=2, default=str)

    def _table_view_text(path: str, sheet: Optional[str],
                         budget: Optional[int] = None) -> str:
        view = sources.table_view(path, sheet, budget or state.table_budget,
                                  llm.count_tokens)
        return view.note() + "\n\n" + _json(view.payload)

    def list_sources(_):
        return _json({"sources_dir": str(state.sources_dir),
                      "manuscript": str(state.manuscript_path),
                      "files": state.files})

    def read_manuscript(_):
        return ("The full manuscript is in your instructions, after the schema "
                f"({len(state.manuscript):,} characters). Read it there.")

    def query_table(a):
        path = _resolve(state, a.get("file"))
        if not path:
            return _json({"error": f"unknown file {a.get('file')!r}"})
        return _json(sources.query_table(path, a.get("sheet"), a.get("sql", "")))

    def run_triage(_):
        if state.triage is None:
            if state.v3:
                # v3: no triage model. The orchestrator already holds the manuscript in
                # its cached prefix; it gets every sheet's shape and header row and
                # decides itself, verifying with read_table / query_table.
                state.triage = {"sheets": [
                    {"file": f["name"], **sh} for f in state.files if f.get("is_table")
                    for sh in sources.sheet_index(f["path"])]}
            else:
                state.triage = triage_agent.run(llm, files=state.files,
                                                manuscript=state.manuscript)
        return _json(state.triage)

    def inventory_screens(_):
        if state.inventory is None:
            state.inventory = _inventory(llm, state)
        return _json(state.inventory)

    def sheet_index(a):
        path = _resolve(state, a.get("file"))
        if not path:
            return _json({"error": f"unknown file {a.get('file')!r}"})
        return _json(sources.sheet_index(path))

    def read_table(a):
        path = _resolve(state, a.get("file"))
        if not path:
            return _json({"error": f"unknown file {a.get('file')!r}"})
        return _table_view_text(path, a.get("sheet"))

    def set_table_header(a):
        path = _resolve(state, a.get("file"))
        if not path:
            return _json({"error": f"unknown file {a.get('file')!r}"})
        try:
            out = sources.set_header(path, a.get("sheet"), a.get("header", 1))
        except Exception as exc:                                  # noqa: BLE001
            return _json({"error": f"{type(exc).__name__}: {exc}"})
        out["effect"] = ("Every later read of this sheet, including the build's, now uses "
                         "this offset. Re-read the sheet and name the real column names "
                         "in your mappings.")
        return _json(out)

    def read_rows(a):
        path = _resolve(state, a.get("file"))
        if not path:
            return _json({"error": f"unknown file {a.get('file')!r}"})
        limit = a.get("limit")
        limit = 50 if limit in (None, "") else max(1, min(int(limit), 500))
        out = sources.read_rows(path, a.get("sheet"), int(a.get("offset", 0)), limit)
        out["next_offset"] = (None if out["reached_end"]
                              else out["row_offset"] + out["rows_returned"])
        return _json(out)

    def declare_screens(a):
        path = _resolve(state, a.get("primary_file"))
        if not path:
            return _json({"error": f"unknown primary_file {a.get('primary_file')!r}"})
        decl = json.loads(json.dumps(a))                    # don't mutate the tool input
        decl["primary_path"] = path

        # A screen or readout may name its own file. Resolve every one of them now, so a
        # typo is a declaration error the brain can see and fix rather than a build-time
        # crash after all the curation has been paid for.
        unknown = []
        for s in decl.get("screens", []):
            readouts = list(s.get("readouts") or [])
            for level in [s] + readouts:
                if level.get("file"):
                    p = _resolve(state, level["file"])
                    if not p:
                        unknown.append(level["file"])
                    else:
                        level["path"] = p
            # A per-field rule may draw from a parallel matrix in another file.
            for r in readouts:
                for spec in (r.get("effect_columns") or {}).values():
                    unknown += _resolve_mapping_files(state, spec)
        if unknown:
            return _json({"error": f"unknown file(s) {sorted(set(unknown))}",
                          "known": [f["name"] for f in state.files]})

        # Re-declaration keeps what is still valid. A screen whose data identity (which
        # file, sheet, rows and target column each of its readouts reads) is unchanged
        # keeps its curated blocks; a changed screen loses them; a renamed title only
        # invalidates its `screen` block. The orchestrator used to re-run the whole
        # curation after every re-declaration, believing it was reset — it never was,
        # but nothing said so, and nothing stopped stale blocks surviving a real change.
        def _identity(d, sp):
            return json.dumps([[r.get("readout_key"),
                                {k: v for k, v in db.source_of(d, sp, r).items()
                                 if k != "effect_columns"}]
                               for r in db.readouts_of(sp)], sort_keys=True, default=str)
        old = {sp["screen_key"]: sp for sp in (state.declaration or {}).get("screens", [])}
        kept, dropped = [], []
        for sp in decl.get("screens", []):
            k = sp["screen_key"]
            if k in old and k in state.curated and \
                    _identity(state.declaration, old[k]) == _identity(decl, sp):
                if old[k].get("title") != sp.get("title"):
                    state.curated[k].get("blocks", {}).pop("screen", None)
                kept.append(k)
            elif k in state.curated:
                state.curated.pop(k)
                dropped.append(k)
        for k in list(state.curated):
            if k not in {sp["screen_key"] for sp in decl.get("screens", [])}:
                state.curated.pop(k)
                dropped.append(k)
        state.declaration = decl

        # The sub-agents' data-table context is the union of every frame this
        # declaration touches, not just the primary one — a screen curated from mmc6
        # cannot have its effect columns mapped against mmc4's header. It is built once
        # and identical for every screen, so it stays a single cached prefix.
        frames = mappings.Frames()
        seen, views, counts = [], [], []
        for s in decl.get("screens", []):
            entry = {"screen_key": s["screen_key"], "readouts": []}
            data_less = db.is_data_less(s)
            if data_less:
                entry["data"] = "none — recorded as identified_not_curated"
                state.row_counts[s["screen_key"]] = {"screen": 0, "readouts": {}}
                # The probe below still runs. A data-less screen's readouts usually still name
                # the sheet their numbers are in, and the rows-per-target count is the evidence
                # that separates "a per-target result" from raw per-bin or per-donor rows.
                # Skipping it (as every version before v17 did) left the orchestrator blind on
                # exactly the studies whose reference is metadata-only: goodman declared six
                # antigen-negative CTV readouts from `fig2a_ctv`, where its filter selects four
                # sorted-bin rows per domain, i.e. read counts and not an effect per domain.
            for r in db.readouts_of(s):
                src = db.source_of(decl, s, r)
                fkey = (src["path"], src["sheet"])
                if fkey not in seen:
                    seen.append(fkey)
                    views.append(f"--- {Path(src['path']).name}"
                                 f"{' / ' + src['sheet'] if src['sheet'] else ''} ---\n"
                                 + _table_view_text(src["path"], src["sheet"],
                                                    state.subagent_table_budget))
                df = frames.get(*fkey)
                bad = [c for c in src["row_filter"] if c not in df.columns]
                n = -1 if bad else int(db.mask(df, src["row_filter"], src["target_column"]).sum())
                # Does this filter select ONE row per target? SCHEMA.md's primary key is
                # (screen_id, target_id, readout), so a readout holding several rows per
                # target has folded arms together. A whole sheet taken unfiltered when it
                # stacks 4 arms per gene produced 78,160 rows over 19,526 targets and was
                # only caught at build time, after the study had been paid for. Reported
                # here, the declaration can be fixed before any curation runs.
                dup = None
                tcol = src["target_column"]
                if not bad and n and tcol in df.columns:
                    sel = df[db.mask(df, src["row_filter"], src["target_column"])]
                    labels = sel[tcol].astype(str).str.strip()
                    distinct = int(labels.nunique())
                    if distinct and len(sel) > distinct:
                        ratio = len(sel) / distinct
                        dup = {"rows": int(len(sel)), "distinct_targets": distinct,
                               "rows_per_target": round(ratio, 2),
                               "note": (f"this filter selects {ratio:.1f} rows per target. "
                                        f"The primary key is (screen_id, target_id, "
                                        f"readout), so unless you separate them the arms "
                                        f"collide and all but one is lost. If the sheet "
                                        f"stacks arms, find the column that distinguishes "
                                        f"them and give each arm its own row_filter — as a "
                                        f"separate readout if it differs in assay or "
                                        f"phenotype, a separate screen if it differs in "
                                        f"cells or intervention.")}
                entry["readouts"].append(
                    {"readout_key": r["readout_key"],
                     "source": f"{Path(src['path']).name}"
                               f"{'/' + src['sheet'] if src['sheet'] else ''}",
                     "target_column_present": src["target_column"] in df.columns,
                     "rows_matched": None if bad else n,
                     "rows_per_target_WARNING": dup,
                     "unknown_filter_columns": bad or None})
            matched = [r["rows_matched"] for r in entry["readouts"]
                       if r["rows_matched"] is not None]
            entry["rows_matched"] = max(matched) if matched else 0
            counts.append(entry)
            if not data_less:
                state.row_counts[s["screen_key"]] = {
                    "screen": entry["rows_matched"],
                    "readouts": {r["readout_key"]: r["rows_matched"]
                                 for r in entry["readouts"]}}

        state.table_view_text = "\n\n".join(views)
        extra = {}
        if state.v3:
            extra["mapping_errors"] = _declared_mapping_errors(decl) or None
            extra["inventory_coverage"] = _inventory_coverage(
                decl, state.inventory, exclusion_categories(state.scope))
            dups = _duplicate_result_sets(decl)
            if dups:
                extra["duplicate_result_sets"] = dups
                extra["duplicate_result_sets_note"] = (
                    "These readouts resolve to IDENTICAL effect values over the same targets, so "
                    "they are one result set reported twice, not two readouts (§5.5). Keep one — "
                    "the table carrying the most statistics — name the other in `excluded`, and "
                    "re-declare. A sheet's name is not evidence that its numbers are different.")
        return _json({"accepted": True, "n_screens": len(decl.get("screens", [])),
                      **extra,
                      "curation_kept_for_unchanged_screens": kept or None,
                      "curation_discarded_for_changed_screens": dropped or None,
                      "frames_used": [f"{Path(p).name}{'/' + s if s else ''}"
                                      for p, s in seen],
                      "row_counts": counts,
                      "note": "A readout matching 0 rows, naming a filter column that "
                              "does not exist, or whose target column is absent, means "
                              "its declaration does not describe that sheet. Re-declare "
                              "if so. A `rows_per_target_WARNING` means the filter "
                              "selects more than one row per target: those rows collide "
                              "on the primary key and all but one would be LOST. Fix the "
                              "declaration before curating. On a data-less screen the same "
                              "warning is the evidence test of \u00a75.2 in numbers: a block "
                              "holding several rows per target is raw per-bin, per-guide or "
                              "per-donor data, NOT a per-target result, so a readout whose "
                              "only support is such a block does not exist \u2014 exclude it "
                              "as `no_library_wide_result`."})

    def _extract_block(screen: dict, block: str, guidance: str = "") -> dict:
        # Guidance goes in the SCREEN dict, which travels in the user turn — never
        # prepended to the manuscript. The manuscript is system block 1, so editing it
        # invalidates the whole cached prefix: the first run's two recurate calls each
        # re-wrote 60k tokens with cache_read of exactly 0.
        ctx = dict(screen)
        if guidance:
            ctx["orchestrator_guidance"] = guidance
        if state.v3:
            got = extract_agent.run_batch(
                llm, schema=schema, block=block, units=[{"unit_key": "u", **ctx}],
                manuscript=state.manuscript, table_view_text=state.table_view_text,
                effort=state.extract_effort, playbook=state.playbook,
                model=state.metadata_model, mappings_declared=True)
            return got["u"]
        return extract_agent.run(llm, schema=schema, block=block, screen=ctx,
                                 manuscript=state.manuscript,
                                 table_view_text=state.table_view_text,
                                 effort=state.extract_effort)

    # The validator sub-agent is DISABLED, and `agents/validate.py` is kept only so the
    # decision can be revisited against its own evidence. Over eleven runs it altered 8
    # values and improved none: it destroyed a correct `effect_control_definition`,
    # rewrote two identifiers to placeholder text, and filled an empty mandatory field
    # with a wrong number. Its flags were the useful part (a flagged mandatory field was
    # wrong 56% of the time against a 20% base rate), but they found only a quarter of
    # the errors while costing 20% of the run.
    #
    # What replaces it is not another model. Which mandatory fields are empty is a fact
    # about the record, so it is computed — `must_gaps` below — and the orchestrator is
    # required to account for every one before it may finish.

    def _screen_ctx(spec: dict) -> dict:
        """What a sub-agent is told about the screen, including the row counts the
        declaration step already measured. Withholding those is what made extraction
        re-derive a count from a cross-tab and get it wrong by two."""
        ctx = dict(spec)
        ctx["rows_matched"] = state.row_counts.get(spec["screen_key"], {})
        # The DATA TABLE context block shows every frame the study uses; this says which
        # of them is THIS screen's, so a sub-agent mapping effect columns maps them
        # against the right header.
        ctx["your_data"] = []
        for r in db.readouts_of(spec):
            src = db.source_of(state.declaration, spec, r)
            item = {"readout_key": r["readout_key"],
                    **{k: (Path(v).name if k == "path" else v)
                       for k, v in src.items() if v not in (None, {}, "")}}
            # The exact header of this readout's own sheet. An extraction that cannot see
            # the real column list invents plausible ones: Goodman's sub-agent mapped
            # effect_pvalue to a column that exists only on a different sheet, four times.
            try:
                item["columns_of_this_sheet"] = [str(c) for c in
                                                 sources._read(src["path"], src["sheet"]).columns][:300]
            except Exception:                                     # noqa: BLE001
                pass
            ctx["your_data"].append(item)
        return ctx

    def _screen(key: str) -> Optional[dict]:
        for s in (state.declaration or {}).get("screens", []):
            if s["screen_key"] == key:
                return s
        return None

    def _report(block: str, merged: dict, readout: Optional[str] = None) -> dict:
        audit = merged.get("_audit", {})
        row = {"block": block,
               "must_filled": f"{len(audit.get('must_filled', []))}/{audit.get('must_total')}",
               "must_missing": audit.get("must_missing", []),
               "may_filled": len(audit.get("may_filled", [])),
               "validation": merged.get("_validation", {}).get("changes", []),
               "assessment": merged.get("_validation", {}).get("block_assessment", "")[:400]}
        if readout:
            row["readout"] = readout
        return row

    def curate_all(_=None):
        """Curate every declared screen: extract per block, then validate per screen.

        Two orderings matter and neither is cosmetic. Extraction runs BLOCK-OUTER, so the
        same schema section is reused across all screens within seconds rather than every
        six minutes — the prompt cache's TTL is five, and screen-outer looping put roughly
        a third of the first run's 693k cache writes on the wrong side of it. And the
        first unit of each family runs alone before the rest fan out, because concurrent
        requests on a cold prefix all miss the cache and all pay to write it.

        Validation is a barrier: it audits a whole screen at once, so it waits for that
        screen's blocks. One call per screen instead of seven, sharing one prefix across
        all of them.
        """
        if not state.declaration:
            return _json({"error": "declare_screens must be called first"})
        specs = state.declaration.get("screens", [])
        units: list[tuple[str, str, dict, Optional[str]]] = []
        for spec in specs:
            ctx = _screen_ctx(spec)
            for block in SCREEN_BLOCKS:
                units.append((spec["screen_key"], block, ctx, None))
            ros = db.readouts_of(spec)
            for r in ros:
                # Not gated on v3 any more. The build has always preferred a readout-level
                # effect block over the screen-level one (`db.build`, "the screen-level
                # block is the fallback"), but only v3 ever produced one, so every
                # multi-readout screen curated through v2 got one blended sentence for all
                # of its readouts. Battistello's two readouts are computed against
                # different comparators -- initial library representation vs the TIM-3-low
                # sorted population -- and shared a single `effect_control_definition`
                # whose main clause was wrong for one of them. Itell 2023 has eight arms.
                for block in READOUT_BLOCKS + (READOUT_EFFECT if len(ros) > 1 else ()):
                    units.append((spec["screen_key"], block, {**ctx, "readout": r},
                                  r["readout_key"]))
        units.sort(key=lambda u: BLOCK_ORDER.index(u[1]))       # block-outer
        # Incremental: a unit already curated (kept across a re-declaration) is not paid
        # for again. `recurate_block` is the way to redo one deliberately.
        def _have(u):
            e = state.curated.get(u[0]) or {}
            return (u[1] in e.get("blocks", {})) if u[3] is None else \
                (u[1] in (e.get("readouts", {}).get(u[3]) or {}))
        already = sum(1 for u in units if _have(u))
        units = [u for u in units if not _have(u)]

        import hashlib

        def ukey(block, ctx):
            # The orchestrator rewrites a screen's free-text `rationale` (and often its
            # `title`) on every re-declaration, so hashing the raw context never matched.
            # The key keeps everything that decides WHAT is read — files, sheets, filters,
            # readouts, effect columns, row counts — and drops the rationale everywhere and
            # the title for every block except `screen` (whose fields it can feed).
            c = {k: v for k, v in ctx.items()
                 if k != "rationale" and not (k == "title" and block != "screen")}
            return hashlib.sha1(json.dumps([block, c, state.table_view_text,
                                            state.playbook], sort_keys=True,
                                           default=str).encode()).hexdigest()

        # A re-declaration usually changes one or two screens. Units whose block, screen
        # context, data-table view and playbook are byte-identical to an extraction
        # already made are reused instead of paid for again; anything that differs in any
        # input is re-extracted. Reuse is reported.
        reused = 0
        fresh_units = []
        for u in units:
            k = ukey(u[1], u[2])
            if k in state.extract_cache:
                key, block, _ctx, rk = u
                entry = state.curated.setdefault(key, {"blocks": {}, "readouts": {}})
                if rk is None:
                    entry["blocks"][block] = state.extract_cache[k]
                else:
                    entry["readouts"].setdefault(rk, {})[block] = state.extract_cache[k]
                reused += 1
            else:
                fresh_units.append(u)
        units_all, units = units, fresh_units

        def store(key, block, rk, ext, ctx=None):
            if ctx is not None:
                state.extract_cache[ukey(block, ctx)] = ext
            entry = state.curated.setdefault(key, {"blocks": {}, "readouts": {}})
            if rk is None:
                entry["blocks"][block] = ext
            else:
                entry["readouts"].setdefault(rk, {})[block] = ext

        if state.batch_extract:
            # One call per block (chunked) covering every screen / readout. The first
            # block runs alone so it writes the shared manuscript+table cache prefix that
            # the others then read.
            by_block: dict[str, list] = {}
            for key, block, ctx, rk in units:
                uk = key if rk is None else f"{key}::{rk}"
                by_block.setdefault(block, []).append(
                    (uk, key, rk, {"unit_key": uk, **ctx}, ctx))

            def extract_block(block):
                items = by_block[block]
                got = extract_agent.run_batch(
                    llm, schema=schema, block=block, units=[it[3] for it in items],
                    manuscript=state.manuscript, table_view_text=state.table_view_text,
                    effort=state.extract_effort, playbook=state.playbook,
                    model=state.metadata_model if state.v3 else None,
                    mappings_declared=state.v3)
                return [(it[1], block, it[2], got[it[0]], it[4]) for it in items]

            blocks_in_order = [b for b in BLOCK_ORDER if b in by_block]
            for res in _parallel(blocks_in_order, extract_block, warm_first=True):
                for key, block, rk, ext, ctx in res:
                    store(key, block, rk, ext, ctx)
        else:
            def extract(unit):
                key, block, ctx, rk = unit
                return unit, _extract_block(ctx, block)

            for (key, block, _ctx, rk), ext in _parallel(units, extract, warm_first=True):
                store(key, block, rk, ext, _ctx)

        autofix = []
        for spec in ([] if state.v3 else specs):
            bad = _broken_mappings(spec)
            if not bad:
                continue
            key = spec["screen_key"]
            guidance = ("Your previous `column_mapping` for this screen does not run against "
                        "the real sheets:\n" + "\n".join(f"- {b}" for b in bad[:12]) +
                        "\nUse ONLY column names listed in `columns_of_this_sheet`. If the "
                        "study does not publish a statistic for a readout, declare NO mapping "
                        "for it and report it `unavailable` in must_field_report — an absent "
                        "mapping is an honest gap; an invented column is a defect.")
            entry = state.curated.setdefault(key, {"blocks": {}, "readouts": {}})
            entry["blocks"]["effect"] = _extract_block(_screen_ctx(spec), "effect",
                                                       guidance=guidance)
            autofix.append({"screen_key": key, "broken_before": len(bad),
                            "broken_after": len(_broken_mappings(spec))})

        report = []
        for spec in specs:
            key = spec["screen_key"]
            entry = state.curated.get(key, {})
            for block in SCREEN_BLOCKS:
                if block in entry.get("blocks", {}):
                    report.append({"screen_key": key,
                                   **_report(block, entry["blocks"][block])})
            for rk, blocks in entry.get("readouts", {}).items():
                for block in READOUT_BLOCKS:
                    if block in blocks:
                        report.append({"screen_key": key,
                                       **_report(block, blocks[block], readout=rk)})
        gaps = must_gaps(schema, state)
        return _json({
            "screens_curated": [s["screen_key"] for s in specs],
            "extraction_units": len(units_all),
            "extraction_units_reused_unchanged": reused,
            "extraction_units_already_curated_skipped": already,
            "effect_mapping_autofix": autofix or None,
            "blocks": report,
            "unfilled_mandatory_fields": gaps,
            "note": ("Every mandatory field is filled." if not gaps else
                     f"{len(gaps)} mandatory field(s) are empty. Each one is listed with "
                     f"the reason the extraction sub-agent gave. For each: if the reason "
                     f"is wrong and the sources DO support a value, use `recurate_block` "
                     f"with guidance naming the evidence. If the study genuinely does "
                     f"not report it, carry the gap to `finish`, which requires you to "
                     f"account for every one of them.")})

    def _broken_mappings(spec) -> list[str]:
        """Effect mappings of one screen that do not execute against the real sheets."""
        _resolve_all_mapping_files(state)
        key = spec["screen_key"]
        emap = mappings.collect(((state.curated.get(key) or {}).get("blocks") or {}).get("effect"))
        if not emap:
            return []
        out = []
        frames_ = mappings.Frames()
        for r in db.readouts_of(spec):
            src = db.source_of(state.declaration, spec, r)
            try:
                df = frames_.get(src["path"], src["sheet"])
            except Exception:                                     # noqa: BLE001
                continue
            if any(c not in df.columns for c in src["row_filter"]) or \
                    src["target_column"] not in df.columns:
                continue
            sel = df[db.mask(df, src["row_filter"], src["target_column"])]
            label = sel[src["target_column"]].astype(str).str.strip()
            over = {f: mappings.normalise(c, schema_field=f)
                    for f, c in src["effect_columns"].items()}
            merged = {**emap, **{f: m for f, m in over.items() if m}}
            for fld, m in merged.items():
                _v, rp = mappings.resolve(m, sel=sel, label=label, frames=frames_,
                                          screen_key=key, readout_key=r["readout_key"])
                if not rp.resolved:
                    out.append(f"{r['readout_key']}.{fld}: {rp.reason}")
        return out

    def _declared_mapping_errors(decl) -> list[str]:
        """v3: every data-bearing readout's declared effect_columns, executed against the
        real sheet now, before any curation is paid for."""
        out = []
        frames_ = mappings.Frames()
        for sp in decl.get("screens", []):
            if db.is_data_less(sp):
                continue
            for r in db.readouts_of(sp):
                src = db.source_of(decl, sp, r)
                tag = f"{sp['screen_key']}::{r['readout_key']}"
                ec = src.get("effect_columns") or {}
                if not any(f in ec for f in ("effect_logfc", "effect_pvalue", "effect_fdr",
                                             "effect_standard_error")):
                    out.append(f"{tag}: no effect_columns declared — say which column holds "
                               f"the effect size (or declare the screen data: none)")
                    continue
                try:
                    df = frames_.get(src["path"], src["sheet"])
                except Exception as exc:                          # noqa: BLE001
                    out.append(f"{tag}: sheet unreadable: {exc}")
                    continue
                if any(c not in df.columns for c in src["row_filter"]) or \
                        src["target_column"] not in df.columns:
                    continue                                      # reported in row_counts
                sel = df[db.mask(df, src["row_filter"], src["target_column"])]
                label = sel[src["target_column"]].astype(str).str.strip()
                for fld, c in ec.items():
                    m = mappings.normalise(c, schema_field=fld)
                    if m is None:
                        out.append(f"{tag}.{fld}: empty mapping")
                        continue
                    _v, rp = mappings.resolve(m, sel=sel, label=label, frames=frames_,
                                              screen_key=sp["screen_key"],
                                              readout_key=r["readout_key"])
                    if not rp.resolved:
                        out.append(f"{tag}.{fld}: {rp.reason}")
        return out

    def curate_screen(a):
        """Curate one screen (kept for targeted re-runs; `curate_all` is the normal path)."""
        if not state.declaration:
            return _json({"error": "declare_screens must be called first"})
        key = a["screen_key"]
        screen = _screen(key)
        if not screen:
            return _json({"error": f"no declared screen {key!r}"})
        ctx = _screen_ctx(screen)
        entry = state.curated.setdefault(key, {"blocks": {}, "readouts": {}})
        readouts = db.readouts_of(screen)
        if state.batch_extract:
            # Same batched path as curate_all: one call per block for this screen's units.
            # Per-unit calls here were what let one study run 70 extraction calls.
            def one_block(block):
                if block in SCREEN_BLOCKS:
                    units = [{"unit_key": key, **ctx}]
                else:
                    units = [{"unit_key": f"{key}::{r['readout_key']}", **ctx, "readout": r}
                             for r in readouts]
                return block, extract_agent.run_batch(
                    llm, schema=schema, block=block, units=units,
                    manuscript=state.manuscript, table_view_text=state.table_view_text,
                    effort=state.extract_effort, playbook=state.playbook,
                    model=state.metadata_model if state.v3 else None,
                    mappings_declared=state.v3)
            for block, got in _parallel(list(BLOCK_ORDER), one_block, warm_first=True):
                if block in SCREEN_BLOCKS:
                    entry["blocks"][block] = got[key]
                else:
                    for r in readouts:
                        entry["readouts"].setdefault(r["readout_key"], {})[block] = \
                            got[f"{key}::{r['readout_key']}"]
        else:
            for block in SCREEN_BLOCKS:
                entry["blocks"][block] = _extract_block(ctx, block)
            for r in readouts:
                slot = entry["readouts"].setdefault(r["readout_key"], {})
                for block in READOUT_BLOCKS:
                    slot[block] = _extract_block({**ctx, "readout": r}, block)
        report = [_report(b, entry["blocks"][b]) for b in SCREEN_BLOCKS
                  if b in entry["blocks"]]
        for rk, blocks in entry["readouts"].items():
            report += [_report(b, blocks[b], readout=rk) for b in READOUT_BLOCKS
                       if b in blocks]
        return _json({"screen_key": key, "n_readouts": len(readouts), "blocks": report,
                      "unfilled_mandatory_fields": must_gaps(schema, state, only=key)})

    def resolve_targets(_=None):
        """Resolve each screen's target labels to Ensembl identifiers.

        Runs after curation because it needs each screen's curated organism: the
        identifier service follows whatever species it is told and ignores
        capitalisation, so `Cd4` resolves to a human gene under species=human. Species
        has to come from the record, not from how the symbols look.
        """
        if not state.curated:
            return _json({"error": "curate the screens first — resolution needs each "
                                   "screen's curated organism"})
        specs = state.declaration.get("screens", [])
        frames = mappings.Frames()

        def labels_of(spec):
            key = spec["screen_key"]
            entry = state.curated.get(key, {})
            cs = {f["field"]: f["value"]
                  for f in entry.get("blocks", {}).get("cellular_system", {}).get("fields", [])}
            organism = cs.get("organism_ontology_term_id", "")
            # A screen's readouts can sit in different sheets; resolve the union of the
            # labels they actually contribute, so nothing is resolved that will not be
            # built and nothing built goes unresolved.
            labels: set[str] = set()
            for r in db.readouts_of(spec):
                src = db.source_of(state.declaration, spec, r)
                df = frames.get(src["path"], src["sheet"])
                if src["target_column"] not in df.columns:
                    continue
                if any(c not in df.columns for c in src["row_filter"]):
                    continue
                labels |= set(df[db.mask(df, src["row_filter"], src["target_column"])][src["target_column"]]
                              .dropna().astype(str).str.strip())
            return organism, labels - {""}

        # Screens of one study usually target the SAME library: Schmidt's five arms share
        # one ~19k-gene universe, and resolving it five times cost 24 sub-agent calls.
        # Screens are grouped when they share an organism and their label sets overlap
        # almost entirely (Jaccard >= 0.9); each group is resolved once. The screen
        # verdict is the group's, which is safe precisely because the labels are the same.
        # A screen whose library differs (a CAR-domain pool beside a gene pool) stays alone.
        specs = [sp for sp in specs if not db.is_data_less(sp)]
        per = {spec["screen_key"]: labels_of(spec) for spec in specs}
        groups: list[dict] = []
        for spec in specs:
            org, lab = per[spec["screen_key"]]
            for g in groups:
                if g["organism"] == org and lab and g["labels"] and \
                        len(lab & g["labels"]) / len(lab | g["labels"]) >= 0.9:
                    g["specs"].append(spec)
                    g["labels"] |= lab
                    break
            else:
                groups.append({"organism": org, "labels": set(lab), "specs": [spec]})

        def work(g):
            organism = g["organism"]
            labels = sorted(g["labels"])
            spec = g["specs"][0]
            key = spec["screen_key"] if len(g["specs"]) == 1 else \
                " + ".join(s["screen_key"] for s in g["specs"])
            res = genes.resolve(labels, organism)
            out = {"organism": organism, "release": res.release,
                   "target_id": dict(res.resolved), "canonical": dict(res.canonical),
                   "verdict": "curatable", "reason": "", "lookup": res.summary()}
            residue = res.unresolved
            if residue or res.ambiguous:
                # Excel-coerced dates carry a recoverable symbol, and the sub-agent is
                # the only thing that can act on it. Putting the candidates in
                # `Resolution.error` was not enough: that field is never shown to it, so
                # Itell 2023's `2022-09-04 00:00:00` was classified `not_a_gene` a second
                # time and SEPTIN4 -- above background in all eight of that study's
                # screens -- stayed deleted. Same shape as the header warning that was
                # emitted four times with no tool able to act on it.
                repairs = {lab: cands for lab in residue
                           if (cands := genes.date_label_candidates(lab))}
                hint = ""
                if repairs:
                    hint = (
                        "\nEXCEL DATE CORRUPTION in this screen's labels. Each label "
                        "below is a REAL GENE whose symbol a spreadsheet turned into a "
                        "date; the symbol is recoverable from the month and the day "
                        "(`SEP` + `4` -> `SEPT4`, current spelling `SEPTIN4`). Classify "
                        "each as `alias` with the recovered symbol as the `proposal`, "
                        "after checking it with `lookup_symbols`. Do NOT classify these "
                        f"as `not_a_gene`: {json.dumps(repairs)}\n")
                sub = resolve_agent.run(
                    llm, organism=organism, residue=residue, ambiguous=res.ambiguous,
                    resolved_examples=list(res.resolved)[:25],
                    screen={"screen_key": key,
                            "title": "; ".join(str(s.get("title")) for s in g["specs"])},
                    n_resolved=len(res.resolved),
                    effort=os.environ.get("CURATOR_RESOLVE_EFFORT", "medium"),
                    # A curator's note about a study is usually a note about how its
                    # target labels are spelled, which is this sub-agent's whole job.
                    notes=(state.notes or "") + hint)
                tid, canon, report = resolve_agent.apply(res, sub, organism)
                out.update(target_id=tid, canonical=canon, adjudication=report,
                           verdict=report.get("screen_verdict", "curatable"),
                           reason=report.get("verdict_reason", ""))
            out["resolved_with"] = [s["screen_key"] for s in g["specs"]]
            return g, out

        for g, out in _parallel(groups, work, warm_first=True):
            for spec in g["specs"]:
                state.resolutions[spec["screen_key"]] = out
        return _json({k: {kk: vv for kk, vv in v.items()
                          if kk not in ("target_id", "canonical")}
                      for k, v in state.resolutions.items()})

    def recurate_block(a):
        key, block = a["screen_key"], a["block"]
        screen = _screen(key)
        if not screen:
            return _json({"error": f"no declared screen {key!r}"})
        if block not in schema.blocks:
            return _json({"error": f"unknown block {block!r}; schema defines "
                                   f"{sorted(schema.blocks)}"})
        entry = state.curated.setdefault(key, {"blocks": {}, "readouts": {}})
        guidance = a.get("guidance", "")
        ctx = _screen_ctx(screen)
        if block in SCREEN_BLOCKS:
            entry["blocks"][block] = _extract_block(ctx, block, guidance=guidance)
            out = None
            # Readout-level effect text overrides the screen block in the build, so a
            # correction made here must reach it too, or the fix would be invisible.
            if block in READOUT_EFFECT:
                for rk, slot in (entry.get("readouts") or {}).items():
                    if block in (slot or {}):
                        r = next((x for x in db.readouts_of(screen)
                                  if x["readout_key"] == rk), {"readout_key": rk})
                        slot[block] = _extract_block({**ctx, "readout": r}, block,
                                                     guidance=guidance)
        else:
            out = []
            for r in db.readouts_of(screen):
                rk = r["readout_key"]
                entry["readouts"].setdefault(rk, {})[block] = _extract_block(
                    {**ctx, "readout": r}, block, guidance=guidance)
                out.append(rk)
        body = {"screen_key": key, "block": block,
                "unfilled_mandatory_fields": must_gaps(schema, state, only=key)}
        if out is None:
            body["audit"] = entry["blocks"][block].get("_audit")
        else:
            body["readouts"] = [{"readout": rk,
                                 "audit": entry["readouts"][rk][block].get("_audit")}
                                for rk in out]
        return _json(body)

    def check_mappings(_=None):
        """Validate every declared column mapping against the real sheets.

        Runs on its own so a mapping that cannot be executed is found while the brain can
        still fix it, rather than after curation has been paid for. `build_database` runs
        the same check, so calling this is an optimisation, not a requirement.
        """
        if not state.declaration or not state.curated:
            return _json({"error": "declare and curate the screens first"})
        unknown = _resolve_all_mapping_files(state)
        frames = mappings.Frames()
        reports = []
        for spec in state.declaration.get("screens", []):
            if db.is_data_less(spec):
                continue
            key = spec["screen_key"]
            entry = state.curated.get(key) or {}
            emap = mappings.collect(entry.get("blocks", {}).get("effect"))
            for r in db.readouts_of(spec):
                src = db.source_of(state.declaration, spec, r)
                try:
                    df = frames.get(src["path"], src["sheet"])
                except Exception as exc:                          # noqa: BLE001
                    reports.append({"screen_key": key, "readout_key": r["readout_key"],
                                    "resolved": False,
                                    "reason": f"sheet unreadable: {exc}"})
                    continue
                if any(c not in df.columns for c in src["row_filter"]):
                    continue
                sel = df[db.mask(df, src["row_filter"], src["target_column"])]
                if sel.empty or src["target_column"] not in df.columns:
                    continue
                over = {f: mappings.normalise(c, schema_field=f)
                        for f, c in src["effect_columns"].items()}
                merged = {**emap, **{f: m for f, m in over.items() if m}}
                label = sel[src["target_column"]].astype(str).str.strip()
                lfc = merged.get("effect_logfc")
                lfc_col = (lfc.column if lfc and lfc.operation == "column"
                           and not lfc.file else "")
                for fld, m in merged.items():
                    _vals, rep = mappings.resolve(m, sel=sel, label=label, frames=frames,
                                                  screen_key=key,
                                                  readout_key=r["readout_key"],
                                                  default_direction_column=lfc_col)
                    reports.append(rep.to_dict())
        bad = [r for r in reports if not r.get("resolved")]
        return _json({"checked": len(reports), "unresolved": len(bad),
                      "unknown_files": sorted(set(unknown)) or None,
                      "unresolved_mappings": bad,
                      "note": "An unresolved mapping is a declaration this data cannot "
                              "satisfy — a column name that is not in the header, a file "
                              "with no join, an unsupported operation. Fix it with "
                              "`recurate_block` on the `effect` block, or re-declare. "
                              "The build will refuse to report success while any remain."
                              if bad else "All mappings resolve."})

    def build_database(_):
        from . import db
        if not state.declaration:
            return _json({"error": "declare_screens must be called first"})
        if not state.curated:
            return _json({"error": "no screens have been curated yet"})
        _resolve_all_mapping_files(state)
        state.db_result = db.build(schema=schema, declaration=state.declaration,
                                   curated=state.curated, out_dir=state.out_dir,
                                   resolutions=state.resolutions)
        return _json(state.db_result)

    def check_must_fields(_=None):
        """Every mandatory field still empty, with the reason extraction gave.

        Deterministic and free — it reads the curated record, it does not ask a model.
        """
        if not state.curated:
            return _json({"error": "curate the screens first"})
        gaps = must_gaps(schema, state)
        by_screen: dict[str, list] = {}
        for g in gaps:
            by_screen.setdefault(g["screen_key"], []).append(
                {k: v for k, v in g.items() if k != "screen_key"})
        state.must_checked = True
        return _json({
            "unfilled": len(gaps), "by_screen": by_screen,
            "note": ("Every mandatory field of every screen is filled." if not gaps else
                     "For each gap: if the sources DO support a value, `recurate_block` "
                     "the block and say in the guidance where the evidence is. If they "
                     "genuinely do not, pass it to `finish` in `unfilled_must_fields` "
                     "with the reason. `finish` refuses until every gap is accounted "
                     "for — an empty mandatory field is a finding to report, not a "
                     "thing to leave unremarked.")})

    def finish(a):
        # A run whose build is incomplete has not finished; it has stopped. Saying so
        # here is what stops "unresolved mapping" from being a line in a report nobody
        # reads under a headline that says the study was curated.
        # An empty mandatory field must be a stated finding, never a silent omission.
        # The validator sub-agent used to be what looked for these; it is gone, so the
        # orchestrator is held to it directly and deterministically.
        gaps = must_gaps(schema, state)
        declared = {(d.get("screen_key"), d.get("block"), d.get("readout") or "",
                     d.get("field")) for d in (a.get("unfilled_must_fields") or [])
                    if str(d.get("reason", "")).strip()}
        actual = {(g["screen_key"], g["block"], g["readout"], g["field"]) for g in gaps}
        unaccounted = [g for g in gaps
                       if (g["screen_key"], g["block"], g["readout"], g["field"])
                       not in declared]
        if unaccounted:
            return _json({
                "refused": f"{len(unaccounted)} mandatory field(s) are empty and were "
                           f"not accounted for.",
                "unaccounted": unaccounted,
                "what_to_do": "Run `check_must_fields`. For each gap either "
                              "`recurate_block` with guidance naming the evidence, or "
                              "list it in `finish`'s `unfilled_must_fields` with the "
                              "reason the study does not support a value."})
        if state.v3 and state.inventory:
            cov = _inventory_coverage(state.declaration or {}, state.inventory,
                                      exclusion_categories(state.scope))
            if cov.get("uncovered_in_scope"):
                return _json({
                    "refused": f"{len(cov['uncovered_in_scope'])} in-scope inventory "
                               f"item(s) are neither declared nor excluded.",
                    "uncovered": cov["uncovered_in_scope"],
                    **({"rejected_exclusions": cov["rejected_exclusions"],
                        "why_rejected": cov["why_rejected"]}
                       if cov.get("rejected_exclusions") else {}),
                    "what_to_do": "Declare a screen or readout for each (with `data: "
                                  "\"none\"` and a reason if its per-target results are "
                                  "not published), tagging it with the inventory_id, or "
                                  "list it in `excluded_inventory` with the reason."})
        invented = sorted(d for d in declared if d not in actual)
        result = state.db_result or {}
        n_declared = len((state.declaration or {}).get("screens") or [])
        if state.declaration is None or (n_declared and not result):
            # Finishing before anything was declared or built used to pass this gate, and
            # the run was then recorded as finished with no database at all.
            return _json({
                "refused": ("no screens have been declared." if state.declaration is None else
                            f"{n_declared} screen(s) are declared but no database has been "
                            f"built."),
                "what_to_do": ("Call `declare_screens` (with an empty `screens` list and "
                               "the reason, if the study contains no screen in scope)."
                               if state.declaration is None else
                               "Call `build_database`, read its report, and then finish.")})
        if result.get("status") == "incomplete":
            return _json({
                "refused": "the last build reported status=incomplete: "
                           f"{len(result.get('unresolved_mappings', []))} mapping(s) "
                           f"could not be executed, affecting "
                           f"{result.get('affected_rows_total', 0):,} output rows.",
                "unresolved_mappings": result.get("unresolved_mappings"),
                "what_to_do": "Repair the mapping (recurate_block on `effect`, or "
                              "re-declare the readout's effect_columns) and build again. "
                              "If the study genuinely does not report the statistic, "
                              "REMOVE the mapping instead of pointing it at a column "
                              "that does not exist — an absent mapping is an honest gap, "
                              "a broken one is a defect."})
        state.finished = True
        state.summary = a.get("summary", "")
        state.must_gaps = gaps
        return _json({"done": True, "unfilled_mandatory_fields": len(gaps),
                      "listed_but_actually_filled": invented or None})

    dispatch = {
        "list_sources": list_sources, "read_manuscript": read_manuscript,
        "run_triage": run_triage, "sheet_index": sheet_index, "read_table": read_table,
        "read_rows": read_rows, "declare_screens": declare_screens,
        "set_table_header": set_table_header,
        "query_table": query_table, "inventory_screens": inventory_screens,
        "check_mappings": check_mappings, "check_must_fields": check_must_fields,
        "curate_all": curate_all, "curate_screen": curate_screen,
        "resolve_targets": resolve_targets, "recurate_block": recurate_block,
        "build_database": build_database, "finish": finish,
    }

    def execute(name: str, tool_input: dict) -> tuple[str, bool]:
        fn = dispatch.get(name)
        if fn is None:
            return _json({"error": f"unknown tool {name!r}"}), True
        out = fn(tool_input or {})
        is_error = out.lstrip().startswith("{") and '"error"' in out[:200]
        return out, is_error

    return execute




def load_brief(path: str | Path) -> str:
    """A brief held in a file rather than in this module. HTML comments are stripped:
    the file carries build notes for maintainers that the model must not be given."""
    text = Path(path).read_text(encoding="utf-8")
    return re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()


def run(llm, schema, *, sources_dir: str | Path, manuscript: str | Path,
        out_dir: str | Path, table_budget: int = 8_000,
        subagent_table_budget: int = 25_000, effort: str = "high",
        notes: str = "", batch_extract: bool = True, extract_effort: str = "medium",
        playbook: str = "", cache_ttl: Optional[str] = "1h",
        mask: Optional[dict] = None, v3: bool = False,
        metadata_model: Optional[str] = None,
        brief: Optional[str] = None, scope: str = "functional") -> dict:
    assert scope in SCOPES, scope
    state = State(sources_dir=Path(sources_dir), manuscript_path=Path(manuscript),
                  out_dir=Path(out_dir), table_budget=table_budget,
                  subagent_table_budget=subagent_table_budget, notes=notes or "",
                  batch_extract=batch_extract, extract_effort=extract_effort,
                  playbook=playbook or "", v3=v3, scope=scope,
                  metadata_model=metadata_model if v3 else None)
    state.files = sources.list_files(sources_dir)
    state.manuscript = sources.manuscript_text(manuscript)

    # Schema + brief first (identical across studies), then the manuscript (identical
    # across every turn of this run). The manuscript used to arrive as a tool result, where
    # it sat in the growing message history; in the system prompt it is one cached block.
    system = [schema.text
              + "\n\n" + "=" * 78 + "\n# YOUR TASK\n" + "=" * 78 + "\n\n"
              + (brief or (BRIEF_V3 if v3 else BRIEF)),
              "=" * 78 + "\n# THE MANUSCRIPT (full text)\n" + "=" * 78 + "\n\n"
              + state.manuscript]
    if state.playbook:
        system.append("=" * 78 + "\n# CURATION PLAYBOOK — lessons from expert review of "
                      "earlier studies. Apply where relevant; the schema and THIS study's "
                      "sources always win.\n" + "=" * 78 + "\n\n" + state.playbook)
    # Notes are a human curator's statement about THIS study's sources, so they sit in
    # the user turn beside the study they describe — not in the cached system prefix,
    # which is the schema and the standing brief and is identical across studies.
    user = (
        f"Curate the study whose sources are at {sources_dir} and whose manuscript is at "
        f"{manuscript}.\n\n{len(state.files)} source files are available; the manuscript "
        f"is {len(state.manuscript):,} characters."
        + (f"\n\n=== CURATOR NOTES ON THIS STUDY ===\nA human curator who has looked at "
           f"these sources wrote the following. Treat it as evidence about the sources, "
           f"of the same standing as reading them yourself — not as a curated value, and "
           f"not as licence to depart from the schema above. Where it conflicts with what "
           f"you find in the files, say so rather than silently picking one.\n\n"
           f"{state.notes.strip()}\n=== END CURATOR NOTES ===" if state.notes.strip()
           else "")
        + "\n\nBegin."
    )
    execute = build_tools(llm, schema, state)
    run_out = llm.run_tools(stage="brain", system=system, user=user, tools=_tools(scope),
                            # The orchestrator's final summary is long — it enumerates
                            # every screen, its rationale and every unfilled mandatory
                            # field. zhao2021 hit 32,000 on that reply and the whole run
                            # was recorded `max_tokens` AFTER the database had been built.
                            # 64,000 is the ceiling on Opus 4.8 with adaptive thinking.
                            execute=execute, effort=effort,
                            max_tokens=int(os.environ.get("CURATOR_MAX_TOKENS", "64000")),
                            stop_when=lambda steps: state.finished,
                            # Only `finish` ends a run successfully; a model that writes its
                            # summary as text instead is asked once more to call it.
                            nudge=("You ended your turn without calling a tool, so the run has not "
                                   "finished. If the curation is complete, call `finish` now with "
                                   "your summary and every unfilled mandatory field; otherwise "
                                   "continue with the next tool call."),
                            ttl=cache_ttl,
                            mask=mask if mask is not None else
                            {"keep_last_turns": 3, "min_chars": 3000,
                             "trigger_chars": 60000})

    return {
        "stop": run_out.stop, "error": run_out.error,
        "turns": len(run_out.steps),
        "tools_used": [s.tool for s in run_out.steps],
        "triage": state.triage,
        # Verbatim, so a run's record says what the model was told beyond the sources.
        "curator_notes": state.notes,
        "declaration": state.declaration,
        "n_screens": len((state.declaration or {}).get("screens", [])),
        "curated_screens": sorted(state.curated),
        "database": state.db_result,
        "summary": state.summary or run_out.final_text,
        "inventory": state.inventory,
        "pipeline": "v3" if state.v3 else "v2",
        "scope": state.scope,
        "metadata_model": state.metadata_model,
        "brief_chars": len(brief) if brief else None,
        "usage": llm.usage.summary(),
    }
