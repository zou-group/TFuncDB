"""Triage sub-agent — which supplemental table holds the functional-screen effect data.

Given the full manuscript and a complete structural description of every sheet, decide
per sheet whether it is per-target effect-size data from a functional genetic screen,
and which sheet is the best one to curate from.

No keyword rules, no gene-vs-guide regex, no filename heuristics. A supplement is a
set of tables with captions; deciding which one is the screen result is reading
comprehension, and it is done here by reading.
"""

from __future__ import annotations

import json
import os
from typing import Optional

from .. import sources

SYSTEM = """\
You are triaging the supplementary tables of one publication.

Your single question, per sheet: **is this sheet per-target effect-size data from a \
functional genetic perturbation screen?** That is, does each row carry a perturbed \
target (usually a gene) together with a measured effect for it — a fold change, a \
score, a p-value, an FDR?

Things that are NOT screen effect data, however screen-adjacent they look: sgRNA / \
guide library listings, oligo and primer tables, antibody and reagent lists, raw count \
matrices, normalised expression matrices, pathway or GO enrichment results (their rows \
are terms, not targets), and clinical or donor metadata.

You are given the complete structure of each sheet: every column, every distinct value \
of every low-cardinality column with exact row counts, and the cross-tabulation of \
those columns. Note that some sheets embed their own data dictionary as extra columns \
— read it, it often states the statistical test and the hit criteria.

Where several sheets hold the same screens in different form (for example one long \
stacked table plus one sheet per arm), say so explicitly in `relationships` and pick \
the one that makes the study's screen structure most legible as `primary_sheet`.

Ground every judgement in what you can point to: a column name, a distinct value, a \
row count, or a sentence from the manuscript."""

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "sheets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file": {"type": "string"},
                    "sheet": {"type": "string"},
                    "is_screen_effect_data": {"type": "boolean"},
                    "content_description": {"type": "string"},
                    "rationale": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["file", "sheet", "is_screen_effect_data",
                             "content_description", "rationale", "evidence"],
                "additionalProperties": False,
            },
        },
        "primary_file": {"type": "string"},
        "primary_sheet": {"type": "string"},
        "primary_rationale": {"type": "string"},
        "relationships": {"type": "string"},
    },
    "required": ["sheets", "primary_file", "primary_sheet", "primary_rationale",
                 "relationships"],
    "additionalProperties": False,
}


def run(llm, *, files: list[dict], manuscript: str, effort: str = "medium") -> dict:
    """Returns the parsed triage result. `files` is `sources.list_files(...)` output."""
    blocks: list[str] = []
    for f in files:
        if not f.get("is_table"):
            blocks.append(f"## {f['name']}  ({f['bytes']:,} bytes, not a table file)")
            continue
        blocks.append(f"## {f['name']}  ({f['bytes']:,} bytes)")
        try:
            names = sources.sheet_names(f["path"])
        except Exception as exc:                              # noqa: BLE001
            # One file that is not what its extension claims (an HTML error page saved as
            # .xlsx) must not stop triage of the files that are fine.
            blocks.append(f"### UNREADABLE FILE: {type(exc).__name__}: {exc}")
            continue
        for sheet in names:
            try:
                st = sources.table_structure(f["path"], sheet)
            except Exception as exc:                          # noqa: BLE001
                blocks.append(f"### sheet `{sheet}` — UNREADABLE: {type(exc).__name__}: {exc}")
                continue
            blocks.append(
                f"### sheet `{sheet}` — {st['n_rows']:,} rows x {st['n_cols']} cols\n"
                + json.dumps({"columns": st["columns"],
                              "axis_combinations": st["axis_combinations"][:60],
                              "head": st["head"]}, indent=1, default=str))

    user = (
        "=== SUPPLEMENTARY TABLES (complete structure of every sheet) ===\n"
        + "\n\n".join(blocks)
        + "\n\n=== MANUSCRIPT (full text) ===\n" + manuscript
        + "\n\n=== TASK ===\nClassify every sheet listed above and name the primary one."
    )
    return llm.structured(stage="triage", system=SYSTEM, user=user,
                          json_schema=RESULT_SCHEMA, effort=effort, max_tokens=32000,
                          # Triage is one call whose cost is almost all uncached input; the
                          # orchestrator re-verifies its choice with exact queries, so a
                          # cheaper model is a safe default here (env-overridable).
                          model=os.environ.get("CURATOR_TRIAGE_MODEL") or None)
