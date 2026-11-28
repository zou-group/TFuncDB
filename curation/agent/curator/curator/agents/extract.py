"""Extraction sub-agent — one call per (screen x schema block).

The system prompt is the block's own section of SCHEMA.md, verbatim: its prose, every
MUST and MAY field's definition, and each field's closed vocabulary exactly as the
schema writes it. Plus the cross-cutting sections, because a block cannot be applied
correctly without the unit-of-curation and screen-splitting rules.

Nothing is paraphrased into a prompt template and nothing is summarised. If the schema
changes, this agent's instructions change with it, with no code edit.
"""

from __future__ import annotations

import json

SYSTEM_TEMPLATE = """\
You are a curator filling ONE metadata block of a screen-metadata schema, for ONE \
screen. The authoritative definition of that block is reproduced below, verbatim from \
SCHEMA.md. Read it before you extract anything: it states what each field means, which \
fields are mandatory, and — where a field has a closed vocabulary — exactly which \
values are permitted.

RULES
1. Answer with values drawn from the schema text below. Where a field states \
"This MUST be one of:", your value MUST be one of those literal strings; do not invent \
a near-miss and do not paraphrase.
2. Ground every value in the source. Quote the sentence (from the manuscript) or name \
the column/value (from the data table) that supports it, in `evidence_quote`.
3. If the sources do not state a field, leave `value` empty and say why in \
`evidence_quote`. An honestly empty field is a finding. A plausible invention is not — \
it is indistinguishable from a real value downstream, which makes it worse than a gap.
4. Everything you write is for THIS screen only. Where the study ran several screens, \
do not carry a value across from another one unless the source says it applies to both.
5. Respect the schema's own scoping rules. A field defined as belonging to another \
block does not go here, and a field the schema says MUST NOT restate information \
carried by another field must not restate it.
6. Per-row measurements (a target's identifier, its fold change, its p-value) are NOT \
enumerated. Where a field's value is one column of the data table, declare it in \
`column_mapping`. A mapping has three parts, and every one of them is a field you fill \
in — never a sentence:

   * `source` — WHICH table. Omit it when the column is in the readout's own sheet. \
Give `file` (and `sheet`) when the value lives in another file, as it does when a \
pipeline emits fold changes and p-values as parallel matrices.
   * `value` — HOW to get it. `{{"operation": "column", "column": "p_value"}}` for a \
plain column. `{{"operation": "choose_by_sign", "direction_column": "LFC", \
"negative_column": "neg|p-value", "positive_column": "pos|p-value", "zero_policy": \
"null"}}` when the statistic is published as a depleted/enriched PAIR, as MAGeCK's \
`neg|` and `pos|` blocks are — the row's own direction selects which side applies.
   * `join` — only with a `source`: `left_key` is the column in THIS sheet, `right_key` \
the column in that one, `cardinality` is `one_to_one` or `many_to_one`. There is no \
default; an unjoined foreign table is rejected.

   Every column name must be copied exactly from the header. The build looks the name \
up and does nothing else with it: it will not split `"neg|p-value / pos|p-value"` into \
two columns, will not read a file out of `"out_screen_pval.csv:il4"`, and will not \
guess at a near miss. Any of those is reported as a column that does not exist, and the \
run is marked incomplete. If you find yourself wanting to write a rule in `note`, it \
belongs in `value` instead — `note` is documentation and is never executed.

Then check yourself: for every MUST field in this block, report in \
`must_field_report` whether you filled it, and if not, why the sources do not support it.

=== SCHEMA.md — BLOCK `{block}` (verbatim) ===
{block_text}

=== SCHEMA.md — GOVERNING SECTIONS (verbatim; these apply to every block) ===
{governing}
"""

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "fields": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "value": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                    "source": {"type": "string",
                               "description": "manuscript | data_table | schema_derived | none"},
                    "confidence": {"type": "number"},
                },
                "required": ["field", "value", "evidence_quote", "source", "confidence"],
                "additionalProperties": False,
            },
        },
        "column_mapping": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "schema_field": {"type": "string"},
                    "source": {
                        "type": "object",
                        "description": "The table this field's column is in. OMIT when "
                                       "it is the readout's own sheet.",
                        "properties": {
                            "file": {"type": "string"},
                            "sheet": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                    "value": {
                        "type": "object",
                        "description": "How the value is obtained.",
                        "properties": {
                            "operation": {
                                "type": "string",
                                "description": "`column` — take one column. "
                                               "`choose_by_sign` — the statistic is "
                                               "published as a depleted/enriched pair "
                                               "and the row's own direction selects "
                                               "the side."},
                            "column": {"type": "string",
                                       "description": "operation=column: the one column "
                                                      "name, copied from the header."},
                            "direction_column": {
                                "type": "string",
                                "description": "operation=choose_by_sign: the column "
                                               "whose SIGN selects the side, e.g. the "
                                               "log fold change."},
                            "negative_column": {"type": "string",
                                                "description": "used where direction < 0"},
                            "positive_column": {"type": "string",
                                                "description": "used where direction > 0"},
                            "zero_policy": {
                                "type": "string",
                                "description": "what a direction of exactly 0 yields. "
                                               "Only `null` is supported."},
                        },
                        "required": ["operation"],
                        "additionalProperties": False,
                    },
                    "join": {
                        "type": "object",
                        "description": "Required whenever `source` names another file: "
                                       "how its rows align to this readout's rows. "
                                       "Never inferred.",
                        "properties": {
                            "left_key": {"type": "string",
                                         "description": "column in THIS readout's sheet"},
                            "right_key": {"type": "string",
                                          "description": "column in the source file"},
                            "cardinality": {"type": "string",
                                            "description": "one_to_one | many_to_one"},
                        },
                        "required": ["left_key", "right_key", "cardinality"],
                        "additionalProperties": False,
                    },
                    "note": {"type": "string",
                             "description": "Documentation only. Never executed."},
                },
                "required": ["schema_field", "value", "note"],
                "additionalProperties": False,
            },
        },
        "must_field_report": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "status": {"type": "string",
                               "description": "filled | filled_via_column_mapping | unavailable"},
                    "reason": {"type": "string"},
                },
                "required": ["field", "status", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["fields", "column_mapping", "must_field_report"],
    "additionalProperties": False,
}


def _asked_for(blk, which: str) -> list[str]:
    """The block's fields minus the ones computed downstream (see `derived.DERIVED`).

    Asking for a derived field does not merely waste tokens: `screen_id` came back as
    the literal string `_<first-12-hex-of-sha1("10.1126/...")>` because the schema
    defines it as a hash, and `screen_n_targets` came back as a hand-summed cross-tab
    total that was off by two. The model cannot win at these, so it is not asked.
    """
    from .. import derived
    return [f for f in getattr(blk, which) if f not in derived.DERIVED]


def run(llm, *, schema, block: str, screen: dict, manuscript: str, table_view_text: str,
        effort: str = "medium") -> dict:
    """Extract one block for one screen. Returns the parsed result plus a MUST audit.

    The manuscript and the data table go in the system blocks ahead of the schema
    section, not in the user turn. They are byte-identical on every call of a run, so
    that ordering lets ~50k tokens of context be read from cache rather than re-sent
    fifty-odd times; in the user turn they would be behind the varying part of the
    prefix and would never cache.
    """
    from .. import derived
    blk = schema.block(block)
    must, may = _asked_for(blk, "must"), _asked_for(blk, "may")
    skipped = [f for f in blk.fields if f in derived.DERIVED]

    system = [
        "=== MANUSCRIPT (full text) ===\n" + manuscript,
        "=== DATA TABLE ===\n" + table_view_text,
        SYSTEM_TEMPLATE.format(block=block, block_text=blk.render(),
                               governing=schema.governing_text()),
    ]
    user = (
        f"=== THE SCREEN YOU ARE CURATING ===\n{json.dumps(screen, indent=2, default=str)}\n\n"
        f"=== TASK ===\n"
        f"Fill the `{block}` block for the screen above, using the manuscript and data "
        f"table given in your instructions. The mandatory fields YOU are responsible for "
        f"are: {', '.join(must) or '(none)'}. Optional fields: {', '.join(may) or '(none)'}.\n"
    )
    if skipped:
        user += (
            "\nDo NOT return these fields — they are computed after curation, from "
            "decisions you and the other sub-agents make, and a value invented here "
            "would silently override a correct one:\n"
            + "\n".join(f"  - {f}: {derived.DERIVED[f]}" for f in skipped) + "\n")
    user += (
        f"\nReturn a `fields` entry for every field you can support, `column_mapping` for "
        f"any field whose value is a column of the data table, and a `must_field_report` "
        f"entry for each of the {len(must)} mandatory fields listed above."
    )
    result = llm.structured(stage=f"extract:{screen.get('screen_key')}:{block}",
                            system=system, user=user, json_schema=RESULT_SCHEMA,
                            effort=effort, max_tokens=32000)

    # Deterministic audit of the self-report: the sub-agent says which MUSTs it filled;
    # this checks that claim against what it actually returned, so a block cannot be
    # reported complete while the field is absent. Scoped to the MUSTs it was actually
    # asked for — a derived field is not a gap.
    filled = {f["field"] for f in result.get("fields", []) if str(f.get("value", "")).strip()}
    mapped = {m["schema_field"] for m in result.get("column_mapping", [])}
    result["_audit"] = {
        "block": block,
        "must_total": len(must),
        "must_filled": sorted(f for f in must if f in filled or f in mapped),
        "must_missing": sorted(f for f in must if f not in filled and f not in mapped),
        "may_filled": sorted(f for f in may if f in filled or f in mapped),
        "derived_downstream": skipped,
        "returned_a_derived_field": sorted(f for f in (filled | mapped) if f in skipped),
        "unknown_fields": sorted(f for f in (filled | mapped)
                                 if f not in blk.fields and f not in skipped),
    }
    return result


# --------------------------------------------------------------------------------------
# batched extraction: one call per block covering MANY screens (or readouts) at once
# --------------------------------------------------------------------------------------
#: Units per call. A block for 28 readouts in one reply is long; chunks keep each reply well
#: inside max_tokens while still collapsing ~50 calls per study into ~7-10.
BATCH_SIZE = 10

BATCH_RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "units": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "unit_key": {"type": "string",
                                 "description": "copied exactly from the unit list"},
                    **RESULT_SCHEMA["properties"],
                },
                "required": ["unit_key", "fields", "column_mapping", "must_field_report"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["units"],
    "additionalProperties": False,
}


def _audit(result: dict, block: str, must: list, may: list, skipped: list, blk) -> dict:
    filled = {f["field"] for f in result.get("fields", []) if str(f.get("value", "")).strip()}
    mapped = {m["schema_field"] for m in result.get("column_mapping", [])}
    return {
        "block": block,
        "must_total": len(must),
        "must_filled": sorted(f for f in must if f in filled or f in mapped),
        "must_missing": sorted(f for f in must if f not in filled and f not in mapped),
        "may_filled": sorted(f for f in may if f in filled or f in mapped),
        "derived_downstream": skipped,
        "returned_a_derived_field": sorted(f for f in (filled | mapped) if f in skipped),
        "unknown_fields": sorted(f for f in (filled | mapped)
                                 if f not in blk.fields and f not in skipped),
    }


def run_batch(llm, *, schema, block: str, units: list[dict], manuscript: str,
              table_view_text: str, effort: str = "medium",
              playbook: str = "", model: str | None = None,
              mappings_declared: bool = False) -> dict[str, dict]:
    """Extract one block for several units (screens, or screen x readout) in one call.

    Same system prompt as `run` — manuscript, data table, the block's verbatim schema
    section — and the same per-unit result shape, so everything downstream is unchanged.
    What changes is that the sibling units are visible together. That is deliberate: a
    value that is identical across units the study distinguishes is the "vacuous" failure,
    and a curator filling all of a study's screens side by side can see it. The rule that
    each unit is curated on its own evidence is stated explicitly.

    Each unit dict must carry `unit_key`. Returns unit_key -> result (with `_audit`).
    A unit the model omits comes back with an empty result and a report saying so, never
    silently dropped.
    """
    from .. import derived
    blk = schema.block(block)
    must, may = _asked_for(blk, "must"), _asked_for(blk, "may")
    skipped = [f for f in blk.fields if f in derived.DERIVED]
    system = [
        "=== MANUSCRIPT (full text) ===\n" + manuscript,
        "=== DATA TABLE ===\n" + table_view_text,
        SYSTEM_TEMPLATE.format(block=block, block_text=blk.render(),
                               governing=schema.governing_text()),
    ]
    out: dict[str, dict] = {}
    for i in range(0, len(units), BATCH_SIZE):
        chunk = units[i:i + BATCH_SIZE]
        user = (
            f"=== THE UNITS YOU ARE CURATING ({len(chunk)} of {len(units)}) ===\n"
            + "\n\n".join(f"--- unit_key: {u['unit_key']} ---\n"
                          + json.dumps({k: v for k, v in u.items() if k != 'unit_key'},
                                       indent=1, default=str) for u in chunk)
            + f"\n\n=== TASK ===\nFill the `{block}` block for EACH unit above — one entry "
            f"in `units` per unit, with its `unit_key` copied exactly. Every unit is "
            f"curated on its own evidence: where units differ (cells, modality, readout, "
            f"condition, timepoint) the values must say how; where the source says a value "
            f"is shared, repeat it. The mandatory fields YOU are responsible for are: "
            f"{', '.join(must) or '(none)'}. Optional fields: {', '.join(may) or '(none)'}.\n"
        )
        if block == "effect":
            user += ("\n`effect_control_definition` is complete when it says: which "
                     "population, bin or sample is the denominator of the effect; when and "
                     "from what it was sampled (e.g. \"aliquot of the same transduced "
                     "library before stimulation\"); which control guides or constructs "
                     "set the null or the normalisation (non-targeting sgRNAs, the library "
                     "mean); and whether samples are paired (e.g. by donor). It describes the "
                     "COMPARATOR only — never the numerator, the readout, its stimulation, its "
                     "harvest time or its replicate count, which are other fields; restating "
                     "them is how a correct comparator gets graded as a different one. One "
                     "sentence, in the shape \"<comparator population, when/how sampled>; "
                     "<normalisation or null set by ...>; <pairing>\", e.g. \"pre-transfer "
                     "input pool of the transduced T cells; log fold changes z-scored against "
                     "the pool's 50 single-targeting control sgRNAs\". Leave out any part the "
                     "paper does not state — never write \"no paired analysis is stated\" or "
                     "\"no control guides\": a negative claim reads as a different comparator. "
                     "Both fields describe how the paper COMPUTED this screen's effects, so "
                     "they are filled even when the screen's per-target values are not "
                     "curatable (pooled with another screen in one analysis, figure-only, "
                     "per-donor): state the comparator and test of that analysis. "
                     "`effect_statistical_test` names every method that scored the effect, "
                     "plus — ONLY where the Methods state it for this screen — its analysis "
                     "mode and its multiple-testing correction (\"Wilcoxon rank sum test with "
                     "Benjamini-Hochberg correction\"). Never append a generic qualifier the "
                     "paper does not name (\"paired analysis\", \"FDR correction\"): an added "
                     "detail without a source sentence is graded unsupported. A tool used "
                     "only to cross-check concordance is named as such. Method names only — "
                     "not the comparison, which is the control definition.\n")
        if block == "assay":
            user += ("\n`assay_stimulation` names every component of the condition the "
                     "readout was taken under: each agonist with its form (plate-bound "
                     "anti-CD3, soluble anti-CD28, beads, an activator product), every "
                     "cytokine added to it (IL-2, TGF-beta1, a polarising cocktail), a drug "
                     "that DEFINES the arm (an adenosine agonist, cyclosporine), and the "
                     "regimen where it defines the arm (repeated every 2 days, chronic vs "
                     "acute). Where the readout was taken after a distinct RESTIMULATION, "
                     "that restimulation is the value — not the IL-2 the cells were "
                     "maintained in — and a proprietary product is named with what it "
                     "contains when the paper says (\"Cell Activation Cocktail "
                     "(PMA/ionomycin)\"). A protein-transport inhibitor added only to enable "
                     "intracellular staining is staining protocol, not stimulation, unless "
                     "it is part of the named stimulation product. In vivo, name the tumour or antigen "
                     "source AND how the T cells recognise it (\"NY-ESO-1 on A375 cells, "
                     "recognised through the transduced 1G4 TCR\"; \"B16 cells expressing an "
                     "mCherry-ovalbumin fusion\"). A shorter value that drops a component the "
                     "Methods state is incomplete.\n")
        if block == "cellular_system":
            user += ("\n`cellular_system_ontology_term_id`: the most specific CL term that "
                     "keeps the LINEAGE the cells were gated or isolated on (CD4+, CD8+). A "
                     "state term that drops the lineage (`effector T cell` for CD4+ CD25- "
                     "effector cells) is wrong: use a term carrying both, or else the lineage "
                     "term. `cellular_system_replicates_n` is the number of donors (human) or "
                     "independent biological replicates (mice, infusions) the screen's result "
                     "combines — read it from the Methods or the figure legend's `n = ...` / "
                     "\"two donors\". Where THIS screen's rows in the data table carry a donor "
                     "or mouse column, the number of distinct values there is the answer and "
                     "outranks a study-wide sentence (one experiment of a study may use 2 "
                     "donors and another 3). Leave it empty only if no source states it.\n")
        if block == "intervention":
            user += ("\n`intervention_library_name` is optional in the schema but MUST be filled "
                     "whenever the study used more than one library, because it is the only "
                     "structured field that tells two otherwise identical screens apart. Give "
                     "the paper's own name for it (\"ModPoKI transcription-factor knockin "
                     "library\", \"Brunello\", \"the 1,211-gene cell-surface and TCR-signalling "
                     "sublibrary\"). Naming it only inside `screen_title` leaves every consumer "
                     "— and every later re-curation — unable to tell which screen is which.\n")
            user += ("\n`intervention_delivery_system` is how the LIBRARY — the "
                     "perturbation-specific reagent (guides, ORFs, knock-in templates) — "
                     "entered the cells. Cas9 supplied separately (RNP electroporation, a Cas9 "
                     "transgenic line) does not change it: lentiviral guides + Cas9 RNP "
                     "(SLICE) is `lentiviral`. `other` only when the library's route is none "
                     "of the listed values.\n")
        if block == "phenotype":
            user += ("\n`phenotype_name` names what the selection measured, and three "
                     "abundance readouts are easy to conflate: guide or construct abundance "
                     "over time in culture with NO phenotypic sort (versus plasmid, input or "
                     "unsorted cells; a \"growth-based\" or dropout arm) is `T cell fitness`; "
                     "a dye-dilution sort (CFSE/CTV low vs high) is `proliferation`; "
                     "abundance recovered from an in vivo tissue is persistence or "
                     "accumulation in that tissue (\"T cell persistence in tumor\"). Use the "
                     "paper's own name for anything else.\n"
                     "`phenotype_category`: abundance-over-time readouts — fitness, dropout, "
                     "growth, expansion, dye dilution — are `proliferation` (the schema's "
                     "\"cell division or growth (e.g., expansion, survival)\"); use "
                     "`viability` only where death or survival is MEASURED directly "
                     "(apoptosis or live/dead staining). Abundance sustained over repeated "
                     "challenge or long-term engraftment is `persistence`. Staining or sorting "
                     "on a protein — including an intracellular cytokine (IL-2, IFN-gamma) — "
                     "is `protein_expression` (the schema lists IFN-gamma there); "
                     "`functional` is for secretion assays and target-cell killing.\n")
        if block == "effect" and any("readout" in u for u in chunk):
            user += ("\nUnits that carry a `readout` are ONE readout of a multi-readout "
                     "screen. For each, `effect_control_definition` states the comparison "
                     "THAT readout's effect is computed against, and "
                     "`effect_statistical_test` the method(s) that scored THAT readout. "
                     "Never write a value covering "
                     "several readouts (\"readout-specific: X uses ..., Y uses ...\", \"the "
                     "indicated input for each readout\", \"A or B as described for the "
                     "relevant readout\"): such a value is right for none of them. Where "
                     "the study states the same control and test for every readout, "
                     "repeat it.\n")
        if skipped:
            user += ("\nDo NOT return these fields — they are computed after curation:\n"
                     + "\n".join(f"  - {f}: {derived.DERIVED[f]}" for f in skipped) + "\n")
        if playbook:
            user += ("\n=== CURATION PLAYBOOK (lessons from expert review of earlier studies; "
                     "apply where relevant, the schema and this study's sources always "
                     "win) ===\n" + playbook + "\n")
        if mappings_declared:
            # v3: which column carries each per-row value (target name, fold change,
            # p-value, FDR) has already been declared by the orchestrator and validated
            # against the sheets. This sub-agent fills the descriptive metadata only.
            user += ("\nPer-row columns (target name, fold change, p-value, FDR, standard "
                     "error) are ALREADY declared by the orchestrator and verified against "
                     "the sheets — do NOT return any `column_mapping`. For those fields put "
                     "status `filled_via_column_mapping` in must_field_report. Fill every "
                     "other field from the manuscript and the table structure.\n")
        user += (f"\nFor each unit return `fields`, "
                 + ("" if mappings_declared else
                    "`column_mapping` for any field whose value is a column of the data "
                    "table, ")
                 + f"and a `must_field_report` entry for each of the {len(must)} mandatory "
                 f"fields.")
        res = llm.structured(stage=f"extractb:{block}:{i // BATCH_SIZE}", system=system,
                             user=user, json_schema=BATCH_RESULT_SCHEMA, effort=effort,
                             max_tokens=64000, model=model)
        got = {str(u.get("unit_key")): u for u in res.get("units", [])}
        for u in chunk:
            r = got.get(u["unit_key"])
            if r is None:
                r = {"fields": [], "column_mapping": [],
                     "must_field_report": [{"field": f, "status": "unavailable",
                                            "reason": "batched extraction returned no entry "
                                                      "for this unit"} for f in must]}
            r = {k: v for k, v in r.items() if k != "unit_key"}
            if mappings_declared:
                r["column_mapping"] = []
            r["_audit"] = _audit(r, block, must, may, skipped, blk)
            out[u["unit_key"]] = r
    return out
