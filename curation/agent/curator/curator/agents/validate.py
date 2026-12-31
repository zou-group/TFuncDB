"""Validator sub-agent — re-read the schema and check what was extracted.

Two things about this stage were decided by measurement rather than design taste.

**What it may change.** Across three studies it made 7 corrections and moved the accuracy
score by zero points. Two rewrote `screen_id` and `screen_data_object` to the literal
placeholder `<first-12-hex-of-sha1(doi|title)>` copied out of the schema's worked example,
one changed a wrong count to a different wrong count, and one swapped one wrong ontology
term for another. The only two that were right were membership questions: a value that
was not in a list the schema writes down.

So one rule governs every write it is allowed to make: **the value it writes must be a
member of a closed vocabulary SCHEMA.md defines** — checked by `apply()` against the
parsed vocabulary, not against the model's claim to be citing one. That covers both paths
it can write through, correcting a wrong value and filling an empty mandatory one. The
second was added to the rule after the recovery path put "2" into an empty
`cellular_system_replicates_n` against a ground truth of 4, and lifted that run's
mandatory coverage to a spurious 36/36. Judgement is what it is bad at; membership in a
list is not judgement.

Measured over eleven runs: 48 verdicts changed something or flagged it. **Zero improved a
field's accuracy.** One replaced a correct `effect_control_definition` with a wrong one,
two rewrote identifiers to placeholder text, one filled an empty mandatory field wrongly.
The flags, by contrast, carry real signal — a flagged mandatory field was wrong 56% of
the time against a 20% base rate — so flagging is kept and writing is all but removed.

**How many calls it takes.** It used to run once per (screen x block), so a three-screen
study cost 21 validation calls, each re-reading the whole cached prefix. Since that
prefix — manuscript, data table, schema — dominates the price of a call, and since the
audit is the same audit either way, it now runs **once per screen** over every block at
once: the same mandatory fields, adjudicated the same way, in one pass instead of seven.
Freimer's 47 validation calls become 3.
"""

from __future__ import annotations

import json
from typing import Optional

SYSTEM_TEMPLATE = """\
You are auditing the metadata that another curator has already filled for ONE screen. \
Every block of the schema under audit is reproduced below, verbatim; those are the \
authority.

For each field the curator filled, return exactly one verdict:

* `ok` — the value is permitted by the schema and supported by the sources.
* `fix` — RESERVED FOR ONE CASE ONLY: the field has a closed vocabulary (the schema \
says "MUST be one of" and lists the members) and the curator's value is not one of \
them. Give the member it should be in `corrected_value`. The vocabularies in force are \
listed for you below; a `fix` on any field not in that list, or to a value not in its \
list, is discarded automatically — so do not spend the effort.
* `unsupported` — anything else you doubt: a value the sources do not support, one that \
looks carried over from another screen of the same study, an evidence quote that does \
not say what the value claims, a per-row measurement sitting in a constant field, a \
category that is defensible but arguable. This FLAGS the field for a human and does NOT \
change it.

This asymmetry is deliberate and measured. Corrections outside closed vocabularies have \
historically replaced right values with wrong ones and have never once improved \
accuracy; flags have. When you are unsure you are not being cautious by guessing — you \
are being useful by flagging.

Every verdict MUST name the `block` it belongs to, and the `readout` if the field came \
from a readout-scoped block (`assay`, `phenotype`); leave `readout` empty for the \
screen-scoped blocks. A verdict whose block and readout do not match a unit you were \
given is discarded.

Also report, in `missing_musts`, any mandatory field that is absent or empty but that \
the sources DO in fact support — quote the support, and name its block and readout. This \
is recorded for a human; it is only written into the record when the field has a closed \
vocabulary and your value is a member of it.

Check specifically for:
- values outside a closed vocabulary the schema defines (the only correctable case);
- values that restate information the schema assigns to a different field;
- values carried over from a different screen of the same study;
- evidence quotes that do not actually say what the value claims;
- a value that is really a per-row measurement and belongs in the column mapping.

=== CLOSED VOCABULARIES IN FORCE ===
{vocabularies}

=== SCHEMA.md — THE BLOCKS UNDER AUDIT (verbatim) ===
{block_text}

=== SCHEMA.md — GOVERNING SECTIONS (verbatim) ===
{governing}
"""

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block": {"type": "string"},
                    "readout": {"type": "string",
                                "description": "empty for a screen-scoped block"},
                    "field": {"type": "string"},
                    "verdict": {"type": "string",
                                "description": "ok | fix | unsupported. `fix` is only "
                                               "for a closed-vocabulary violation."},
                    "corrected_value": {"type": "string"},
                    "justification": {"type": "string"},
                    "citation_type": {"type": "string",
                                      "description": "schema_rule | manuscript | "
                                                     "data_table | none"},
                },
                "required": ["block", "readout", "field", "verdict", "corrected_value",
                             "justification", "citation_type"],
                "additionalProperties": False,
            },
        },
        "missing_musts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block": {"type": "string"},
                    "readout": {"type": "string"},
                    "field": {"type": "string"},
                    "supported_value": {"type": "string"},
                    "evidence_quote": {"type": "string"},
                },
                "required": ["block", "readout", "field", "supported_value",
                             "evidence_quote"],
                "additionalProperties": False,
            },
        },
        "screen_assessment": {"type": "string"},
    },
    "required": ["verdicts", "missing_musts", "screen_assessment"],
    "additionalProperties": False,
}

#: SCHEMA.md §screen-splitting: these vary along the readout axis, the rest are
#: screen-constant. Mirrors `brain.READOUT_BLOCKS`.
READOUT_BLOCKS = ("assay", "phenotype")


def _scope(schema, block: str) -> list[str]:
    from .. import derived
    return [f for f in schema.block(block).must if f not in derived.DERIVED]


def _payload(block_dict, scope: list[str]) -> dict:
    return {
        "fields": [f for f in (block_dict or {}).get("fields", [])
                   if f.get("field") in scope],
        "column_mapping": [m for m in (block_dict or {}).get("column_mapping", [])
                           if m.get("schema_field") in scope],
    }


def run_screen(llm, *, schema, screen: dict, entry: dict, manuscript: str,
               table_view_text: str, blocks: tuple, effort: str = "medium") -> dict:
    """Audit one screen's mandatory fields across every block, in one call.

    `entry` is the curated record: `{"blocks": {block: extracted}, "readouts": {rk:
    {block: extracted}}}`. Returns the raw verdicts plus a deterministic coverage audit —
    without it a unit can come back clean because it was never looked at, which is
    indistinguishable from having passed.
    """
    screen_blocks = [b for b in blocks if b not in READOUT_BLOCKS]
    readout_blocks = [b for b in blocks if b in READOUT_BLOCKS]
    readouts = list(entry.get("readouts", {}))

    scopes = {b: _scope(schema, b) for b in blocks}
    vocab = {}
    lines = []
    for b in blocks:
        for f in scopes[b]:
            v = schema.vocabulary(b, f)
            if v:
                vocab[(b, f)] = v
                lines.append(f"- `{b}.{f}` MUST be one of: "
                             + ", ".join(f'`"{x}"`' for x in v))
    vocab_text = "\n".join(lines) or (
        "(none — no mandatory field under audit has a closed vocabulary, so NO `fix` is "
        "applicable. Use `ok` or `unsupported`.)")

    units = []
    for b in screen_blocks:
        units.append({"block": b, "readout": "", "mandatory_fields": scopes[b],
                      "curated": _payload(entry.get("blocks", {}).get(b), scopes[b])})
    for rk in readouts:
        for b in readout_blocks:
            units.append({"block": b, "readout": rk, "mandatory_fields": scopes[b],
                          "curated": _payload(
                              entry.get("readouts", {}).get(rk, {}).get(b), scopes[b])})

    # Same most-stable-first ordering as extraction, so the manuscript and table blocks
    # are read from the cache the extractors just wrote. All blocks now share ONE schema
    # section, so every screen of the study reuses one prefix rather than seven.
    system = [
        "=== MANUSCRIPT (full text) ===\n" + manuscript,
        "=== DATA TABLE ===\n" + table_view_text,
        SYSTEM_TEMPLATE.format(
            vocabularies=vocab_text,
            block_text="\n\n".join(schema.block(b).render() for b in blocks),
            governing=schema.governing_text()),
    ]
    n_fields = sum(len(u["mandatory_fields"]) for u in units)
    user = (
        f"=== THE SCREEN ===\n{json.dumps(screen, indent=2, default=str)}\n\n"
        f"=== WHAT THE CURATOR FILLED ===\n{json.dumps(units, indent=2, default=str)}\n\n"
        f"=== TASK ===\nThere are {len(units)} units above (block + readout). Return "
        f"exactly one verdict for EVERY mandatory field of EVERY unit — {n_fields} "
        f"verdicts in total — including fields left empty, which are `missing_musts` "
        f"candidates if the sources support a value. Ignore every field not listed in a "
        f"unit's `mandatory_fields`."
    )
    result = llm.structured(stage=f"validate:{screen.get('screen_key')}",
                            system=system, user=user, json_schema=RESULT_SCHEMA,
                            effort=effort, max_tokens=32000)

    seen = {(v.get("block"), v.get("readout") or "", v.get("field"))
            for v in result.get("verdicts", [])} | \
           {(m.get("block"), m.get("readout") or "", m.get("field"))
            for m in result.get("missing_musts", [])}
    wanted = {(u["block"], u["readout"], f) for u in units for f in u["mandatory_fields"]}
    result["_audit"] = {
        "units": len(units),
        "must_in_scope": len(wanted),
        "must_adjudicated": len(wanted & seen),
        "must_not_adjudicated": sorted(f"{b}/{r or '-'}/{f}" for b, r, f in wanted - seen),
        "out_of_scope_verdicts": sorted(f"{b}/{r or '-'}/{f}" for b, r, f in seen - wanted),
        "closed_vocabulary_fields": sorted(f"{b}.{f}" for b, f in vocab),
    }
    result["_vocabularies"] = {f"{b}.{f}": v for (b, f), v in vocab.items()}
    return result


def apply_screen(entry: dict, result: dict,
                 scope: tuple = ()) -> tuple[dict, list[dict]]:
    """Merge one screen's verdicts back into its curated blocks.

    Routes each verdict to the unit it names. A verdict for a block or readout that was
    not under audit is dropped rather than applied somewhere plausible — misrouting a
    correction is the failure this stage exists to prevent, not to commit.
    """
    vocabularies = result.get("_vocabularies") or {}
    changes = []

    def slot(block, readout):
        if readout:
            return (entry.get("readouts", {}).get(readout) or {}).get(block)
        return entry.get("blocks", {}).get(block)

    by_unit = {}
    for v in result.get("verdicts", []):
        by_unit.setdefault((v.get("block"), v.get("readout") or ""),
                           {"verdicts": [], "missing_musts": []})["verdicts"].append(v)
    for m in result.get("missing_musts", []):
        by_unit.setdefault((m.get("block"), m.get("readout") or ""),
                           {"verdicts": [], "missing_musts": []})["missing_musts"].append(m)

    for (block, readout), payload in by_unit.items():
        target = slot(block, readout)
        if target is None:
            changes.append({"block": block, "readout": readout, "action": "unit_unknown",
                            "reason": "verdicts named a block/readout that was not under "
                                      "audit; discarded"})
            continue
        vocab = {f: v for k, v in vocabularies.items()
                 for b, f in [k.split(".", 1)] if b == block}
        merged, unit_changes = apply(target, payload, vocab)
        target.clear()
        target.update(merged)
        for c in unit_changes:
            changes.append({"block": block, "readout": readout, **c})

    for blk in (entry.get("blocks") or {}).values():
        if isinstance(blk, dict):
            blk.setdefault("_validation", {"block_assessment": "", "changes": []})
    for blocks_ in (entry.get("readouts") or {}).values():
        for blk in (blocks_ or {}).values():
            if isinstance(blk, dict):
                blk.setdefault("_validation", {"block_assessment": "", "changes": []})

    # A scoped re-audit replaces only its own blocks' changes; the rest of the screen
    # was not looked at this time and its earlier verdicts still stand.
    previous = (entry.get("_validation") or {}).get("changes", [])
    kept = [c for c in previous if scope and c.get("block") not in scope]
    entry["_validation"] = {"screen_assessment": result.get("screen_assessment", ""),
                            "audit": result.get("_audit"),
                            "scope": list(scope) or "all",
                            "changes": kept + changes}
    return entry, changes


def apply(extracted: dict, verdicts: dict,
          vocabularies: "dict[str, list[str]] | None" = None) -> tuple[dict, list[dict]]:
    """Merge validator verdicts into the extracted block.

    A `fix` survives only as a closed-vocabulary repair, and the test is run here against
    the vocabulary parsed out of SCHEMA.md — not against the model's claim that it was
    citing one. Everything else becomes a flag, whatever the model called it. That is the
    whole guard: the model chooses what to raise, this function chooses what may change.
    """
    vocabularies = vocabularies if vocabularies is not None else \
        extracted.get("_vocabularies") or verdicts.get("_vocabularies") or {}
    by_field = {f["field"]: f for f in extracted.get("fields", [])}
    changes: list[dict] = []

    def demote(fld, v, reason):
        changes.append({"field": fld, "action": "fix_downgraded_to_flag",
                        "value": by_field.get(fld, {}).get("value"),
                        "proposed": v.get("corrected_value"),
                        "reason": reason,
                        "justification": v.get("justification")})

    for v in verdicts.get("verdicts", []):
        fld, verdict = v.get("field"), v.get("verdict")
        if verdict == "fix":
            cited = v.get("citation_type") in ("schema_rule", "manuscript", "data_table") \
                and bool(str(v.get("justification", "")).strip())
            allowed = vocabularies.get(fld) or []
            current = str(by_field.get(fld, {}).get("value", "")).strip()
            proposed = str(v.get("corrected_value", "")).strip()
            if not cited:
                changes.append({"field": fld, "action": "fix_rejected_uncited",
                                "was": current, "proposed": proposed,
                                "reason": "validator proposed a change without citing a "
                                          "schema rule or source text"})
                continue
            if not allowed:
                demote(fld, v, "field has no closed vocabulary; corrections outside a "
                               "closed vocabulary are flags, not edits")
                continue
            if current and current in allowed:
                demote(fld, v, f"current value {current!r} is already a member of the "
                               f"vocabulary; a preference between two valid members is "
                               f"judgement, not a violation")
                continue
            if proposed not in allowed:
                demote(fld, v, f"proposed value {proposed!r} is not in the vocabulary "
                               f"{allowed}")
                continue
            row = by_field.setdefault(fld, {"field": fld, "value": "", "evidence_quote": "",
                                            "source": "validator", "confidence": 0.5})
            changes.append({"field": fld, "action": "corrected", "was": row.get("value"),
                            "now": proposed, "justification": v.get("justification"),
                            "citation_type": v.get("citation_type"),
                            "rule": "closed_vocabulary_membership"})
            row["value"] = proposed
            row["evidence_quote"] = v.get("justification", "")
            row["source"] = f"validator:{v.get('citation_type')}"
        elif verdict == "unsupported":
            changes.append({"field": fld, "action": "flagged",
                            "value": by_field.get(fld, {}).get("value"),
                            "reason": v.get("justification")})

    # Recovery obeys the same rule as correction: the validator may write a value only
    # when it is a member of a closed vocabulary. Its one observed recovery filled an
    # empty `cellular_system_replicates_n` with "2" against a ground truth of 4 — which
    # also lifted that run's mandatory coverage to a spurious 36/36. An empty mandatory
    # field is a visible gap; a plausible wrong number in it is not.
    for m in verdicts.get("missing_musts", []):
        fld = m.get("field")
        if by_field.get(fld, {}).get("value"):
            continue
        proposed = str(m.get("supported_value", "")).strip()
        if not proposed:
            continue
        allowed = vocabularies.get(fld) or []
        if proposed not in allowed:
            changes.append({"field": fld, "action": "proposed_must",
                            "proposed": proposed, "evidence": m.get("evidence_quote"),
                            "reason": ("field has no closed vocabulary; recorded for a "
                                       "human rather than written" if not allowed else
                                       f"proposed value is not in the vocabulary {allowed}")})
            continue
        by_field[fld] = {"field": fld, "value": proposed,
                         "evidence_quote": m.get("evidence_quote", ""),
                         "source": "validator:recovered", "confidence": 0.6}
        changes.append({"field": fld, "action": "recovered_must", "now": proposed,
                        "evidence": m.get("evidence_quote"),
                        "rule": "closed_vocabulary_membership"})

    out = dict(extracted)
    out["fields"] = list(by_field.values())
    out["_validation"] = {"block_assessment": verdicts.get("block_assessment", ""),
                          "changes": changes}
    return out, changes
