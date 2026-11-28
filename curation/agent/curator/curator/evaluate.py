"""Score a run against a hand-curated ground truth.

The Schmidt ground truth was curated against an OLDER revision of SCHEMA.md than the
one this agent reads, so a naive column-by-column diff would charge the agent for the
schema's own changes. Three kinds of field are therefore kept apart in the report:

  comparable      the field exists in both revisions with the same meaning
  renamed         same meaning, different name (mapped, then compared)
  not_comparable  the field was dropped from the schema, or the ground truth has no
                  column for it — scored as N/A, never as wrong

Two accuracy numbers are reported. `strict` is normalised exact match, which is the
right test for closed vocabularies and identifiers and the wrong one for free text.
`semantic` adds an LLM judge over the fields strict matching rejected, so that
"Approximately day 9 after initial T-cell activation" and "day 9" are not counted as a
miss. Both numbers are given because each is misleading alone.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import pandas as pd

#: ground-truth column -> current schema field, where the schema renamed it.
RENAMED = {
    "phenotype_assay_method": "phenotype_method",
    "study_title": "screen_publication_title",
}

#: Fields the current schema defines but the ground truth has no column for, and fields
#: the ground truth carries that the current schema dropped. Reported, never scored.
NOT_COMPARABLE = {
    "phenotype_ontology_term_id",          # dropped from the current schema
    "screen_publication_first_author", "screen_publication_year",
    "screen_publication_journal", "screen_annotation_release",
    "screen_n_targets", "screen_n_phenotypes", "screen_curation_status",
    "screen_data_object", "screen_not_curated_reason",
    "screen_publication_pmid", "screen_publication_pmcid",
    "screen_id",                            # identifier convention, not a curated fact
}

#: Free text where exact match is meaningless and the judge decides.
FREE_TEXT = {
    "screen_title", "assay_description", "assay_culture_conditions",
    "assay_stimulation", "assay_stimulation_timepoint", "assay_harvest_timepoint",
    "assay_selection_pressure", "cellular_system_isolation_strategy",
    "phenotype_description", "phenotype_direction_convention",
    "intervention_library_name", "intervention_library_reference",
    "intervention_nuclease_type", "effect_control_definition",
    "effect_statistical_test", "screen_publication_title", "screen_data_url",
    "screen_raw_data_url", "cellular_system_AIRR_name", "cellular_system_AIRR_binder",
    "cellular_system_AIRR_signalling", "cellular_system_AIRR_antigen",
    "intervention_n_guides_per_target",
}

#: The current schema requires `cellular_system_name` to be the bare cell type; the
#: ground truth predates that rule and decorates it. Strip the decoration on both sides
#: so the comparison tests the cell type, not the schema revision.
_DECORATION = re.compile(r"\b(primary|human|mouse|murine|rat)\b", re.I)


def _norm(field: str, value: Any) -> str:
    s = "" if value is None else str(value).strip()
    # `"none"` is NOT empty. SCHEMA.md lists it as a value of
    # `intervention_expected_mrna_effect` (CRISPRn changes no transcript) and of
    # `assay_selection_pressure_category`. Reading it as a null scored three correctly
    # derived Shifrut fields as missing.
    if s.lower() in ("", "nan", "na", "n/a", "<na>"):
        return ""
    if field == "cellular_system_name":
        s = _DECORATION.sub(" ", s)
    s = s.lower().replace("γ", "gamma").replace("α", "alpha").replace("β", "beta")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _load_truth(path: str | Path) -> pd.DataFrame:
    text = Path(path).read_text(encoding="utf-8-sig")
    sep = "\t" if "\t" in text.split("\n", 1)[0] else ","
    return pd.read_csv(path, sep=sep, dtype=object, encoding="utf-8-sig")


#: Per-row fields: their value is one column of the curated effect/target data, not a
#: screen-level constant. They count toward mandatory-field coverage when the built
#: tables actually carry values, but they are not compared against a screen-level
#: ground-truth cell.
_PER_ROW = {"target_id", "target_name", "effect_logfc", "effect_pvalue", "effect_fdr",
            "effect_standard_error", "target_genomic_location", "target_is_endogenous"}


def _txt(v) -> str:
    """String form of a cell, NA-safe. `str(pd.NA or "")` raises rather than
    returning a falsy value, so the emptiness test has to go through pd.isna."""
    try:
        if v is None or pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(v).strip()
    return "" if s.lower() in ("nan", "<na>") else s      # `"none"` is a real value


def _extracted_screens(run_dir: str | Path) -> list[dict]:
    """One field->value record per (screen, readout), read from the built database.

    The database rather than `curated.json` because that is the artifact: the derived
    fields are computed at build time and never appear in what the sub-agents returned,
    so scoring the sub-agent output alone would under-report them as missing.
    """
    import duckdb

    db_path = Path(run_dir) / "screens.duckdb"
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        def tbl(name):
            try:
                return con.execute(f'SELECT * FROM "{name}"').df()
            except Exception:                                     # noqa: BLE001
                return pd.DataFrame()

        screen, cs = tbl("screen"), tbl("cellular_system")
        iv, assay, pheno = tbl("intervention"), tbl("assay"), tbl("phenotype")
        target, effect = tbl("target"), tbl("effect")
    finally:
        con.close()

    def row_for(df, sid, readout=None) -> dict:
        if df.empty or "screen_id" not in df:
            return {}
        sub = df[df["screen_id"] == sid]
        if readout is not None and "readout" in sub:
            sub = sub[sub["readout"] == readout]
        if sub.empty:
            return {}
        return {k: v for k, v in sub.iloc[0].to_dict().items()
                if k not in ("screen_id", "readout") and _txt(v)}

    out = []
    for _, s in screen.iterrows():
        sid = s["screen_id"]
        base = {k: v for k, v in s.to_dict().items()
                if not k.startswith("_") and _txt(v)}
        base.update(row_for(cs, sid))
        base.update(row_for(iv, sid))

        eff = effect[effect["screen_id"] == sid] if len(effect) else pd.DataFrame()
        tgt = target[target["target_id"].isin(eff["target_id"])] if len(eff) else pd.DataFrame()
        per_row = {f for f in _PER_ROW
                   if (f in eff.columns and eff[f].notna().any())
                   or (f in tgt.columns and tgt[f].notna().any())}
        for f in ("effect_control_definition", "effect_statistical_test", "target_type"):
            src = eff if f in eff.columns else (tgt if f in tgt.columns else None)
            if src is not None and len(src) and _txt(src[f].iloc[0]):
                base[f] = src[f].iloc[0]

        readouts = (pheno[pheno["screen_id"] == sid]["readout"].tolist()
                    if len(pheno) and "readout" in pheno else ["default"])
        for rk in (readouts or ["default"]):
            rec = dict(base)
            rec.update(row_for(assay, sid, rk))
            rec.update(row_for(pheno, sid, rk))
            out.append({"_screen_key": s.get("_screen_key", sid), "_readout": rk,
                        "_title": s.get("screen_title", ""),
                        "_column_mapped": sorted(per_row), **rec})
    return out


_ALIGN_ON = ("intervention_mode", "cellular_system_name", "phenotype_name")


def _align(extracted: list[dict], truth: pd.DataFrame) -> list[dict]:
    """Best-match of extracted records to ground-truth rows on the three fields that
    identify a screen. Reports unmatched records on both sides rather than quietly
    dropping them.

    The assignment is chosen to maximise the TOTAL score, not record by record. Greedy
    matching scored Shifrut's two proliferation screens against both ground-truth rows —
    the second one taking the adenosine row it had nothing in common with, and leaving
    the real adenosine readouts unmatched — because it had already spent the row that
    fitted. Every field of that pairing then counted as a mismatch. Which extra screen
    an over-split produces is a finding; scoring it against the wrong reference is noise.
    """
    truth_rows = truth.to_dict("records")
    scored = []
    for i, ex in enumerate(extracted):
        for j, gt in enumerate(truth_rows):
            score = sum(1 for f in _ALIGN_ON
                        if _norm(f, ex.get(f)) and _norm(f, ex.get(f)) == _norm(f, gt.get(f)))
            # phenotype is recorded under different names across revisions; a partial
            # (substring) hit still discriminates CD4/IL2 from CD8/IFNG.
            for f in _ALIGN_ON:
                a, b = _norm(f, ex.get(f)), _norm(f, gt.get(f))
                if a and b and a != b and (a in b or b in a):
                    score += 0.5
            scored.append((score, i, j))

    import numpy as np
    from scipy.optimize import linear_sum_assignment

    cost = np.zeros((len(extracted), len(truth_rows)))
    for score, i, j in scored:
        cost[i, j] = -score
    rows, cols = linear_sum_assignment(cost)

    used_e, used_t, pairs = set(), set(), []
    # Ordered by descending score so the report reads best-match first; ties break
    # toward the earliest-declared record, which keeps a supplementary re-run of an arm
    # from displacing the primary arm in the output.
    for score, i, j in sorted(((-cost[i, j], i, j) for i, j in zip(rows, cols)),
                              key=lambda t: (-t[0], t[1], t[2])):
        if score <= 0:
            continue
        used_e.add(i); used_t.add(j)
        pairs.append({"extracted": extracted[i], "truth": truth_rows[j],
                      "align_score": float(score)})
    for i, ex in enumerate(extracted):
        if i not in used_e:
            pairs.append({"extracted": ex, "truth": None, "align_score": 0})
    for j, gt in enumerate(truth_rows):
        if j not in used_t:
            pairs.append({"extracted": None, "truth": gt, "align_score": 0})
    return pairs


_JUDGE_SYSTEM = """\
You are scoring a curated metadata record against a hand-curated reference for the same \
screen. For each field decide whether the extracted value carries the SAME FACT as the \
reference value.

`equivalent` — same fact, different wording, formatting, granularity or synonym \
("day 9" vs "approximately day 9 after activation"; "MAGeCK RRA" vs "MAGeCK test"; \
"IL-2" vs "IL2").
`different` — a different fact, a different entity, or a value that adds a claim the \
reference does not make.
`reference_empty` — the reference has no value, so there is nothing to score against.

Be strict about identity (a different gene, cytokine, cell type, modality or library is \
`different`) and lenient about prose."""

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "field": {"type": "string"},
                    "verdict": {"type": "string",
                                "description": "equivalent | different | reference_empty"},
                    "note": {"type": "string"},
                },
                "required": ["field", "verdict", "note"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def run(*, schema, truth_path: str | Path, run_dir: str | Path,
        use_judge: bool = True) -> dict:
    run_dir = Path(run_dir)
    truth = _load_truth(truth_path)
    extracted = _extracted_screens(run_dir)
    pairs = _align(extracted, truth)

    schema_fields = [f for b in schema.blocks.values() for f in b.fields]
    must_fields = set(schema.all_must())
    gt_cols = set(truth.columns)

    def gt_value(gt: dict, field: str):
        if field in gt:
            return gt[field]
        for old, new in RENAMED.items():                     # field is the NEW name
            if new == field and old in gt:
                return gt[old]
        return None

    comparable, not_comparable = [], []
    for f in schema_fields:
        if f in NOT_COMPARABLE or f in _PER_ROW:
            not_comparable.append(f)
        elif f in gt_cols or any(new == f and old in gt_cols for old, new in RENAMED.items()):
            comparable.append(f)
        else:
            not_comparable.append(f)

    llm = None
    if use_judge:
        from .llm import LLM
        llm = LLM(run_dir / "logs")

    rows: list[dict] = []
    judge_errors: list[dict] = []
    for pair in pairs:
        ex, gt = pair["extracted"], pair["truth"]
        if ex is None or gt is None:
            continue
        first = len(rows)                 # this pair's rows start here
        pending = []
        for f in comparable:
            got, want = ex.get(f), gt_value(gt, f)
            ng, nw = _norm(f, got), _norm(f, want)
            if not nw:
                grade = "reference_empty"
            elif ng == nw:
                grade = "exact"
            elif ng and (ng in nw or nw in ng) and f not in FREE_TEXT:
                grade = "exact"                              # substring on a short vocab value
            else:
                grade = "mismatch"
                pending.append(f)
            rows.append({"screen": ex["_screen_key"], "readout": ex["_readout"],
                         "gt_screen": gt.get("screen_id"), "field": f,
                         "extracted": got, "truth": want, "strict": grade,
                         "is_must": f in must_fields})

        if llm and pending:
            payload = [{"field": f, "extracted": str(ex.get(f) or ""),
                        "reference": str(gt_value(gt, f) or "")} for f in pending]
            try:
                out = llm.structured(
                    stage=f"judge:{ex['_screen_key']}", system=_JUDGE_SYSTEM,
                    user=json.dumps(payload, indent=2), json_schema=_JUDGE_SCHEMA,
                    effort="medium", max_tokens=16000)
                verdicts = {v["field"]: v for v in out.get("verdicts", [])}
            except Exception as exc:                          # noqa: BLE001
                # Recorded beside the field rows, never among them: a row without the
                # field columns used to break the tally, so one judge failure lost the
                # whole report.
                verdicts = {}
                judge_errors.append({"screen": ex["_screen_key"], "readout": ex["_readout"],
                                     "error": f"{type(exc).__name__}: {exc}",
                                     "fields_not_judged": list(pending)})
            # A verdict belongs to the pair it was asked about, and only to a field the
            # judge was shown (a strict mismatch). Matching on the screen alone stamped one
            # readout's verdict onto the screen's other readouts, including fields that were
            # already exact, and those were then counted twice.
            for r in rows[first:]:
                if r["strict"] == "mismatch" and r["field"] in verdicts:
                    v = verdicts[r["field"]]
                    r["semantic"] = v["verdict"]
                    r["judge_note"] = v.get("note", "")

    detail = pd.DataFrame(rows)

    def _tally(df: pd.DataFrame) -> dict:
        scored = df[df["strict"] != "reference_empty"]
        exact = int((scored["strict"] == "exact").sum())
        sem = exact + int((scored.get("semantic", pd.Series(dtype=object))
                           == "equivalent").sum()) if "semantic" in scored else exact
        n = int(len(scored))
        return {"scored_fields": n,
                "strict_correct": exact,
                "strict_accuracy": round(exact / n, 3) if n else None,
                "semantic_correct": sem,
                "semantic_accuracy": round(sem / n, 3) if n else None,
                "reference_empty": int((df["strict"] == "reference_empty").sum())}

    # Both sides are counted in the same unit. The reference has one row per readout
    # record (screen x readout), and so does `extracted`; the number of distinct screens
    # is given separately.
    n_extracted = len(extracted)
    matched = [p for p in pairs if p["extracted"] and p["truth"]]

    must_cov, must_gaps = {}, {}
    for e in extracted:
        mapped = set(e.get("_column_mapped") or [])
        filled = [f for f in must_fields if str(e.get(f, "")).strip() or f in mapped]
        label = f"{e['_screen_key']}/{e['_readout']}"
        must_cov[label] = f"{len(filled)}/{len(must_fields)}"
        gaps = sorted(set(must_fields) - set(filled))
        if gaps:
            must_gaps[label] = gaps

    summary = {
        "screens": {
            "unit": "readout records (screen x readout)",
            "extracted": n_extracted,
            "extracted_distinct_screens": len({e["_screen_key"] for e in extracted}),
            "ground_truth": int(len(truth)),
            "count_correct": n_extracted == len(truth),
            "aligned": len(matched),
            "unmatched_extracted": [p["extracted"]["_screen_key"] for p in pairs
                                    if p["extracted"] and not p["truth"]],
            "unmatched_truth": [p["truth"].get("screen_id") for p in pairs
                                if p["truth"] and not p["extracted"]],
        },
        "fields": {
            "comparable": len(comparable),
            "not_comparable": len(not_comparable),
            "not_comparable_fields": sorted(not_comparable),
        },
        "accuracy_all": _tally(detail) if len(detail) else {},
        "accuracy_must_only": _tally(detail[detail["is_must"]]) if len(detail) else {},
        "must_coverage": must_cov,
        "must_gaps": must_gaps,
        "judge_errors": judge_errors,
        "usage": llm.usage.summary() if llm else None,
    }

    report = run_dir / "evaluation.json"
    report.write_text(json.dumps({"summary": summary, "detail": rows}, indent=2,
                                 default=str), encoding="utf-8")
    if len(detail):
        detail.to_csv(run_dir / "evaluation_fields.csv", index=False)
    return {"summary": summary, "report_path": str(report)}
