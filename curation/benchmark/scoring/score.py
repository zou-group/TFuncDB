"""Scorer for the arm comparison. Implements GRADING.md exactly.

Two grades are produced for every run and they differ in EXACTLY two places:

    exact_conformance   screens matched row-to-row; `underspecified` descriptive value = 0.5
    info_recovery       screens matched tuple-to-tuple; `underspecified` = 1.0

Everything else — which fields are judged at all, how vocabularies and numbers are compared,
what counts as a fabrication — is identical between them, so the gap between the two numbers
is interpretable on its own.

Nothing in here is arm-aware. The judge never sees which arm produced a value.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

import common as C

# --------------------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------------------
_PLACEHOLDER = {"", "na", "n/a", "none", "null", "unknown", "unspecified", "tbd", "-", "--", "nan"}


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v).strip()


def _norm(v) -> str:
    s = _s(v).lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;,")


def _norm_token(v) -> str:
    return re.sub(r"[^a-z0-9]+", "", _norm(v))


def _is_empty(v) -> bool:
    return _norm(v) in _PLACEHOLDER


def _canon_curie(v) -> str:
    s = _norm(v).replace("_", ":").replace(" ", "")
    m = re.match(r"^([a-z]+):?(\d+)$", s)
    return f"{m.group(1).upper()}:{m.group(2)}" if m else _s(v).strip()


def _num(v):
    try:
        return float(re.sub(r"[^0-9.eE+-]", "", _s(v)) or "nan")
    except ValueError:
        return float("nan")


#: A more specific cell type under a generic truth term is correct, not wrong. Small and
#: curated deliberately: an open-ended ontology walk would let an unverified guess score.
CL_ANCESTORS = {
    "CL:0000624": {"CL:0000084"},                       # CD4+ ab T cell -> T cell
    "CL:0000625": {"CL:0000084"},                       # CD8+ ab T cell -> T cell
    "CL:0000792": {"CL:0000624", "CL:0000084"},         # Treg -> CD4 -> T cell
    "CL:0000899": {"CL:0000624", "CL:0000084"},         # Th17 -> CD4 -> T cell
    "CL:0000546": {"CL:0000624", "CL:0000084"},         # Th2 -> CD4 -> T cell
    "CL:0000545": {"CL:0000624", "CL:0000084"},         # Th1 -> CD4 -> T cell
    "CL:0000895": {"CL:0000624", "CL:0000084"},         # naive CD4+ ab T cell -> CD4 -> T cell
    "CL:0000900": {"CL:0000625", "CL:0000084"},         # naive CD8+ ab T cell -> CD8 -> T cell
}


#: Scorer versions. "v1" is the pre-registered scorer, frozen so that reported numbers
#: reproduce. "v2" (2026-10-12) corrects three defects found auditing v3's failures:
#:   * tokens: "IL-4" split into {il, 4} and no longer matched "Il4" — a letter-hyphen-digit
#:     join is closed up before tokenising;
#:   * alignment: greedy matching on four fields swapped screens that differ only in CAR
#:     construct, library, tumour model or tissue — v2 keeps the SAME eligibility gate but
#:     picks the one-to-one assignment that maximises similarity including those facets;
#:   * vacuity: a value shared across screens the reference separates was zeroed even
#:     where it exactly equalled its own reference — v2 lets the judge see it first
#:     (see evaluate_run.py).
#: "v3" (2026-10-13) is v2 plus four corrections found by auditing the per-verdict
#: distribution across arms. Each one was a rule that charged a different price to arms
#: doing different amounts of work, so each is applied identically to every arm:
#:   * `underspecified` was a flat 0.5 whatever the shortfall, so a value naming the
#:     reagent and missing only its dose scored exactly what a three-word paraphrase
#:     scored. v3 grades it by how much of the reference's content is recovered.
#:   * `declared_but_empty` (0.0) fired only on arms that DECLARE a source column; an arm
#:     that declares nothing and writes a reason got `absent_with_reason`, excluded from
#:     the denominator. v3 treats an explained non-resolution the same either way.
#:   * screen alignment maximised the NUMBER of matched pairs before their similarity, so
#:     an extra admissible pair could displace a better one. v3 maximises similarity only.
#:   * two naive-T-cell CL terms were missing from `CL_ANCESTORS`, making a more specific
#:     correct term score as wrong.
#: "v4" (2026-10-14) is v3 plus two matching corrections found diagnosing the 11-study run:
#:   * `intervention_library_name` joins the alignment tie-break facets. Library is
#:     screen-constant and is exactly what separates blaeschke's TF- and SR-library screens, but
#:     the matcher never looked at it, so it paired reference records across libraries.
#:   * vacuity compares reference values SEMANTICALLY (token overlap) instead of by exact
#:     string. Reference records often word one shared control several ways — schmidt's seven
#:     cytokine records share a control and differ only in a trailing clause — and exact-string
#:     comparison read that drift as the reference distinguishing them, zeroing a correct
#:     uniform answer.
SCORER_VERSIONS = ("v1", "v2", "v3", "v4")

#: v4 vacuity: two reference values are the same referent when their token Jaccard is at least
#: this. Set so that wording drift merges (schmidt's controls, freimer's IL-2 vs CTLA4 bins whose
#: only difference is already carried by phenotype_name) while genuinely different methods stay
#: apart (goodman's mixed-effects model vs its DESeq2 FlowSeq analysis: Jaccard < 0.2).
VACUITY_SAME_REFERENT = 0.5
_LETTER_HYPHEN_DIGIT = re.compile(r"(?<=[a-z])-(?=[0-9])")


def _tokens(v, v2: bool = False) -> set:
    s = _norm(v)
    if v2:
        s = _LETTER_HYPHEN_DIGIT.sub("", s)
    return set(re.findall(r"[a-z0-9]+", s))


def _tok_overlap(a: str, b: str, v2: bool = False) -> float:
    ta, tb = _tokens(a, v2), _tokens(b, v2)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# --------------------------------------------------------------------------------------
# screen alignment
# --------------------------------------------------------------------------------------
_MATCH_WEIGHTS = {
    "intervention_mode": 3.0,
    "phenotype_name": 3.0,
    "cellular_system_name": 2.0,
    "assay_stimulation": 1.0,
}


#: v2 only, and only to choose AMONG pairs the core similarity already admits: the facets
#: that separate a study's screens from one another but are not in the core.
_TIEBREAK_WEIGHTS = {
    "cellular_system_AIRR_name": 2.0,
    "screen_title": 1.0,
    "assay_harvest_timepoint": 0.5,
}


def _similarity(pred: dict, truth: dict, v2: bool = False,
                weights: dict | None = None) -> float:
    tot = num = 0.0
    for f, w in (weights or _MATCH_WEIGHTS).items():
        p, t = _s(pred.get(f)), _s(truth.get(f))
        if _is_empty(t):
            continue
        tot += w
        if f == "intervention_mode":
            num += w * (1.0 if _norm_token(p) == _norm_token(t) else 0.0)
        else:
            num += w * _tok_overlap(p, t, v2)
    return num / tot if tot else 0.0


def align_rows_v2(preds: list[dict], truths: list[dict], *, threshold: float = 0.34,
                  v3: bool = False, v4: bool = False):
    """v2: same eligibility as v1 (core similarity >= threshold, tokens fixed), but the
    one-to-one assignment is OPTIMAL rather than greedy.

    v2 scored an admissible pair as `10.0 + similarity`, so the constant dominated and the
    assignment maximised the COUNT of admissible pairs before their quality — which let a
    marginal pair displace a better one (it mis-paired Shifrut's pilot and CROP-seq screens).
    v3 drops the constant and maximises similarity alone. Admissible pairs still outrank
    non-admissible ones, whose gain is 0, so the match count is not sacrificed; only the
    tie-breaking between competing assignments changes.
    """
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    if not preds or not truths:
        return {"matches": [], "unmatched_pred": list(range(len(preds))),
                "unmatched_truth": list(range(len(truths)))}
    ext_w = {**_MATCH_WEIGHTS, **_TIEBREAK_WEIGHTS,
             **({"intervention_library_name": 2.0} if v4 else {})}
    core = np.zeros((len(preds), len(truths)))
    gain = np.zeros_like(core)
    for pi, p in enumerate(preds):
        for ti, t in enumerate(truths):
            c = _similarity(p, t, v2=True)
            core[pi, ti] = c
            if c >= threshold:
                ext = _similarity(p, t, v2=True, weights=ext_w)
                gain[pi, ti] = ext if v3 else 10.0 + ext
    rows, cols = linear_sum_assignment(-gain)
    matches = [{"pred_i": int(pi), "truth_i": int(ti), "similarity": round(float(core[pi, ti]), 4)}
               for pi, ti in zip(rows, cols) if gain[pi, ti] > 0]
    used_p = {m["pred_i"] for m in matches}
    used_t = {m["truth_i"] for m in matches}
    return {
        "matches": sorted(matches, key=lambda m: -m["similarity"]),
        "unmatched_pred": [i for i in range(len(preds)) if i not in used_p],
        "unmatched_truth": [i for i in range(len(truths)) if i not in used_t],
    }


def align_rows(preds: list[dict], truths: list[dict], *, threshold: float = 0.34):
    """Greedy max-similarity one-to-one matching of predicted screens to truth screens."""
    pairs = sorted(
        ((_similarity(p, t), pi, ti) for pi, p in enumerate(preds) for ti, t in enumerate(truths)),
        key=lambda x: -x[0],
    )
    used_p, used_t, matches = set(), set(), []
    for sim, pi, ti in pairs:
        if sim < threshold or pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matches.append({"pred_i": pi, "truth_i": ti, "similarity": round(sim, 4)})
    return {
        "matches": matches,
        "unmatched_pred": [i for i in range(len(preds)) if i not in used_p],
        "unmatched_truth": [i for i in range(len(truths)) if i not in used_t],
    }


def align_tuples(preds: list[dict], truths: list[dict], *, threshold: float = 0.34,
                 v2: bool = False):
    """Information-recovery alignment (GRADING.md §1).

    Both sides are flattened to (cellular system x modality x readout x condition) tuples and
    matched as sets, so a study split 5-ways by one arm and 1-way by the reference is not
    charged for the grouping. A predicted screen may satisfy several truth tuples and vice
    versa: this is a coverage question, not a bijection.
    """
    covered_t, covering_p = set(), set()
    links = []
    for ti, t in enumerate(truths):
        best = (0.0, None)
        for pi, p in enumerate(preds):
            sim = _similarity(p, t, v2=v2)
            if sim > best[0]:
                best = (sim, pi)
        if best[1] is not None and best[0] >= threshold:
            covered_t.add(ti)
            covering_p.add(best[1])
            links.append({"truth_i": ti, "pred_i": best[1], "similarity": round(best[0], 4)})
    return {
        "links": links,
        "covered_truth": sorted(covered_t),
        "uncovered_truth": [i for i in range(len(truths)) if i not in covered_t],
        "unused_pred": [i for i in range(len(preds)) if i not in covering_p],
    }


# --------------------------------------------------------------------------------------
# unmatched-screen triage  (GRADING.md §1 guard)
# --------------------------------------------------------------------------------------
def triage_extra_screens(unmatched_pred: list[int], preds: list[dict],
                         effects: pd.DataFrame, traceable: dict[str, float]) -> dict:
    """An extra screen is forgiven only if it is real: distinct effect rows that trace to a
    source file. Deterministic; anything unresolved is reported for adjudication, never
    silently forgiven."""
    out = {}
    for pi in unmatched_pred:
        key = _s(preds[pi].get("screen_key"))
        rows = effects[effects["screen_key"].astype(str) == key] if len(effects) else effects
        n = len(rows)
        if n == 0:
            out[key] = {"verdict": "fabricated", "reason": "no effect rows", "n_rows": 0}
            continue
        frac = traceable.get(key)
        if frac is None:
            out[key] = {"verdict": "unresolved", "reason": "traceability not computed", "n_rows": n}
        elif frac < 0.5:
            out[key] = {"verdict": "fabricated",
                        "reason": f"only {frac:.0%} of sampled values trace to a source file",
                        "n_rows": n}
        else:
            dup = _duplicate_of(key, preds, effects)
            out[key] = ({"verdict": "duplicate", "reason": f"effect rows near-copy of {dup}", "n_rows": n}
                        if dup else
                        {"verdict": "genuine", "reason": f"{frac:.0%} of sampled values trace to source",
                         "n_rows": n})
    return out


def _duplicate_of(key: str, preds: list[dict], effects: pd.DataFrame, *, tol: float = 0.98):
    if not len(effects):
        return None
    mine = effects[effects["screen_key"].astype(str) == key]
    if mine.empty:
        return None
    mset = set(zip(mine["target_name"].astype(str).str.lower(),
                   mine["effect_logfc"].astype(str)))
    for p in preds:
        other = _s(p.get("screen_key"))
        if other == key:
            continue
        o = effects[effects["screen_key"].astype(str) == other]
        if o.empty:
            continue
        oset = set(zip(o["target_name"].astype(str).str.lower(), o["effect_logfc"].astype(str)))
        inter = len(mset & oset)
        if inter and inter / max(len(mset), 1) >= tol:
            return other
    return None


# --------------------------------------------------------------------------------------
# field scoring
# --------------------------------------------------------------------------------------
def score_exact_field(field: str, cls: str, pred, truth, vocab: set | None) -> dict:
    """Judge-free classes. Identical at both grading levels."""
    p, t = _s(pred), _s(truth)
    if _is_empty(t):
        return {"verdict": "reference_empty", "score": None}
    if _is_empty(p):
        return {"verdict": "empty", "score": 0.0}

    oov = bool(vocab) and _norm_token(p) not in {_norm_token(v) for v in vocab}

    if cls == "exact_numeric":
        a, b = _num(p), _num(t)
        ok = (not math.isnan(a)) and (not math.isnan(b)) and abs(a - b) < 1e-9
    elif cls == "exact_ontology":
        cp, ct = _canon_curie(p), _canon_curie(t)
        ok = cp == ct or ct in CL_ANCESTORS.get(cp, set())
    elif cls == "exact_id":
        ok = (C.canon_doi(p) == C.canon_doi(t)) if "doi" in field else (_norm_token(p) == _norm_token(t))
    else:
        ok = _norm_token(p) == _norm_token(t)

    return {"verdict": "correct" if ok else "wrong", "score": 1.0 if ok else 0.0,
            "out_of_vocab": oov}


def score_map_field(field: str, pred, screen_key: str, effects: pd.DataFrame,
                    notes: dict, *, v3: bool = False) -> dict:
    """MAP fields declare a source column. What matters is whether the declaration RESOLVED
    into real values, not whether its text matches a reference string (GRADING.md §0c).

    v3 removes an asymmetry between arms. Both of these describe the same outcome — no
    per-target values for this screen, and the arm said why:

        declared a column, it resolved to nothing, reason given   -> was 0.0
        declared nothing at all, reason given                     -> was None (excluded)

    Charging the first and excusing the second penalises an arm for attempting the
    declaration step rather than for getting the screen wrong, and it fell entirely on the
    arms that implement declarations (12 field-instances on Curator, 0 on either generalist).
    Under v3 an explained non-resolution is excluded either way; an UNexplained one is 0.0
    either way.
    """
    col = {"effect_logfc": "effect_logfc", "effect_pvalue": "effect_pvalue",
           "effect_fdr": "effect_fdr", "target_name": "target_name"}[field]
    rows = effects[effects["screen_key"].astype(str) == str(screen_key)] if len(effects) else effects
    filled = 0 if rows.empty else int((~rows[col].map(_is_empty)).sum())
    declared = not _is_empty(pred)
    reason = (notes.get("screens", {}).get(str(screen_key), {}).get("unfilled", {}) or {}).get(field, "")

    if filled > 0:
        return {"verdict": "resolved", "score": 1.0, "n_values": filled, "declared": declared}
    if declared:
        if v3 and _s(reason):
            return {"verdict": "declared_but_empty_with_reason", "score": None, "n_values": 0,
                    "declared": True, "reason": _s(reason)}
        return {"verdict": "declared_but_empty", "score": 0.0, "n_values": 0, "declared": True}
    if _s(reason):
        return {"verdict": "absent_with_reason", "score": None, "n_values": 0, "declared": False,
                "reason": _s(reason)}
    return {"verdict": "absent_unexplained", "score": 0.0, "n_values": 0, "declared": False}


def score_derived_field(field: str, pred, truth, schema) -> dict:
    """Build correctness, kept OUT of the extraction denominators (GRADING.md §0a)."""
    p, t = _s(pred), _s(truth)
    if _is_empty(p):
        return {"verdict": "not_implemented"}
    if _is_empty(t):
        return {"verdict": "implemented_unverifiable"}
    ok = _norm_token(p) == _norm_token(t)
    if not ok and field == "screen_id":          # convention differs; only the hash suffix is a rule
        ok = bool(re.search(r"[0-9a-f]{12}$", _norm(p)))
    return {"verdict": "implemented" if ok else "implemented_wrong"}


# --------------------------------------------------------------------------------------
# vacuity  (GRADING.md §2 guard) — deterministic pass, run BEFORE the judge
# --------------------------------------------------------------------------------------
def _n_referents(values: list[str]) -> int:
    """How many distinct referents a list of reference values holds, merging values whose
    token Jaccard is >= VACUITY_SAME_REFERENT (single linkage)."""
    vals = [v for v in values if v]
    clusters: list[list[str]] = []
    for v in vals:
        for c in clusters:
            if any(_tok_overlap(v, w, v2=True) >= VACUITY_SAME_REFERENT for w in c):
                c.append(v)
                break
        else:
            clusters.append([v])
    return len(clusters)


def vacuous_fields(preds: list[dict], truths: list[dict], matches: list[dict],
                   desc_fields: list[str], *, v4: bool = False) -> set[tuple[str, str]]:
    """A descriptive value is vacuous when it is identical across screens that the reference
    distinguishes on that same field: it cannot be 'less specific but still informative' if it
    does not separate the study's own screens. Returns {(screen_key, field)}."""
    out = set()
    for f in desc_fields:
        groups: dict[str, list[int]] = {}
        for m in matches:
            v = _norm(preds[m["pred_i"]].get(f))
            if _is_empty(v):
                continue
            groups.setdefault(v, []).append(m["truth_i"])
        for _, tis in groups.items():
            if len(tis) < 2:
                continue
            truth_vals = {_norm(truths[ti].get(f)) for ti in tis}
            truth_vals.discard("")
            distinct = _n_referents(sorted(truth_vals)) if v4 else len(truth_vals)
            if distinct > 1:                     # reference separates them, prediction does not
                for m in matches:
                    if m["truth_i"] in tis:
                        out.add((_s(preds[m["pred_i"]].get("screen_key")), f))
    return out


# --------------------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------------------
#: verdict -> (exact_conformance score, info_recovery score). The ONLY row that differs.
VERDICT_SCORES = {
    "equivalent":     (1.0, 1.0),
    "overspecified":  (1.0, 1.0),
    "underspecified": (0.5, 1.0),
    "contradicted":   (0.0, 0.0),
    "unsupported":    (0.0, 0.0),
    "vacuous":        (0.0, 0.0),
    "empty":          (0.0, 0.0),
}

#: v3 partial credit for `underspecified`, by content recovered rather than a flat 0.5.
UNDERSPEC_FLOOR, UNDERSPEC_CEIL = 0.25, 0.75


def underspecified_score(pred, truth) -> float:
    """How much of the reference's content an `underspecified` value recovered, in
    [UNDERSPEC_FLOOR, UNDERSPEC_CEIL].

    `underspecified` means "strictly less information, nothing wrong" — a single bucket for
    a wide range. On one legut field it held, at 0.5 each:

        reference  anti-CD3/CD28 (ImmunoCult Human CD3/CD28 T cell Activator, 1.56 ul per 1e6 cells)
        arm A      anti-CD3/CD28 (ImmunoCult CD3/CD28 T-cell Activator) restimulation
        arm B      CD3/CD28 Activator

    Token RECALL against the reference (not Jaccard: an underspecified value is a subset by
    definition, so penalising its brevity twice would double-count the shortfall) separates
    those. Deterministic, arm-blind, and bounded away from both 0 and 1 because the judge
    has already established that the value is neither wrong nor complete.
    """
    tp, tt = _tokens(pred, v2=True), _tokens(truth, v2=True)
    if not tt:
        return (UNDERSPEC_FLOOR + UNDERSPEC_CEIL) / 2
    r = len(tp & tt) / len(tt)
    return round(UNDERSPEC_FLOOR + (UNDERSPEC_CEIL - UNDERSPEC_FLOOR) * min(max(r, 0.0), 1.0), 4)


def verdict_scores(verdict: str, pred=None, truth=None, *, v3: bool = False):
    """VERDICT_SCORES, with v3's graded `underspecified`."""
    if v3 and verdict == "underspecified":
        return (underspecified_score(pred, truth), 1.0)
    return VERDICT_SCORES.get(verdict, (None, None))


def aggregate(field_rows: list[dict]) -> dict:
    """field_rows: {field, cls, verdict, score_exact, score_info}. `score_* is None` means the
    field was not scorable (reference empty) and is excluded from the denominator."""
    def mean(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    exact_cls = {"exact_vocab", "exact_ontology", "exact_numeric", "exact_id"}
    exact_rows = [r for r in field_rows if r["cls"] in exact_cls]
    desc_rows = [r for r in field_rows if r["cls"] in ("desc_short", "desc_free")]
    map_rows = [r for r in field_rows if r["cls"] == "map"]
    scored = [r for r in field_rows if r["cls"] in exact_cls | {"desc_short", "desc_free", "map"}]

    from collections import Counter
    return {
        "exact_accuracy": mean(exact_rows, "score_exact"),
        "exact_n": len([r for r in exact_rows if r.get("score_exact") is not None]),
        "descriptive_exact_conformance": mean(desc_rows, "score_exact"),
        "descriptive_info_recovery": mean(desc_rows, "score_info"),
        "descriptive_n": len([r for r in desc_rows if r.get("score_exact") is not None]),
        "map_resolution": mean(map_rows, "score_exact"),
        "map_n": len([r for r in map_rows if r.get("score_exact") is not None]),
        "grade_exact_conformance": mean(scored, "score_exact"),
        "grade_info_recovery": mean(scored, "score_info"),
        "scored_n": len([r for r in scored if r.get("score_exact") is not None]),
        "verdicts": dict(Counter(r["verdict"] for r in desc_rows)),
        "out_of_vocab": sum(1 for r in field_rows if r.get("out_of_vocab")),
    }


#: Classes that carry a curated value and therefore enter the micro denominators.
SCORABLE_CLASSES = ("exact_vocab", "exact_ontology", "exact_numeric", "exact_id",
                    "desc_short", "desc_free", "map")


def micro_metrics(field_rows: list[dict], preds: list[dict], truths: list[dict],
                  row_align: dict, classes: dict) -> dict:
    """Field-level micro precision / recall / F1 over the WHOLE reference.

    `exact_accuracy` is a macro average over each arm's OWN matched screens, so the arms are
    graded on different subsets of the reference and an arm that matches fewer screens is
    measured on a smaller, different denominator. A recall gain can then read as an accuracy
    loss, which is not a property of the curation.

    Micro pools every field decision into one numerator and one denominator shared by all
    arms:

        TP  = credit earned on reference field-values (partial credit counts fractionally)
        FN  = reference field-values not delivered — wrong, blank, or in a screen never found
        FP  = field-values emitted beyond that credit, including every field of a
              screen that is not in the reference at all

    recall = TP / (reference field-values), precision = TP / (emitted field-values). A
    fabricated screen costs precision; a missed screen costs recall; neither can be improved
    by matching fewer screens.
    """
    #: A MAP field the reference holds for NO record is unscorable (evaluate_run.py excludes it
    #: from matched pairs as `reference_has_no_data`). It must be dropped here too, or a MISSED
    #: record is charged slots a MATCHED record is never graded on — inflating the denominator
    #: only for arms that miss records, which is the comparison this metric exists to make.
    unscorable_map = {f for f, c in classes.items() if c == "map"
                      and all(_is_empty(t.get(f, "")) for t in truths)}
    fields = [f for f, c in classes.items() if c in SCORABLE_CLASSES and f not in unscorable_map]
    map_fields = [f for f, c in classes.items() if c == "map" and f not in unscorable_map]

    #: Slots the arm was actually graded on, for the screens it matched. One scored row is
    #: one slot and earns at most 1.0, so this is the exact denominator of the credit above.
    graded = [r for r in field_rows
              if r.get("score_exact") is not None and r["cls"] in SCORABLE_CLASSES]
    tp = sum(r["score_exact"] for r in graded)
    matched_slots = len(graded)

    #: A MAP field is earnable by RESOLVING a source column, whether or not the reference
    #: carries text for it, so counting only non-empty reference values under-counts the
    #: denominator and let recall exceed 1.0 (observed: 1.032). An unmatched reference screen
    #: is therefore charged its non-empty scorable fields PLUS its map slots — the same slots
    #: it would have been graded on had the arm found it.
    def missed_slots(ti: int) -> int:
        t = truths[ti]
        return (sum(1 for f in fields if f not in map_fields and not _is_empty(t.get(f, "")))
                + len(map_fields))

    unmatched_truth_fields = sum(missed_slots(ti) for ti in row_align["unmatched_truth"])
    extra_pred_fields = sum(
        1 for pi in row_align["unmatched_pred"] for f in fields
        if not _is_empty(preds[pi].get(f, "")))

    #: Both denominators are built from the SAME slot accounting as the numerator, so
    #: 0 <= recall <= 1 and 0 <= precision <= 1 hold by construction.
    gt_total = matched_slots + unmatched_truth_fields
    emitted = matched_slots + extra_pred_fields

    rec = tp / gt_total if gt_total else None
    prec = tp / emitted if emitted else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else 0.0
    return {
        "micro_tp": round(tp, 4),
        "micro_reference_values": gt_total,
        "micro_emitted_values": emitted,
        "micro_recall": round(rec, 4) if rec is not None else None,
        "micro_precision": round(prec, 4) if prec is not None else None,
        "micro_f1": round(f1, 4),
        "micro_missed_screen_values": unmatched_truth_fields,
        "micro_extra_screen_values": extra_pred_fields,
    }


def screen_metrics(n_pred: int, n_truth: int, row_align: dict, tuple_align: dict,
                   triage: dict, *, v3: bool = False) -> dict:
    m = len(row_align["matches"])
    rec = m / n_truth if n_truth else None
    prec = m / n_pred if n_pred else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else 0.0

    forgiven = sum(1 for v in triage.values() if v["verdict"] == "genuine")
    penalised = len(row_align["unmatched_pred"]) - forgiven
    t_cov = len(tuple_align["covered_truth"]) / n_truth if n_truth else None
    #: v3: no forgiveness discount. Excusing an extra screen because its rows trace to a
    #: source is a credit only an over-emitting arm can collect — it forgave 9 of 11 extras
    #: for one generalist and 9 of 12 for the other, and 0 for an arm that emits no extras.
    #: The triage verdicts are still reported; they just stop moving the denominator.
    eff_pred = max(n_pred, 1) if v3 else max(n_pred - forgiven, 1)
    t_prec = min(len(tuple_align["covered_truth"]), eff_pred) / eff_pred if n_pred else None
    t_f1 = (2 * t_prec * t_cov / (t_prec + t_cov)) if (t_prec and t_cov) else 0.0

    return {
        "n_pred": n_pred, "n_truth": n_truth,
        "row_recall": round(rec, 4) if rec is not None else None,
        "row_precision": round(prec, 4) if prec is not None else None,
        "row_f1": round(f1, 4),
        "tuple_coverage": round(t_cov, 4) if t_cov is not None else None,
        "tuple_precision": round(t_prec, 4) if t_prec is not None else None,
        "tuple_f1": round(t_f1, 4),
        "extra_screens": len(row_align["unmatched_pred"]),
        "extra_forgiven": 0 if v3 else forgiven,
        "extra_forgivable": forgiven,            # reported, but not applied under v3
        "extra_penalised": len(row_align["unmatched_pred"]) if v3 else max(penalised, 0),
        "forgiveness": "off" if v3 else "on",
        "triage": triage,
    }
