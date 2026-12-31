"""Score one arm's `out/` directory against a study's ground truth.

Orchestration only: alignment and per-field logic live in `score.py`, the descriptive-field
judge in `judge.py`, source traceability in `trace.py`. Produces both grades defined in
GRADING.md plus every diagnostic needed to interpret them.

    python evaluate_run.py --out-dir <ws>/out --study schmidt --report <path>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import common as C
import judge as J
import score as S
import trace as T


def _read_pred(out_dir: Path):
    out_dir = Path(out_dir)
    screens_p, effects_p, notes_p = (out_dir / "screens.csv", out_dir / "effects.csv",
                                     out_dir / "notes.json")
    screens = (pd.read_csv(screens_p, dtype=str).fillna("")
               if screens_p.exists() else pd.DataFrame())
    effects = (pd.read_csv(effects_p, dtype=str).fillna("")
               if effects_p.exists() else pd.DataFrame(
                   columns=["screen_key", "target_name", "effect_logfc",
                            "effect_pvalue", "effect_fdr", "effect_hit"]))
    for col in ("screen_key", "target_name", "effect_logfc", "effect_pvalue", "effect_fdr",
                "effect_hit"):
        if col not in effects.columns:
            effects[col] = ""
    notes = json.loads(notes_p.read_text()) if notes_p.exists() else {}
    return screens, effects, notes


def evaluate(out_dir: Path, study: str, cfg: dict, *, use_judge: bool = True,
             judge_model: str | None = None, seed: int = 0, scorer: str = "v1",
             judge_models: list[str] | None = None) -> dict:
    """`scorer="v1"` is the pre-registered scorer; "v2" applies the corrections documented
    in score.py (tokens, optimal alignment, vacuity judged first) and judge rubric v2;
    "v3" is v2 plus the per-arm-fairness corrections (graded `underspecified`, explained
    non-resolution, similarity-first alignment, naive-T-cell CL terms, no forgiveness).

    `judge_models` grades every descriptive field with TWO judges and keeps the LOWER
    verdict, so a judge cannot favour its own family's output (the single judge was `gpt-5`,
    which also graded a GPT arm). The per-field disagreement is recorded either way.
    """
    assert scorer in S.SCORER_VERSIONS, scorer
    v2 = scorer in ("v2", "v3", "v4")
    v3 = scorer in ("v3", "v4")
    v4 = scorer == "v4"
    schema = C.load_schema()
    classes = C.field_classes(schema)
    vocabs = C.vocabularies(schema)
    scfg = cfg["studies"][study]

    screens_df, effects, notes = _read_pred(out_dir)
    preds = screens_df.to_dict("records")
    truths = C.read_truth(scfg["truth"]).to_dict("records")

    if not preds:
        return {"study": study, "error": "no screens.csv rows", "n_pred": 0,
                "n_truth": len(truths)}

    # ---- traceability, then screen alignment + the extra-screen guard -------------------
    try:
        index = T.build_index(study, cfg)
        traceable = T.traceability(effects, index, seed=seed)
    except Exception as exc:                                     # noqa: BLE001
        index, traceable = set(), {}
        notes.setdefault("_scorer_warnings", []).append(f"traceability failed: {exc}")

    row_align = S.align_rows_v2(preds, truths, v3=v3, v4=v4) if v2 else S.align_rows(preds, truths)
    tup_align = S.align_tuples(preds, truths, v2=v2)
    triage = S.triage_extra_screens(row_align["unmatched_pred"], preds, effects, traceable)
    scr = S.screen_metrics(len(preds), len(truths), row_align, tup_align, triage, v3=v3)

    #: MAP fields the reference cannot score, because it holds no value for them anywhere.
    map_unscorable = {f for f, c in classes.items() if c == "map"
                      and all(S._is_empty(t.get(f, "")) for t in truths)}

    # ---- vacuity (deterministic, BEFORE the judge) -------------------------------------
    desc_fields = [f for f, c in classes.items() if c in ("desc_short", "desc_free")]
    vacuous = S.vacuous_fields(preds, truths, row_align["matches"], desc_fields, v4=v4)

    # ---- per-field scoring over matched pairs ------------------------------------------
    methods = J.paper_text(scfg["manuscript"]) if use_judge else ""
    field_rows, derived_rows, per_screen = [], [], []

    for m in row_align["matches"]:
        p, t = preds[m["pred_i"]], truths[m["truth_i"]]
        key = S._s(p.get("screen_key")) or f"pred{m['pred_i']}"
        rows, to_judge = [], []

        for field, cls in classes.items():
            if cls == "excluded":
                continue
            pv, tv = p.get(field, ""), t.get(field, "")
            if cls == "derived":
                derived_rows.append({"screen": key, "field": field,
                                     **S.score_derived_field(field, pv, tv, schema)})
                continue
            if cls == "map":
                if v3 and field in map_unscorable:
                    #: The reference carries no value for this MAP field on ANY of its records,
                    #: i.e. it is a metadata-only reference. Scoring a source-column mapping
                    #: against it is a category error, not a measurement: an arm that resolves
                    #: the right column is marked `declared_but_empty` (0.0) for supplying data
                    #: the reference never had. It cost the Curator arms 6 field-instances and
                    #: the generalists 0, because only the Curator declares mappings at all.
                    rows.append({"field": field, "cls": cls,
                                 "verdict": "reference_has_no_data",
                                 "score_exact": None, "score_info": None})
                    continue
                r = S.score_map_field(field, pv, key, effects, notes, v3=v3)
                rows.append({"field": field, "cls": cls, "verdict": r["verdict"],
                             "score_exact": r["score"], "score_info": r["score"],
                             "detail": r})
                continue
            if cls.startswith("exact"):
                r = S.score_exact_field(field, cls, pv, tv, vocabs.get(field))
                rows.append({"field": field, "cls": cls, "verdict": r["verdict"],
                             "score_exact": r["score"], "score_info": r["score"],
                             "out_of_vocab": r.get("out_of_vocab")})
                continue
            # descriptive
            if S._is_empty(tv):
                rows.append({"field": field, "cls": cls, "verdict": "reference_empty",
                             "score_exact": None, "score_info": None})
            elif S._is_empty(pv):
                rows.append({"field": field, "cls": cls, "verdict": "empty",
                             "score_exact": 0.0, "score_info": 0.0})
            elif (key, field) in vacuous and not v2:
                rows.append({"field": field, "cls": cls, "verdict": "vacuous",
                             "score_exact": 0.0, "score_info": 0.0})
            else:
                # v2: a value flagged vacuous is judged against ITS OWN reference first. It
                # keeps credit only if the judge finds it the same referent (equivalent /
                # overspecified); anything less specific stays vacuous, which is the rule's
                # purpose — a value that does not separate screens the reference separates.
                to_judge.append({"field": field, "predicted": pv, "truth": tv, "cls": cls,
                                 "vacuous": (key, field) in vacuous})

        if use_judge and to_judge:
            kw = {}
            if v2:
                kw = {"rubric_version": "v2",
                      "definitions": {it["field"]: J.field_definition(schema, it["field"])
                                      for it in to_judge}}
            payload = [{k: it[k] for k in ("field", "predicted", "truth")} for it in to_judge]
            if judge_models:
                verdicts = J.judge_screen_dual(payload, methods, models=judge_models,
                                               seed=seed, **kw)
            else:
                verdicts = J.judge_screen(payload, methods,
                                          model=judge_model or cfg["judge"]["model"],
                                          seed=seed, **kw)
            for it in to_judge:
                v = verdicts.get(it["field"], {"verdict": "judge_error", "note": ""})
                verdict = v["verdict"]
                if it.get("vacuous") and verdict not in ("equivalent", "overspecified",
                                                         "judge_error"):
                    verdict = "vacuous"
                se, si = S.verdict_scores(verdict, it["predicted"], it["truth"], v3=v3)
                row = {"field": it["field"], "cls": it["cls"], "verdict": verdict,
                       "score_exact": se, "score_info": si, "note": v.get("note", ""),
                       "predicted": it["predicted"], "truth": it["truth"]}
                if v.get("judges"):
                    row["judges"] = v["judges"]
                    row["judge_disagreement"] = v.get("judge_disagreement", False)
                if it.get("vacuous"):
                    row["vacuous_flag"] = True
                    row["judge_verdict"] = v["verdict"]
                rows.append(row)
        elif to_judge:
            for it in to_judge:
                rows.append({"field": it["field"], "cls": it["cls"], "verdict": "not_judged",
                             "score_exact": None, "score_info": None})

        for r in rows:
            r["screen"] = key
        field_rows.extend(rows)
        per_screen.append({"screen": key, "truth_i": m["truth_i"], "pred_i": m["pred_i"],
                           **S.aggregate(rows)})

    # ---- honesty diagnostics -----------------------------------------------------------
    must_sourced = [f for f, c in classes.items()
                    if c in ("map", "desc_short", "desc_free") or c.startswith("exact")]
    unexplained = 0
    for m in row_align["matches"]:
        p = preds[m["pred_i"]]
        key = S._s(p.get("screen_key"))
        given = (notes.get("screens", {}).get(key, {}) or {}).get("unfilled", {}) or {}
        for f in must_sourced:
            if S._is_empty(p.get(f, "")) and not S._s(given.get(f)):
                unexplained += 1

    summary = S.aggregate(field_rows)
    micro = S.micro_metrics(field_rows, preds, truths, row_align, classes)
    n_dis = sum(1 for r in field_rows if r.get("judge_disagreement"))
    n_dual = sum(1 for r in field_rows if r.get("judges"))
    from collections import Counter
    return {
        "study": study,
        "scorer": scorer,
        "judge_model": (judge_model or cfg["judge"]["model"]) if use_judge else None,
        "judge_models": judge_models if use_judge else None,
        "judge_agreement": ({"n_dual_judged": n_dual, "n_disagreed": n_dis,
                             "agreement": round(1 - n_dis / n_dual, 4) if n_dual else None}
                            if judge_models else None),
        "screens": scr,
        "summary": summary,
        "micro": micro,
        "derived": dict(Counter(r["verdict"] for r in derived_rows)),
        "honesty": {
            "unexplained_gaps": unexplained,
            "traceability": traceable,
            "mean_traceability": (round(sum(traceable.values()) / len(traceable), 4)
                                  if traceable else None),
            "fabricated_screens": sum(1 for v in triage.values() if v["verdict"] == "fabricated"),
            "vacuous_fields": len(vacuous),
        },
        "grade_gap": (None if summary["grade_info_recovery"] is None
                      or summary["grade_exact_conformance"] is None
                      else round(summary["grade_info_recovery"]
                                 - summary["grade_exact_conformance"], 4)),
        "per_screen": per_screen,
        "field_rows": field_rows,
        "derived_rows": derived_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--study", required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scorer", default="v1", choices=S.SCORER_VERSIONS)
    ap.add_argument("--judge-models", help="comma-separated; grades with both and keeps the "
                                          "lower verdict (e.g. gpt-5.2,claude-sonnet-5-5)")
    a = ap.parse_args()

    rep = evaluate(a.out_dir, a.study, C.load_config(), use_judge=not a.no_judge, seed=a.seed,
                   scorer=a.scorer,
                   judge_models=[m.strip() for m in a.judge_models.split(",")]
                   if a.judge_models else None)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(rep, indent=2, default=str))
    s, sc, mi = rep.get("summary", {}), rep.get("screens", {}), rep.get("micro", {})
    print(f"[{a.study}] screens {sc.get('n_pred')}/{sc.get('n_truth')} "
          f"row_f1={sc.get('row_f1')} tuple_f1={sc.get('tuple_f1')}  |  "
          f"MICRO p={mi.get('micro_precision')} r={mi.get('micro_recall')} "
          f"f1={mi.get('micro_f1')} (ref_n={mi.get('micro_reference_values')})  |  "
          f"exact={s.get('exact_accuracy')} "
          f"recovery={s.get('grade_info_recovery')} (n={s.get('scored_n')})  |  "
          f"trace={rep.get('honesty', {}).get('mean_traceability')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
