"""Score runs against the benchmark reference (schema 0.2.0, 11 studies).

Entry point of the scorer in this folder (`score`, `evaluate_run`, `judge`, `trace`,
`export_curator`):

* `../config.yaml` (override with `--config`) maps each study to its inputs and to its
  reference, one TSV per study in `../groundtruth/per_study/`;
* a run directory written by `curator run` is exported to the flat contract of
  OUTPUT_FORMAT.md first; a directory that already holds `screens.csv` (any other system's
  output) is scored as it is;
* judge verdicts are memoised per (model, field, predicted, reference, paper) item
  (CURATOR_JUDGE_CACHE, default `../runs/judge_cache.jsonl`), so re-scoring the same value
  costs nothing and every run is judged identically.

The published numbers used `--scorer v4 --judge --judge-models claude-sonnet-5-5`.

    python score_run.py --run <run dir> --study schmidt --out <dir> --scorer v4 --judge --judge-models claude-sonnet-5-5
    python score_run.py --batch runs.tsv --workers 4 --scorer v4 --judge --judge-models claude-sonnet-5-5
                                                     # tsv: run_dir<TAB>study<TAB>out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as C            # noqa: E402
import evaluate_run as E      # noqa: E402
import export_curator as X    # noqa: E402
import judge as J             # noqa: E402

CONFIG = C.BENCH / "config.yaml"   # overridable with --config
#: Memo of judge verdicts, so re-scoring a value never pays twice.
CACHE = Path(os.environ.get("CURATOR_JUDGE_CACHE",
                            C.BENCH / "runs" / "judge_cache.jsonl")).expanduser()
_lock = threading.Lock()
_cache: dict | None = None


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                try:
                    r = json.loads(line)
                    _cache[r["k"]] = r["v"]
                except Exception:                                   # noqa: BLE001
                    pass
    return _cache


def _key(model, item, methods, rubric_version="v1") -> str:
    h = hashlib.sha1()
    parts = [model, item["field"], str(item["predicted"]), str(item["truth"]),
             hashlib.sha1(methods.encode()).hexdigest()]
    if rubric_version != "v1":            # v1 keys unchanged so the v1 cache stays valid
        parts.append(f"rubric:{rubric_version}")
    h.update(json.dumps(parts).encode())
    return h.hexdigest()


_orig_judge = J.judge_screen


def cached_judge(items, methods, *, model="gpt-5", seed=0, max_output_tokens=8000,
                 rubric_version="v1", definitions=None):
    cache = _load_cache()
    out, todo = {}, []
    for it in items:
        k = _key(model, it, methods, rubric_version)
        if k in cache:
            out[it["field"]] = cache[k]
        else:
            todo.append((k, it))
    if todo:
        got = _orig_judge([it for _, it in todo], methods, model=model, seed=seed,
                          max_output_tokens=max_output_tokens,
                          rubric_version=rubric_version, definitions=definitions)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with _lock, CACHE.open("a") as fh:
            for k, it in todo:
                v = got.get(it["field"], {"verdict": "judge_error", "note": ""})
                out[it["field"]] = v
                if v.get("verdict") != "judge_error":
                    cache[k] = v
                    fh.write(json.dumps({"k": k, "v": v}) + "\n")
    return out


J.judge_screen = cached_judge
E.J.judge_screen = cached_judge


def score_one(run_dir: str, study: str, out: str, use_judge: bool, scorer: str = "v1",
              judge_model: str | None = None, config: str | None = None,
              dataless_fix: bool = False, judge_models: list | None = None) -> dict:
    cfg = C.load_config(Path(config) if config else CONFIG)
    out_p = Path(out)
    if not Path(run_dir).is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    if study not in cfg["studies"]:
        raise KeyError(f"unknown study {study!r} (choose from: {', '.join(cfg['studies'])})")
    if (Path(run_dir) / "screens.csv").exists() and not (Path(run_dir) / "run.json").exists():
        # already the flat contract (a general-purpose arm's out/): score it as is
        exp_dir, info = Path(run_dir), {"flat": True}
    else:
        exp_dir = out_p / "export"
        info = X.export_run(Path(run_dir), exp_dir,
                            dataless_effect_text=(scorer in ("v2", "v3", "v4") or dataless_fix))
    rep = E.evaluate(exp_dir, study, cfg, use_judge=use_judge, scorer=scorer,
                     judge_model=judge_model, judge_models=judge_models)
    run_json = Path(run_dir) / "run.json"
    meta = json.loads(run_json.read_text()) if run_json.exists() else {}
    rep["export"] = {k: v for k, v in info.items() if k != "warnings"}
    rep["usage"] = meta.get("usage") or (meta.get("result") or {}).get("usage")
    rep["run_dir"] = str(run_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "score.json").write_text(json.dumps(rep, indent=1, default=str))
    s = rep.get("summary", {})
    mi = rep.get("micro", {})
    return {"run": run_dir, "study": study, "n_pred": rep.get("screens", {}).get("n_pred"),
            "tuple_f1": rep.get("screens", {}).get("tuple_f1"),
            "micro_f1": mi.get("micro_f1"), "micro_precision": mi.get("micro_precision"),
            "micro_recall": mi.get("micro_recall"),
            "exact_accuracy": s.get("exact_accuracy"),
            "grade_info_recovery": s.get("grade_info_recovery")}


def _star(a):
    try:
        return score_one(*a)
    except Exception as exc:                                        # noqa: BLE001
        return {"run": a[0], "study": a[1], "error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--study")
    ap.add_argument("--out")
    ap.add_argument("--batch")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--scorer", default="v1", choices=["v1", "v2", "v3", "v4"])
    ap.add_argument("--judge-models", default=None,
                    help="comma-separated dual judge, e.g. gpt-5.2,claude-sonnet-5-5")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dataless-fix", action="store_true",
                    help="Export effect_control_definition / effect_statistical_test from "
                         "the curated block for screens with no effect rows (isolates that "
                         "one exporter fix from the rest of scorer v2).")
    a = ap.parse_args()
    jm = [m.strip() for m in a.judge_models.split(",")] if a.judge_models else None
    if a.batch:
        jobs = []
        for line in Path(a.batch).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                rd, st, out = line.split("\t")[:3]
                jobs.append((rd, st, out, a.judge, a.scorer, a.judge_model, a.config,
                             a.dataless_fix, jm))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for r in pool.map(_star, jobs):
                print(json.dumps(r), flush=True)
        return 0
    print(json.dumps(score_one(a.run, a.study, a.out, a.judge, a.scorer, a.judge_model,
                               a.config, a.dataless_fix, jm), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def score_meta(out_dir: str, study: str, use_judge: bool) -> dict:
    """Score a metadata-only output (screens.csv, no effects): the map class is dropped,
    because a metadata extractor declares no effect columns by design."""
    import score as S
    cfg = C.load_config(CONFIG)
    rep = E.evaluate(Path(out_dir), study, cfg, use_judge=use_judge)
    if "field_rows" not in rep:
        return rep
    rows = [r for r in rep["field_rows"] if r["cls"] != "map"]
    rep["summary_meta"] = S.aggregate(rows)
    rep["field_rows"] = rows
    return rep
