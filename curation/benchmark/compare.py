#!/usr/bin/env python3
"""Benchmark statistics: the published comparison, and your own run beside it.

    python benchmark/compare.py                      # regenerate the published tables (no API calls)
    python benchmark/compare.py --run-tag paper      # add the runs in benchmark/runs/paper/
    python benchmark/compare.py --run-tag paper --out my_comparison.md

Published arms. `published/figure2_per_study.json` holds, for each of the three arms of the
paper's comparison and each study, the sufficient statistics the tables are computed from:
true-positive / reference / emitted value counts, the per-field exact and descriptive scores,
and the cost. Everything below is recomputed from those, never typed in.

Your run. `--run-tag T` reads `runs/T/scores/<study>/score.json` (written by `scoring/score_run.py`,
which `run_benchmark.sh` calls) and the cost in `runs/T/<study>/run.json`.

Inference frame. The resampling unit is the STUDY: the studies are a sample of the published
screen literature, so every interval is a cluster bootstrap over studies (10,000 resamples,
percentile method), recomputing each pooled metric from the resampled studies' own counts rather
than averaging per-study values. Paired tests are the exact Wilcoxon signed-rank test over the
per-study values, one-sided for the pre-specified direction "Curator better" (cost: "Curator
cheaper") and two-sided between the two baselines; Holm adjustment is over all rows of Table 2.

What the intervals do NOT cover: run-to-run variance of the agents. Each published arm is ONE
run per study, and a single study moves by up to 0.2 in F1 between runs of the same
configuration, so pooled differences below roughly 0.03 should not be read as real without
repeats. Compare your own run with the published one in that light.
"""
from __future__ import annotations

import argparse
import json
import random
from itertools import product
from pathlib import Path

BENCH = Path(__file__).resolve().parent
PUBLISHED = BENCH / "published" / "figure2_per_study.json"
#: The ten studies of the published comparison. Goodman is in the reference and can be run, but
#: is excluded from the published tables (its three proliferation sorts are deposited twice under
#: different names and it publishes no per-target table, so duplicate records cannot be detected
#: from the data); including it gives a Curator F1 of 0.867.
STUDIES = ["belk", "blaeschke", "carnevale", "freimer", "garcia",
           "henriksson", "legut", "roth", "schmidt", "shifrut"]
EXACT = {"exact_vocab", "exact_ontology", "exact_numeric", "exact_id"}
DESC = {"desc_short", "desc_free"}
NB = 10000
METRICS = [("F1", "Micro-averaged F1", 3), ("precision", "Micro-averaged precision", 3),
           ("recall", "Micro-averaged recall", 3), ("exact", "Exact field accuracy", 3),
           ("dconf", "Descriptive field conformance", 3),
           ("drec", "Descriptive field information recovery", 3),
           ("cost", "Cost per study (USD)", 2)]
PER_STUDY_KEY = {"F1": "f1", "precision": "p", "recall": "r", "exact": "exact",
                 "dconf": "dconf", "drec": "drec", "cost": "cost"}


def _stats(tp, ref, emit, ex, dc, dr, cost, f1, p, r) -> dict:
    return {"tp": tp, "ref": ref, "emit": emit, "ex": ex, "dc": dc, "dr": dr, "cost": cost,
            "f1": f1, "p": p, "r": r,
            "exact": (sum(ex) / len(ex)) if ex else None,
            "dconf": (sum(dc) / len(dc)) if dc else None,
            "drec": (sum(dr) / len(dr)) if dr else None}


def load_published(cost_mode: str = "matched_cache") -> dict:
    """arm -> (label, {study: stats}).

    cost_mode selects the cost basis of the baselines. matched_cache is the default:
    it is the only basis on which all three arms are priced alike, and it is the condition
    baselines/run_baselines.py now runs.
      billed         what the published runs were charged.
      nocache        every input token of the published runs priced at the uncached rate;
                     the basis used in the paper, because the baselines' cache-disable leaked.
      matched_cache  measured rerun of both baselines with prompt caching enabled
                     (2026-12-24), so all three arms are priced under the same caching
                     regime. Only the ten benchmark studies were rerun. Per-study costs,
                     token counts and that rerun's own scores: published/matched_cache_rerun.json
    """
    data = json.loads(PUBLISHED.read_text())
    labels = {"curator_v16": "Curator v16", "claude_opus_4_8": "Claude Opus 4.8",
              "gpt_5_5": "GPT-5.5"}
    out = {}
    for arm, rec in data["arms"].items():
        per = {}
        for s, d in rec["studies"].items():
            per[s] = _stats(d["tp"], d["ref"], d["emit"], d["exact_scores"],
                            d["descriptive_conformance_scores"],
                            d["descriptive_recovery_scores"], d["cost_usd"].get(cost_mode),
                            d["f1"], d["precision"], d["recall"])
        out[arm] = (labels[arm], per)
    return out


def load_run(tag: str, runs_root: Path) -> dict:
    """{study: stats} for the studies of a run tag that have been scored."""
    per = {}
    for s in STUDIES + ["goodman"]:
        f = runs_root / tag / "scores" / s / "score.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        if "micro" not in d:
            continue
        m = d["micro"]
        ex = [r["score_exact"] for r in d["field_rows"]
              if r.get("score_exact") is not None and r["cls"] in EXACT]
        dc = [r["score_exact"] for r in d["field_rows"]
              if r.get("score_exact") is not None and r["cls"] in DESC]
        dr = [r["score_info"] for r in d["field_rows"]
              if r.get("score_info") is not None and r["cls"] in DESC]
        rj = runs_root / tag / s / "run.json"
        cost = ((json.loads(rj.read_text()).get("usage") or {}).get("usd") or 0.0) if rj.exists() else 0.0
        per[s] = _stats(m["micro_tp"], m["micro_reference_values"], m["micro_emitted_values"],
                        ex, dc, dr, cost, m["micro_f1"], m["micro_precision"], m["micro_recall"])
    return per


def pooled(st: dict, sel: list[str]) -> dict:
    tp = sum(st[s]["tp"] for s in sel)
    ref = sum(st[s]["ref"] for s in sel)
    emit = sum(st[s]["emit"] for s in sel)
    P, Rc = tp / emit, tp / ref
    ex = [v for s in sel for v in st[s]["ex"]]
    dc = [v for s in sel for v in st[s]["dc"]]
    dr = [v for s in sel for v in st[s]["dr"]]
    return {"F1": 2 * P * Rc / (P + Rc), "precision": P, "recall": Rc,
            "exact": sum(ex) / len(ex),
            "dconf": (sum(dc) / len(dc)) if dc else float("nan"),
            "drec": (sum(dr) / len(dr)) if dr else float("nan"),
            "cost": sum(st[s]["cost"] for s in sel) / len(sel)}


def boot(studies: list[str], fn, seed: int = 0) -> dict[str, tuple]:
    """fn(selection) -> {metric: value}; returns {metric: (lo, hi)}, 95% percentile interval."""
    random.seed(seed)
    draws: dict[str, list] = {}
    for _ in range(NB):
        sel = [random.choice(studies) for _ in studies]
        for k, v in fn(sel).items():
            draws.setdefault(k, []).append(v)
    out = {}
    for k, vs in draws.items():
        vs.sort()
        out[k] = (vs[int(0.025 * len(vs))], vs[int(0.975 * len(vs)) - 1])
    return out


def wilcoxon(d: list[float], alternative: str = "greater") -> float | None:
    """Exact signed-rank p. 'greater' = median difference > 0."""
    d = [x for x in d if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return None
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    w = sum(r for r, x in zip(ranks, d) if x > 0)
    tot = cnt_ge = cnt_le = 0
    for signs in product((0, 1), repeat=n):
        s = sum(r for r, b in zip(ranks, signs) if b)
        tot += 1
        cnt_ge += s >= w - 1e-9
        cnt_le += s <= w + 1e-9
    if alternative == "greater":
        return cnt_ge / tot
    if alternative == "less":
        return cnt_le / tot
    return min(1.0, 2 * min(cnt_ge, cnt_le) / tot)


def holm(ps: list[float]) -> list[float]:
    m = len(ps)
    idx = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    prev = 0.0
    for rank, i in enumerate(idx):
        v = min(1.0, (m - rank) * ps[i])
        prev = max(prev, v)
        out[i] = prev
    return out


def published_tables(pub: dict, cost_mode: str = "matched_cache") -> list[str]:
    arms = ["curator_v16", "claude_opus_4_8", "gpt_5_5"]
    S = {a: pub[a][1] for a in arms}
    names = {a: pub[a][0] for a in arms}
    pt = {a: pooled(S[a], STUDIES) for a in arms}
    ci = {a: boot(STUDIES, lambda sel, a=a: pooled(S[a], sel)) for a in arms}
    L: list[str] = []
    W = L.append
    basis = {"billed": "provider-reported billed token cost of the published runs.",
             "nocache": "every input token of the published runs priced at the uncached rate;"
                        " the baselines' cache-disable leaked 42-60%, so this is the paper's basis.",
             "matched_cache": "both baselines rerun 2026-12-24 with prompt caching enabled, so"
                              " every arm is priced under the same caching regime; scores stay"
                              " those of the published runs."}[cost_mode]
    W(f"*Baseline cost basis: `{cost_mode}` ({basis})"
      " Opus measured cache_read = 0 in the published runs, so its billed equals its no-cache price.*\n")
    W("## Table 1. Performance, 10 studies, with 95% confidence intervals\n")
    W("| Metric | " + " | ".join(names[a] for a in arms) + " |")
    W("|---|" + "---|" * len(arms))
    for key, label, dp in METRICS:
        cells = [f"{pt[a][key]:.{dp}f} ({ci[a][key][0]:.{dp}f}–{ci[a][key][1]:.{dp}f})" for a in arms]
        W(f"| {label} | " + " | ".join(cells) + " |")
    W("")
    W("## Table 2. Differences between arms, with 95% CI and significance\n")
    pairs = [("curator_v16", "claude_opus_4_8", "greater"), ("curator_v16", "gpt_5_5", "greater"),
             ("claude_opus_4_8", "gpt_5_5", "two-sided")]
    rows = []
    for key, label, dp in METRICS:
        per = {a: [S[a][s][PER_STUDY_KEY[key]] for s in STUDIES] for a in arms}
        for x, y, alt in pairs:
            dx = [per[x][i] - per[y][i] for i in range(len(STUDIES))]
            random.seed(1)
            draws = []
            for _ in range(NB):
                sel = [random.choice(STUDIES) for _ in STUDIES]
                draws.append(pooled(S[x], sel)[key] - pooled(S[y], sel)[key])
            draws.sort()
            # for cost the pre-specified direction is "Curator cheaper", i.e. difference < 0
            a_ = "less" if (key == "cost" and alt == "greater") else alt
            rows.append({"metric": label, "x": names[x], "y": names[y], "dp": dp,
                         "diff": pt[x][key] - pt[y][key], "lo": draws[int(0.025 * NB)],
                         "hi": draws[int(0.975 * NB) - 1], "p": wilcoxon(dx, a_), "alt": a_,
                         "wins": (sum(1 for v in dx if v < 0) if a_ == "less"
                                  else sum(1 for v in dx if v > 0))})
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["q"] = q
    W("| Metric | Comparison | Difference (95% CI) | Studies favouring first arm | p (exact Wilcoxon) | p Holm-adjusted |")
    W("|---|---|---|---|---|---|")
    for r in rows:
        dp = r["dp"]
        W(f"| {r['metric']} | {r['x']} − {r['y']} | {r['diff']:+.{dp}f} "
          f"({r['lo']:+.{dp}f} – {r['hi']:+.{dp}f}) | {r['wins']}/10 "
          f"{'cheaper' if r['alt'] == 'less' else ''} | {r['p']:.4f} | {r['q']:.4f} |")
    W("")
    W("## Table 3. Per-study micro-averaged F1\n")
    W("| Study | " + " | ".join(names[a] for a in arms) + " |")
    W("|---|" + "---|" * len(arms))
    for s in STUDIES:
        W(f"| {s} | " + " | ".join(f"{S[a][s]['f1']:.3f}" for a in arms) + " |")
    W("")
    return L


def run_tables(tag: str, mine: dict, pub: dict) -> list[str]:
    ref = pub["curator_v16"][1]
    have = [s for s in STUDIES if s in mine]
    missing = [s for s in STUDIES if s not in mine]
    L: list[str] = []
    W = L.append
    W(f"## Your run `{tag}` beside the published Curator v16\n")
    if missing:
        W(f"*{len(have)} of {len(STUDIES)} studies scored; missing: {', '.join(missing)}. Both "
          f"columns below are pooled over the {len(have)} scored studies only.*\n")
    if not have:
        return L
    pm, pp = pooled(mine, have), pooled(ref, have)
    cm = boot(have, lambda sel: pooled(mine, sel))
    cp = boot(have, lambda sel: pooled(ref, sel))
    random.seed(1)
    dd: dict[str, list] = {}
    for _ in range(NB):
        sel = [random.choice(have) for _ in have]
        a, b = pooled(mine, sel), pooled(ref, sel)
        for k in a:
            dd.setdefault(k, []).append(a[k] - b[k])
    W(f"| Metric | This run (95% CI) | Published Curator v16 (95% CI) | Difference (95% CI) | Studies where this run is higher |")
    W("|---|---|---|---|---|")
    for key, label, dp in METRICS:
        vs = sorted(dd[key])
        lo, hi = vs[int(0.025 * len(vs))], vs[int(0.975 * len(vs)) - 1]
        k = PER_STUDY_KEY[key]
        higher = sum(1 for s in have if mine[s][k] is not None and ref[s][k] is not None
                     and mine[s][k] > ref[s][k] + 1e-12)
        W(f"| {label} | {pm[key]:.{dp}f} ({cm[key][0]:.{dp}f}–{cm[key][1]:.{dp}f}) | "
          f"{pp[key]:.{dp}f} ({cp[key][0]:.{dp}f}–{cp[key][1]:.{dp}f}) | "
          f"{pm[key] - pp[key]:+.{dp}f} ({lo:+.{dp}f} – {hi:+.{dp}f}) | {higher}/{len(have)} |")
    W("")
    W("| Study | records emitted / reference | F1, this run | F1, published | difference | precision | recall | cost (USD) |")
    W("|---|---|---|---|---|---|---|---|")
    for s in have:
        m, r = mine[s], ref[s]
        W(f"| {s} | {m['emit']} / {m['ref']} values | {m['f1']:.3f} | {r['f1']:.3f} | "
          f"{m['f1'] - r['f1']:+.3f} | {m['p']:.3f} | {m['r']:.3f} | {m['cost']:.2f} |")
    if "goodman" in mine:
        g = mine["goodman"]
        W(f"| goodman (not in the pooled tables) | {g['emit']} / {g['ref']} values | {g['f1']:.3f} | "
          f"{pub['curator_v16'][1]['goodman']['f1']:.3f} | "
          f"{g['f1'] - pub['curator_v16'][1]['goodman']['f1']:+.3f} | {g['p']:.3f} | {g['r']:.3f} | {g['cost']:.2f} |")
    W("")
    W("Each arm is one run per study. A single study's F1 moves by up to 0.2 between runs of the "
      "same configuration, so read a pooled difference below about 0.03 as run-to-run noise.")
    W("")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-tag", help="also report benchmark/runs/<tag>/ beside the published Curator arm")
    ap.add_argument("--runs-root", type=Path, default=BENCH / "runs")
    ap.add_argument("--cost", choices=["matched_cache", "billed", "nocache"],
                    default="matched_cache",
                    help="cost basis of the baselines (default matched_cache, every arm priced"
                         " with caching enabled; billed is what the published runs were charged;"
                         " nocache is the basis used in the paper)")
    ap.add_argument("--out", type=Path, help="also write the tables to this Markdown file")
    a = ap.parse_args()
    pub = load_published(a.cost)
    lines = published_tables(pub, a.cost)
    if a.run_tag:
        lines += run_tables(a.run_tag, load_run(a.run_tag, a.runs_root), pub)
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
