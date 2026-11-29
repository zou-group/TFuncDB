#!/usr/bin/env python3
"""Combine the per-repeat study tables (results/rep{r}/study_metrics.csv) of the five-run benchmark.

Outputs (results/summary/):
  runs.csv     one row per cell x arm x repeat: study-equal mean over that repeat's studies.
  summary.csv  one row per cell x arm: mean and s.d. (ddof 1) of the study-equal mean over the repeats, min, max,
               the repeat-0 value and the number of repeats.  This is the run-to-run variation.
  paired.csv   FuncMap - baseline per cell.  Inference unit = study.  For every study the paired difference is
               averaged over the repeats in which both arms have a value; the study-level means are then tested
               with a two-sided sign-flip permutation test (20,000 draws; one random stream per figure family) and a percentile study bootstrap
               (20,000 draws); Benjamini-Hochberg q values (q_bh) are computed within each figure family over all
               cells and baselines, as in the Figure 4 / Figure 5 scorers.  `significant` uses q_bh, never the raw
               p (p_raw): diff > 0, interval above zero, q_bh < 0.05.  Also: in how many repeats FuncMap's study-equal mean is ahead, and the s.d. over
               repeats of the per-repeat mean paired difference.

    summarize_repeats.py [--repeats 0,1,2,3,4] [--out DIR]
A cell = (figure, rung, setting, metric, direction).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

CAMP = Path(__file__).resolve().parent          # this folder: results/rep{r}/study_metrics.csv
CELL = ["figure", "rung", "setting", "metric", "direction"]
FUNCMAP = "FuncMap"
NDRAW = 20_000


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.any():
        order = np.argsort(p[ok]); ranked = p[ok][order] * ok.sum() / np.arange(1, ok.sum() + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(ok.sum()); out[order] = np.minimum(ranked, 1.0); q[ok] = out
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", default="0,1,2,3,4")
    ap.add_argument("--out", type=Path, default=CAMP / "results/summary")
    a = ap.parse_args()
    repeats = [int(x) for x in a.repeats.split(",")]
    frames = []
    for r in repeats:
        f = CAMP / f"results/rep{r}/study_metrics.csv"
        d = pd.read_csv(f, keep_default_na=False, na_values=[""])
        d["value"] = pd.to_numeric(d["value"], errors="coerce")
        frames.append(d.assign(repeat=r))
    sm = pd.concat(frames, ignore_index=True).dropna(subset=["value"])
    a.out.mkdir(parents=True, exist_ok=True)

    runs = (sm.groupby(CELL + ["arm", "repeat"], sort=False)["value"].agg(mean="mean", n_studies="size").reset_index())
    runs.to_csv(a.out / "runs.csv", index=False)
    g = runs.groupby(CELL + ["arm"], sort=False)["mean"]
    summary = g.agg(mean_over_runs="mean", sd_over_runs=lambda x: x.std(ddof=1) if len(x) > 1 else np.nan,
                    min="min", max="max", n_runs="size").reset_index()
    rep0 = runs[runs.repeat.eq(0)].rename(columns={"mean": "repeat0"})[CELL + ["arm", "repeat0"]]
    summary = summary.merge(rep0, on=CELL + ["arm"], how="left")
    summary.to_csv(a.out / "summary.csv", index=False)

    rows, rngs = [], {}
    for cell, c in sm.groupby(CELL, sort=False):
        # one random stream per figure family, so each figure's tests do not depend on what else is in the folder
        rng = rngs.setdefault(cell[0], np.random.default_rng(20261116))
        wide = c.pivot_table(index=["study", "repeat"], columns="arm", values="value")
        if FUNCMAP not in wide:
            continue
        run_means = runs[(runs[CELL] == pd.Series(cell, index=CELL)).all(axis=1)].pivot(index="repeat", columns="arm", values="mean")
        for arm in [x for x in wide.columns if x != FUNCMAP]:
            d = (wide[FUNCMAP] - wide[arm]).dropna()
            if d.empty:
                continue
            per_study = d.groupby(level="study").mean().to_numpy()
            per_repeat = d.groupby(level="repeat").mean()
            n = len(per_study); obs = per_study.mean()
            boot = per_study[rng.integers(0, n, (NDRAW, n))].mean(1)
            flips = (rng.choice([-1.0, 1.0], (NDRAW, n)) * per_study).mean(1)
            p = float((np.sum(np.abs(flips) >= abs(obs) - 1e-12) + 1) / (NDRAW + 1))
            both = run_means[[FUNCMAP, arm]].dropna()
            rows.append(dict(zip(CELL, cell), baseline=arm, diff=obs, ci_low=np.quantile(boot, 0.025), ci_high=np.quantile(boot, 0.975),
                             p=p, n_studies=n, studies_funcmap_ahead=int((per_study > 0).sum()),
                             repeats_per_study_min=int(d.groupby(level="study").size().min()),
                             n_runs=len(per_repeat), sd_of_diff_over_runs=per_repeat.std(ddof=1) if len(per_repeat) > 1 else np.nan,
                             runs_funcmap_ahead=int((both[FUNCMAP] > both[arm]).sum()), runs_compared=len(both)))
    paired = pd.DataFrame(rows)
    paired["q_bh"] = np.nan
    for fig, ix in paired.groupby("figure").groups.items():
        paired.loc[ix, "q_bh"] = bh(paired.loc[ix, "p"].to_numpy())
    # Significance is ALWAYS judged on the BH-adjusted value (user ruling 2026-11-16), with the figures' star rule:
    # FuncMap ahead, bootstrap interval excluding zero, and q < 0.05.  The raw p is kept only for reference.
    paired["significant"] = (paired["diff"] > 0) & (paired["ci_low"] > 0) & (paired["q_bh"] < 0.05)
    paired["significant_against"] = (paired["diff"] < 0) & (paired["ci_high"] < 0) & (paired["q_bh"] < 0.05)
    paired = paired.rename(columns={"p": "p_raw"})
    paired.to_csv(a.out / "paired.csv", index=False)
    fam = paired.groupby("figure").agg(contrasts=("q_bh", "size"), significant=("significant", "sum"),
                                       significant_against=("significant_against", "sum"))
    print(fam.to_string())
    print("repeats", repeats, "cells", len(summary[CELL].drop_duplicates()), "arms", sorted(sm.arm.unique()))


if __name__ == "__main__":
    main()
