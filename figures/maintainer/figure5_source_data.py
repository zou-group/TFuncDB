#!/usr/bin/env python3
"""MAINTAINER ONLY -- regenerates figures/source_data/figure5/ from the benchmark strata in this repository.

Reviewers do not need this script: figure5.py reads only files inside the repository. This script reads
funcmap/benchmark/results/strata/ (also in the repository) and documents where the shipped CSV comes from.

Panels a-c of Figure 5 read ../funcmap/benchmark/results/summary/{summary,paired}.csv directly (figure ==
"directional"); those tables are written by funcmap/benchmark/summarize.py.

Panel d (FuncMap by the target screen's phenotype category) needs the phenotype strata, which are not part of
the benchmark folder.  They come from the strata scoring of the H-alone build, copied into funcmap/benchmark/results/strata/ (FuncMap = H alone, 2026-11-28;
h_alone_figures_20261128/code/score_strata_halone.py and score_strata_directional_halone.py):
    results/strata/directional_by_phenotype.csv   hit AUROC, enriched (E) and depleted (D) hits
    results/strata/by_phenotype.csv               Spearman rho of the effect (FuncMap rows)
(aggregation: screen -> mean within study and readout family -> mean within study -> mean over studies; 5 runs;
ci_lo / ci_hi = 95% bootstrap interval over the stratum's studies, 10,000 draws).  This script keeps the cells
the figure shows (Task 1 pooled, Task 2 K = 50, Task 3 K = 50; five phenotype categories).

    python figures/maintainer/figure5_source_data.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
STRATA = REPO / "funcmap" / "benchmark" / "results" / "strata"
OUT = REPO / "figures" / "source_data" / "figure5"

PHENO = ["proliferation", "persistence", "differentiation", "protein_expression", "trafficking"]
CELLS = [(1, "pooled"), (2, "K50"), (3, "K50")]
COLS = ["block", "stratum", "rung", "setting", "direction", "mean", "sd_runs", "n_runs", "n_screens",
        "n_studies", "ci_lo", "ci_hi"]


def keep(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.stratum.isin(PHENO) & pd.Series(list(zip(d.rung, d.setting)), index=d.index).isin(CELLS)]


def main() -> None:
    hit = pd.read_csv(STRATA / "directional_by_phenotype.csv")
    hit = keep(hit[hit.metric.eq("AUROC")]).assign(block="hit_auroc")
    rho = pd.read_csv(STRATA / "by_phenotype.csv")
    rho = keep(rho[rho.arm.eq("FuncMap") & rho.metric.eq("rho")]).assign(block="spearman_rho", direction="NA")
    assert len(hit) == len(PHENO) * len(CELLS) * 2 and len(rho) == len(PHENO) * len(CELLS), (len(hit), len(rho))
    t = pd.concat([hit[COLS], rho[COLS]], ignore_index=True)
    t["stratum"] = pd.Categorical(t.stratum, PHENO)
    t = t.sort_values(["block", "stratum", "direction", "rung"]).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "panel_d_phenotype.csv", index=False, float_format="%.10g")
    print(f"wrote {OUT / 'panel_d_phenotype.csv'} ({len(t)} rows)")


if __name__ == "__main__":
    main()
