#!/usr/bin/env python3
"""MAINTAINER ONLY -- regenerates figures/source_data/figure6/ from the pipeline outputs in maintainer/inputs/figure6/.

Reviewers do not need this script: figure6.py reads only the files it writes, which are shipped in the repo.
Its inputs are copies of the pipeline outputs, kept in this repository; it documents how the shipped files were made.

Camera-ready Figure 6 = Figure6_Halone_v2_k200_b_bars (FuncMap = H alone, controls-revealed Liu run, k = 200),
drawn by h_alone_figures_20261128/code/figure6_halone.py --b bars from the files below, which
h_alone_figures_20261128/code/prepare_figure6_halone.py wrote (the E_P200 / E_R200 rows of the study metrics are
the per-run means over the four Liu screens of Figure6_Liu_assay_k200.csv, mean and s.d. over the five runs).

Inputs (figures/maintainer/inputs/figure6/, copied from the pipeline folder h_alone_figures_20261128/figure6/source/)
  Figure6_Liu_study_metrics.csv     mean and s.d. over the five runs of every method's metrics on the Liu study
  Figure6_Liu_genes.csv.gz          per-gene predictions for the four Liu screens (query genes), five runs
  Figure6_Liu_revealed_hits.csv     enriched hits that were among the revealed genes, scored at their held-out
                                    rank (hold-one-out episode); pct = held-out within-screen percentile

Outputs
  source_data/figure6/panel_b_metrics.csv      method, metric, mean, sd, n_runs (AUROC, Spearman rho, precision@200
                                               and recall@200 of the enriched hits; AssayFormer has no signed rho)
  source_data/figure6/panels_cde_genes.csv.gz  run 0, four screens, one row per gene: screen, gene, measured log2 fold
                                               change, FuncMap enriched-hit score, enriched-hit label, revealed (1 =
                                               revealed control, appended after the query genes), heldout_percentile
                                               (revealed rows only)

    python figures/maintainer/figure6_source_data.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent          # figures/
SRC = HERE / "maintainer" / "inputs" / "figure6"
OUT = HERE / "source_data/figure6"
RUN = 0
METRICS = ["E_AUROC", "signed_rho", "E_P200", "E_R200"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(SRC / "Figure6_Liu_study_metrics.csv")
    assert m.n_runs.eq(5).all()
    m = m[m.metric.isin(METRICS)][["method", "metric", "mean", "sd", "n_runs"]]
    assert len(m) == 4 * 10, len(m)
    m.to_csv(OUT / "panel_b_metrics.csv", index=False, float_format="%.10g")

    cols = ["repeat", "screen", "gene", "Y", "E", "FuncMap__E"]
    g = pd.read_csv(SRC / "Figure6_Liu_genes.csv.gz", usecols=cols, dtype={"Y": str, "FuncMap__E": str})
    g = g[g.repeat.eq(RUN)].drop(columns="repeat").sort_values(["screen", "gene"]).assign(revealed=0)
    r = pd.read_csv(SRC / "Figure6_Liu_revealed_hits.csv", dtype={"Y": str, "FuncMap__E": str, "pct": str})
    r = r[r.repeat.eq(RUN) & r.E.eq(1)].sort_values(["screen", "gene"])
    r = r[["screen", "gene", "Y", "E", "FuncMap__E", "pct"]].assign(revealed=1)
    t = pd.concat([g, r], ignore_index=True).rename(columns={
        "Y": "log2fc", "E": "enriched_hit", "FuncMap__E": "funcmap_enriched_score", "pct": "heldout_percentile"})
    t["enriched_hit"] = t.enriched_hit.astype(int)
    assert int(t.enriched_hit.sum()) == 28 and set(t.screen) == {21, 66, 91, 100}, int(t.enriched_hit.sum())
    t = t[["screen", "gene", "log2fc", "funcmap_enriched_score", "enriched_hit", "revealed", "heldout_percentile"]]
    t.to_csv(OUT / "panels_cde_genes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    print("wrote", OUT / "panel_b_metrics.csv", OUT / "panels_cde_genes.csv.gz", sep="\n")


if __name__ == "__main__":
    main()
