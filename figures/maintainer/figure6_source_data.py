#!/usr/bin/env python3
"""MAINTAINER ONLY -- regenerates figures/source_data/figure6/ from the cluster pipeline outputs.

Reviewers do not need this script: figure6.py reads only the files it writes, which are shipped in the repo.
It needs read access to the authors' Sherlock storage ($OAK) and is kept for provenance.

Inputs (written by the Figure 6 pipeline, rerun_auditfix_20261120/code/d/prepare_figure6_d.py):
  $OAK/ymao/manuscript_figures/audit/source_data/figure6/Figure6_Liu_study_metrics.csv
      mean and s.d. over the five runs of every method's enriched-hit metrics on the Liu in vivo study
  $OAK/ymao/manuscript_figures/audit/source_data/figure6/Figure6_Liu_genes.csv.gz
      per-gene predictions for the four Liu screens, five runs (run 0 is the one drawn in panels c-e)
  $OAK/ymao/manuscript_figures/final-figures/camera-ready/Figure6_audit_v12.png
      camera-ready page; panel a (illustration) is cropped from it unchanged

Outputs:
  source_data/figure6/panel_b_metrics.csv     method, metric, mean, sd (4 enriched-hit metrics x 10 methods)
  source_data/figure6/panels_cde_genes.csv.gz run 0, four screens: screen, gene, measured log2 fold change,
                                              FuncMap enriched-hit score, enriched-hit label (E)
  assets/figure6_a.png                        panel a artwork (600 dpi crop of the camera-ready page)

    python figures/maintainer/figure6_source_data.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent          # figures/
OAK = Path(os.environ.get("OAK", "/oak/stanford/groups/jamesz"))
SRC = OAK / "ymao/manuscript_figures/audit/source_data/figure6"
CAMERA = OAK / "ymao/manuscript_figures/final-figures/camera-ready/Figure6_audit_v12.png"
OUT = HERE / "source_data/figure6"
RUN = 0
METRICS = ["E_AUROC", "E_AP", "E_P50", "E_R50"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(SRC / "Figure6_Liu_study_metrics.csv")
    assert m.n_runs.eq(5).all()
    m = m[m.metric.isin(METRICS)][["method", "metric", "mean", "sd", "n_runs"]]
    m.to_csv(OUT / "panel_b_metrics.csv", index=False, float_format="%.10g")

    g = pd.read_csv(SRC / "Figure6_Liu_genes.csv.gz", usecols=["repeat", "screen", "gene", "Y", "E", "FuncMap__E"],
                    dtype={"Y": str, "FuncMap__E": str})          # keep the stored decimal strings unchanged
    g = g[g.repeat.eq(RUN)].drop(columns="repeat")
    g = g.rename(columns={"Y": "log2fc", "E": "enriched_hit", "FuncMap__E": "funcmap_enriched_score"})
    assert int(g.enriched_hit.sum()) == 27 and set(g.screen) == {21, 66, 91, 100}
    g = g.sort_values(["screen", "gene"])[["screen", "gene", "log2fc", "funcmap_enriched_score", "enriched_hit"]]
    g.to_csv(OUT / "panels_cde_genes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    # panel a: the illustration is not redrawn; crop it from the camera-ready page (600 dpi, 180 x 169 mm),
    # columns from 6 mm (right of the panel letter, which figure6.py draws as text) and rows 0-48 mm.
    from PIL import Image
    page = Image.open(CAMERA)
    px_per_mm = page.size[0] / 180.0
    assert abs(page.size[1] / px_per_mm - 169.0) < 0.2, page.size
    box = (round(6.0 * px_per_mm), 0, page.size[0], round(48.0 * px_per_mm))
    (HERE / "assets").mkdir(exist_ok=True)
    page.crop(box).convert("RGB").save(HERE / "assets/figure6_a.png", optimize=True)
    print("wrote", OUT / "panel_b_metrics.csv", OUT / "panels_cde_genes.csv.gz", HERE / "assets/figure6_a.png", sep="\n")


if __name__ == "__main__":
    main()
