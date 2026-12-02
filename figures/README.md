# Figures

Scripts that plot the results in the paper's main figures from data files in this repository. Schematic and
illustration panels (Fig. 2a–b, Fig. 3, Fig. 6a) are artwork, not results, and are not included.

```
pip install -r figures/requirements.txt
python figures/make_all.py          # writes figures/out/Figure1, 2, 4, 5, 6 (.pdf .svg .png)
python figures/figure4.py --out DIR # one figure
```

| Figure | Script | Data read |
|---|---|---|
| 1 Corpus overview | `figure1.py` | `source_data/figure1/` (aggregates of the curated database) |
| 2c–d T cell Curator benchmark | `figure2.py` | `source_data/figure2/panel_c.csv`, `panel_d.csv` (plotted values) and `per_study.csv` (the per-study values they come from); built from `../curation/benchmark/published/figure2_per_study.json` with `../curation/benchmark/compare.py` |
| 4 FuncMap benchmark, effects and hits | `figure4.py` | `source_data/figure4/{summary,runs,paired}.csv` (bar values, per-run means, paired tests; the `overall` rows of `../funcmap/benchmark/results/summary/`) |
| 5 FuncMap benchmark, directional hits | `figure5.py` | `../funcmap/benchmark/results/summary/{summary,paired}.csv` (rows `figure == "directional"`: `AUROC`, `P_at_200`, `recall_at_200`); `source_data/figure5/panel_d_phenotype.csv` (FuncMap by phenotype category) |
| 6b–e Liu in vivo screens | `figure6.py` | `source_data/figure6/panel_b_metrics.csv` (b: AUROC, Spearman ρ, precision@200, recall@200); `source_data/figure6/panels_cde_genes.csv.gz` (c-e: run 0 per-gene FuncMap scores, plus the revealed enriched hits at their held-out percentile) |

FuncMap in Figures 4-6 is H alone. Precision and recall in Figures 5-6 are at the top
200 genes (k = 200). Figure 6 is the controls-revealed Liu run.

Error bars are s.d. over five runs; stars are Benjamini-Hochberg q values within each
figure's family of contrasts (`q_bh` in `paired.csv`). Figure 2 uses its own bootstrap
and Wilcoxon tests (fixed seeds) as described in the figure legend.

`_style/` holds the plotting style and the bundled TeX Gyre Heros font (GUST Font License).
`maintainer/` rebuilds `source_data/` from files in this repository: Figures 2 and 4 from the benchmark files,
Figure 5 from `../funcmap/benchmark/results/strata/`, Figure 6 from `maintainer/inputs/figure6/`, and Figure 1
from the released database (download it into `t_cell_db/` first; see `maintainer/figure1_source_data.py`).
`make_source_data.py` runs the Figure 1, 5 and 6 scripts. None of them is needed to draw the figures.
