# Figures

Scripts that redraw the main figures of the paper from data files in this repository.

```
pip install -r figures/requirements.txt
python figures/make_all.py          # writes figures/out/Figure1-6 (.pdf .svg .png)
python figures/figure4.py --out DIR # one figure
```

| Figure | Script | Data read |
|---|---|---|
| 1 Corpus overview | `figure1.py` | `source_data/figure1/` (aggregates of the curated database) |
| 2 T-Cell Curator benchmark | `figure2.py` | `../curation/benchmark/published/figure2_per_study.json` (statistics via `../curation/benchmark/compare.py`); panels a-b artwork `assets/figure2_ab.png` |
| 3 FuncMap architecture | `figure3.py` | artwork only: `assets/figure3.png`, `assets/figure3.pdf` (copied, not redrawn) |
| 4 FuncMap benchmark, effects and hits | `figure4.py` | `../funcmap/benchmark/results/summary/{summary,runs,paired}.csv` |
| 5 FuncMap benchmark, directional hits | `figure5.py` | `../funcmap/benchmark/results/summary/{summary,paired}.csv`; `source_data/figure5/panel_d_phenotype.csv` |
| 6 Liu in vivo screens | `figure6.py` | `source_data/figure6/` (panel b metrics; per-gene predictions for c-e); panel a artwork `assets/figure6_a.png` |

Error bars are s.d. over five runs; stars are Benjamini-Hochberg q values within each
figure's family of contrasts (`q_bh` in `paired.csv`). Figure 2 uses its own bootstrap
and Wilcoxon tests (fixed seeds) as described in the figure legend.

`_style/` holds the plotting style and the bundled TeX Gyre Heros font (GUST Font License).
`make_source_data.py` and `maintainer/` are for the authors only: they rebuild
`source_data/` from the cluster copy of the database and are not needed to draw the figures.
