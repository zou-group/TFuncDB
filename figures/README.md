# Figures

Scripts that plot the results in the paper's main figures from data files in this repository. Schematic and
illustration panels (Fig. 1a–b, Fig. 3, Fig. 6a) are artwork, not results, and are not included.

```
pip install -r figures/requirements.txt
python figures/make_all.py          # writes figures/out/Figure1, 2, 4, 5, 6 (.pdf .svg .png)
python figures/figure4.py --out DIR # one figure
```

| Figure | Script | Data read |
|---|---|---|
| 1c TFuncDB structure (gene × assay slice and record card) | `figure1.py` | `source_data/figure1/panel_a_matrix.csv`, `panel_a_record.json`, `headline.json` |
| 2a–c TFuncDB composition; 2d–e T cell Curator benchmark | `figure2.py` | a–c: `source_data/figure1/{headline.json, unique_perturbations.json, assays.csv}` (aggregates of the curated database); d–e: `source_data/figure2/panel_c.csv`, `panel_d.csv` (plotted values; file names keep an earlier layout's letters) and `per_study.csv` (the per-study values they come from); built from `../curation/benchmark/published/figure2_per_study.json` with `../curation/benchmark/compare.py` |
| 4 FuncMap benchmark, effects and hits | `figure4.py` | `source_data/figure4/{summary,runs,paired}.csv` (bar values, per-run means, paired tests; the `overall` rows of `../funcmap/benchmark/results/summary/`) |
| 5 FuncMap benchmark, directional hits | `figure5.py` | `../funcmap/benchmark/results/summary/{summary,paired}.csv` (rows `figure == "directional"`: `AUROC`, `P_at_200`, `recall_at_200`); `source_data/figure5/panel_d_phenotype.csv` (FuncMap by phenotype category) |
| 6b–e Liu in vivo screens; all in vivo screens | `figure6.py` | `source_data/figure6/panel_b_metrics.csv` (b: AUROC, Spearman ρ, precision@200, recall@200 on all 32 hits); `panels_cd_genes.csv.gz` (c–d: each gene's median percentile across five runs, including leave-one-out scores for revealed hits); `panel_e_invivo.csv` (e: 30 in vivo screens) |

FuncMap in Figures 4-6 is H alone. Precision and recall in Figures 5-6 are at the top
200 genes (k = 200).

**Figure 6 (Liu et al. 2026).** Task 3, three primary assays (IFN-γ high vs low, tumor abundance, spleen abundance).
In every run and assay, 200 genes are revealed as anchors: 10 known enriched regulators from other screens (the same
10 everywhere) and 190 random genes. FuncMap ranks the other 18,912 genes per assay. Confirmed enriched hits are the
authors' MAGeCK FDR < 0.11 with the paper's log2 fold-change threshold: 32 hit–assay pairs. On average 24.4 of the 32
hits per run are among the ranked genes; the other 7.6 are among the anchors and are scored by leave-one-out (the
episode is rerun with that one gene moved from the anchors to the ranked genes). Panel b counts both groups. Separate
tables for the two groups:

| File | Contents |
|---|---|
| `source_data/figure6/panel_b_metrics_queryonly.csv` | panel b's metrics on the initially unmeasured hits only |
| `source_data/figure6/liu_hit_ranks.csv` | every hit in every run: role (`query` / `anchor_loo`), planted control or not, FuncMap rank, genes ranked, percentile, tier |
| `source_data/figure6/liu_hit_recall_summary.csv` | hits in the top 1% and top 10% per run and over five runs, by role |
| `maintainer/inputs/figure6/Figure6_Liu_anchors.csv` | the 200 anchors of every run and assay (`control` = 1 for the 10 planted regulators) |
| `maintainer/inputs/figure6/Figure6_Liu_genes.csv.gz` | the full ranking: all 18,912 ranked genes per run and assay, with every method's scores |
| `maintainer/inputs/figure6/Figure6_Liu_genes_median.csv.gz` | each scoreable gene's median FuncMap percentile across five runs for panels c–d |
| `maintainer/inputs/figure6/PROVENANCE.json` | pipeline source and sha256 of every input |

Error bars are s.d. over five runs; stars are Benjamini-Hochberg q values within each
figure's family of contrasts (`q_bh` in `paired.csv`). Figure 2 uses its own bootstrap
and Wilcoxon tests (fixed seeds) as described in the figure legend.

`_style/` holds the plotting style and the bundled TeX Gyre Heros font (GUST Font License).
`maintainer/` rebuilds `source_data/` from files in this repository: Figures 2 and 4 from the benchmark files,
Figure 5 from `../funcmap/benchmark/results/strata/`, Figure 6 from `maintainer/inputs/figure6/`, and Figure 1
from the released database (download it into `t_cell_db/` first; see `maintainer/figure1_source_data.py`).
`make_source_data.py` runs the Figure 1, 5 and 6 scripts. None of them is needed to draw the figures.
