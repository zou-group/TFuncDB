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
Each run ranks 18,912 genes per assay from a 200-gene anchor set. Confirmed enriched hits are the authors' MAGeCK
FDR ≤ 0.10 with the paper's log2 fold-change threshold: 32 hit–assay pairs. Hits in the anchor set are evaluated by
leave-one-out scoring. Panel b reports all hits; panels c–e show the gene-level and in vivo results.

The Figure 6 tables use HGNC symbols for 24 Liu identifiers recovered by matching the original guide records to the
Brunello library. Two original identifiers each pooled guides for two genes. Their rows are labeled `MARCHF1|MTARC1`
and `MARCHF2|MTARC2`, and the values on those rows describe the original pooled measurements and predictions.
This label correction preserves the original scores, ranks, anchor assignments and metrics. The
[recovery crosswalk](maintainer/inputs/figure6/liu_gene_identifier_recovery.csv) records the original identifiers,
current symbols and Ensembl IDs. Download `panels_cd_genes.csv.gz` as a raw file and decompress it to view the CSV.

| File | Contents |
|---|---|
| `source_data/figure6/panel_b_metrics.csv` | panel b metrics for all 32 hits |
| `source_data/figure6/panels_cd_genes.csv.gz` | gene-level data for panels c–d |
| `source_data/figure6/panel_e_invivo.csv` | in vivo screen results for panel e |
| `maintainer/inputs/figure6/PROVENANCE.json` | source hashes for the released inputs |

Error bars are s.d. over five runs; stars are Benjamini-Hochberg q values within each
figure's family of contrasts (`q_bh` in `paired.csv`). Figure 2 uses its own bootstrap
and Wilcoxon tests (fixed seeds) as described in the figure legend.

`_style/` holds the plotting style and the bundled TeX Gyre Heros font (GUST Font License).
`maintainer/` rebuilds `source_data/` from files in this repository: Figures 2 and 4 from the benchmark files,
Figure 5 from `../funcmap/benchmark/results/strata/`, Figure 6 from `maintainer/inputs/figure6/`, and Figure 1
from the released database (download it into `t_cell_db/` first; see `maintainer/figure1_source_data.py`).
`make_source_data.py` runs the Figure 1, 5 and 6 scripts. None of them is needed to draw the figures.
