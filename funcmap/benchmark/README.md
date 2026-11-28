# Benchmark scores

Scores of the paper's benchmark (Figures 4 and 5): FuncMap and nine comparison methods, three tasks, five
runs. Each run re-draws the measured genes; every study is predicted by a model that never saw it.

The scores were computed on the audited database of 20 November 2026, the same tables as the released
weights, and are the numbers in the paper's figures.

| Path | Contents |
|---|---|
| `results/rep{0..4}/study_metrics.csv` | one row per run, task, setting, metric, method and study |
| `results/rep{0..4}/screen_metrics_overall.csv.gz`, `screen_metrics_directional.csv.gz` | the same per screen |
| `results/summary/summary.csv` | mean and s.d. over the five runs, per task, setting, metric and method |
| `results/summary/runs.csv` | the study-equal mean of each run |
| `results/summary/paired.csv` | FuncMap minus each method: paired difference over studies, interval, Benjamini-Hochberg q |
| `summarize.py` | rebuilds `results/summary/` from the per-run tables |

```bash
python benchmark/summarize.py            # writes benchmark/results/summary/
```

Columns: `figure` is `overall` (Figure 4) or `directional` (Figure 5); `rung` is the task (1 = held-out genes
of a known screen, 2 = new screen in a known study, 3 = new study); `setting` is the number of measured genes
(`K10`, `K50`, `K200`) or `pooled` for task 1; `direction` is `E` (enriched) or `D` (depleted).

Method names: `FuncMap`, `gene_mean`, `knn`, `svd`, `stack_frozen`, `pie_frozen`, `catboost`,
`assayformer_ours`, `tabicl_native`, `kumo_small`.

What FuncMap's scores are computed from:

| Metric | Score |
|---|---|
| `rho` (Spearman of the effect) | H predicted effect |
| directional `E` metrics | E expert score |
| directional `D` metrics | negated H predicted effect |
| `auc` of the `overall` family (pooled hit AUROC) | a separate hit score that combines H with a fusion model and a per-study readout; it is not part of the released model |

The per-gene predictions behind these tables and the leave-one-study-out checkpoints are not in this repository.
