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
| `results/strata/by_phenotype.csv`, `directional_by_phenotype.csv` | results by the target screen's phenotype category (Fig. 5d); written by the authors' strata scoring, not by `summarize.py` |
| `summarize.py` | rebuilds `results/summary/` from the per-run tables |

```bash
python benchmark/summarize.py            # writes benchmark/results/summary/
```

Columns: `figure` is `overall` (Figure 4) or `directional` (Figure 5); `rung` is the task (1 = held-out genes
of a known screen, 2 = new screen in a known study, 3 = new study); `setting` is the number of measured genes
(`K10`, `K50`, `K200`) or `pooled` for task 1; `direction` is `E` (enriched) or `D` (depleted).

Method names: `FuncMap`, `gene_mean`, `knn`, `svd`, `stack_frozen`, `pie_frozen`, `catboost`,
`assayformer_ours`, `tabicl_native`, `kumo_small`.

Metrics: `rho` (Spearman of the effect) and `auc` (pooled hit AUROC, enriched and depleted hits together) in
the `overall` family; `AUROC`, `AP`, `P_at_200` and `recall_at_200` (precision and recall among the 200
top-ranked genes) per direction in the `directional` family. The paper's figures show K = 10 and 50; the tables
also hold K = 200.

What FuncMap's scores are computed from (H's predicted quantiles; q05, q95 standardised and oriented so that
positive means the perturbation increases the readout; w = q95 − q05). These are the scores `funcmap predict`
writes:

| Metric | Score |
|---|---|
| `rho` (Spearman of the effect) | predicted effect (mean of H's distribution) |
| directional `E` metrics | `enriched_score` = q95 + 0.25·w |
| directional `D` metrics | `depleted_score` = −q05 |
| `auc` of the `overall` family (pooled hit AUROC) | `hit_score` = max(q95, −q05) + 0.25·w |

The per-gene predictions behind these tables and the leave-one-study-out checkpoints are not in this repository.
