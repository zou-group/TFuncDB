---
license: mit
library_name: funcmap
base_model: nvidia/Kumo-Tabular
datasets:
  - ymao17/funcmap
tags:
  - biology
  - genetics
  - crispr-screen
  - t-cell
  - tabular
  - in-context-learning
---

# FuncMap

FuncMap predicts the outcome of a pooled genetic screen in T cells from a few measured genes. Given a
description of the screen and the measured effect of at least ten genes, it returns for every other gene a
predicted effect with a 90% interval, and hit scores for enriched and depleted hits. Code and usage: the `t-cell-function-corpus` GitHub repository. Paper: *Predicting
T Cell Functions Beyond the Transcriptome* (Mao et al., 2026).

## What is in this repository

| File | Contents |
|---|---|
| `funcmap_h.safetensors` | **H**: LoRA adapters for NVIDIA Kumo Tabular (large) and the H module that encodes screen metadata and gene evidence |
| `config.json` | architecture settings, table column vocabulary, training record, file hash |

The pretrained base model is not included. The `sdm` package downloads `nvidia/Kumo-Tabular` on first use.

## Model

- **H.** The measured genes of the new screen are the in-context examples of a tabular in-context model. Each
  gene is a row whose features are its effects in the prior screens of the database, summaries of those effects
  weighted by how similar each prior screen is, and gene-level evidence (text, ontology, interaction, dependency
  and protein embeddings). Screen metadata enter through learned column and task embeddings. For each unmeasured
  gene, H outputs a distribution of its standardised effect: 999 quantiles, trained with a quantile (pinball) loss.
- **Outputs.** All come from that distribution. With q05 and q95 its 5th and 95th percentiles (standardised by
  the measured genes, positive = the perturbation increases the readout) and w = q95 − q05:
  - predicted effect = the mean of the distribution, with the 5th–95th percentile interval
  - enriched-hit score = q95 + 0.25 · w
  - depleted-hit score = −q05
  - hit score in either direction = max(q95, −q05) + 0.25 · w

  The weight 0.25 of the width term was chosen with pre-registered criteria on 20 studies, excluding Liu 2026,
  the in vivo study of the paper's Figure 6.

## Training

- **Data.** 146 pooled functional screens in T cells from 33 published studies (95 human, 40 mouse, 11 rat),
  1.24 million gene-by-screen effects, harmonised so that a positive value means the gene promotes the readout.
  The database is released with the model. It is the audited corpus of 20 November 2026, and the paper's
  benchmark (Figures 4 to 6) was run on the same tables.
- **H.** Trained with a quantile (pinball) loss on episodes that sample a screen, 10 to 1,000 of its genes as
  measured genes and up to 512 others as queries, with prior data restricted to other studies. The
  configuration (16-point fractional-factorial search) and the stopping step were selected on held-out
  inner-validation studies; the released weights were then trained on every study with that configuration and
  schedule, stopping at the selected step.
- **This checkpoint.** The search sent its six best configurations to the long run. Selected configuration: LoRA
  rank 8, dropout 0.1 (0.3 on prior-screen inputs), 1,024-d evidence encoders, learning rate 3e-4 for adapters
  and H module. Selected stopping step: 250 of a 2,000-step schedule. On the five inner-validation studies (Arce
  2025, Carnevale 2022, Henriksson 2019, Schmidt 2022, Umhoefer 2026) the selected model reached Spearman 0.159
  and hit AUROC 0.801, against 0.155 and 0.795 before any training step. H then trained on all 33 studies for
  250 steps.

`config.json` records the selected configuration, the stopping step, the studies and the inner-validation result.

## Evaluation

The paper evaluates the method with leave-one-study-out models: every study is predicted by a model that never
saw it (five runs with re-drawn measured genes; mean shown). Hit AUROC is for enriched and depleted hits scored
separately with the scores above.

| Setting | Measured genes | Spearman of predicted effect | Enriched-hit AUROC | Depleted-hit AUROC |
|---|---|---|---|---|
| Held-out genes of a known screen | 80% of the screen (at most 1,000) | 0.39 | 0.83 | 0.88 |
| New screen in a known study | 10 / 50 | 0.26 / 0.35 | 0.77 / 0.82 | 0.84 / 0.87 |
| New study | 10 / 50 | 0.17 / 0.21 | 0.69 / 0.72 | 0.78 / 0.80 |

## Intended use and limits

- Prioritising genes for follow-up in pooled T-cell screens, from a pilot or a partial screen.
- The scores rank genes within one screen. They are not probabilities and carry no significance threshold.
- The 90% interval was about right in the benchmark with 50 or more measured genes, and too narrow with 10.
- The corpus is T-cell screens, mostly CRISPR knockout. Other cell types, and readouts unlike any in the
  corpus, are outside what the model has seen. Gain-of-function screens (CRISPRa, knock-in, overexpression)
  are accepted but were predicted close to chance in the benchmark.
- Fewer than 10 measured genes is not supported; the model was trained with 10 to 1,000.
- Predictions are made only for genes measured in at least one prior screen.
- Not for clinical or diagnostic use.

## Licence

The FuncMap weights are released under the MIT licence. The base model `nvidia/Kumo-Tabular` is under
OpenMDW 1.1, from NVIDIA. The text encoder `NeuML/pubmedbert-base-embeddings` is under Apache 2.0.

## Citation

```bibtex
@article{mao2026tcellfunction,
  title  = {Predicting T Cell Functions Beyond the Transcriptome},
  author = {Mao, Yuncong and Dann, Emma and Zou, Jiaru and Zhang, Harrison and Wu, Sean and
            Lee, Bum Seok and Hartman, Austin and Choi, Yejin and Marson, Alexander and
            Roth, Theo and Zou, James},
  year   = {2026},
  note   = {Preprint}
}
```
