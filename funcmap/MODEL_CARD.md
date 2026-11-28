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
predicted effect and two hit scores. Code and usage: the `t-cell-function-corpus` GitHub repository. Paper: *Predicting
T-cell Function beyond Transcriptome* (Mao et al., 2026).

## What is in this repository

| File | Contents |
|---|---|
| `funcmap_h.safetensors` | **H**, the effect model: LoRA adapters for NVIDIA Kumo Tabular (large) and the H module that encodes screen metadata and gene evidence |
| `funcmap_expert.safetensors` | **E expert**, the enriched-hit model: a fine-tuned copy of H's adapters and module, plus a small head on the 1,024-d latent |
| `config.json` | architecture settings, table column vocabulary, training record, file hashes |

The pretrained base model is not included. The `sdm` package downloads `nvidia/Kumo-Tabular` on first use.

## Model

- **H.** The measured genes of the new screen are the in-context examples of a tabular in-context model. Each
  gene is a row whose features are its effects in the prior screens of the database, summaries of those effects
  weighted by how similar each prior screen is, and gene-level evidence (text, ontology, interaction, dependency
  and protein embeddings). Screen metadata enter through learned column and task embeddings. H outputs a
  distribution of the standardised effect of each unmeasured gene; its mean is the predicted effect.
- **E expert.** `enriched score = predicted effect of the fine-tuned copy (standardised, signed so that positive
  means the perturbation increases the readout) + 1.0 · tanh(f(latent))`, with `f` a two-layer network.
- **Depleted score.** The negated standardised predicted effect of H. A separate depleted expert was tested and
  did not improve on it.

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
- **E expert.** 200 further steps from H on screens with directional hit calls, with a pairwise logistic loss
  that ranks enriched hits above all other genes; adapters, H module and head are updated together.

- **One setting fixed for the release.** The weight of measured-gene agreement in the prior-screen weighting was
  chosen per fold in the benchmark. The release uses the values H was trained with (0 at 10 measured genes, 2 from
  50 upwards). On the 324 new-study episodes of the earlier (19 August 2026) build, this rule changed the Spearman
  of the predicted effect by -0.002, -0.001 and +0.001 at 10, 50 and 200 measured genes (95% intervals include
  zero).

- **This checkpoint.** The search sent its six best configurations to the long run. Selected configuration: LoRA
  rank 8, dropout 0.1 (0.3 on prior-screen inputs), 1,024-d evidence encoders, learning rate 3e-4 for adapters
  and H module. Selected stopping step: 250 of a 2,000-step schedule. On the five inner-validation studies (Arce
  2025, Carnevale 2022, Henriksson 2019, Schmidt 2022, Umhoefer 2026) the selected model reached Spearman 0.159
  and hit AUROC 0.801, against 0.155 and 0.795 before any training step. H then trained on all 33 studies for
  250 steps, and the expert for 200 steps on 72 screens from 21 studies.

`config.json` records the selected configuration, the stopping step, the studies and the inner-validation result.

## Evaluation

The paper evaluates the method with leave-one-study-out models: every study is predicted by a model that never
saw it (five runs with re-drawn measured genes; mean shown).

| Setting | Measured genes | Spearman of predicted effect | Enriched-hit AUROC | Depleted-hit AUROC |
|---|---|---|---|---|
| New screen in a known study | 10 / 50 / 200 | 0.26 / 0.35 / 0.39 | 0.76 / 0.82 / 0.83 | 0.78 / 0.81 / 0.84 |
| New study | 10 / 50 / 200 | 0.17 / 0.21 / 0.24 | 0.69 / 0.74 / 0.75 | 0.72 / 0.72 / 0.77 |

By perturbation type in the new-study setting (Spearman at 10 / 50 / 200 measured genes; enriched and depleted
AUROC at 200):

| Perturbation | Screens (studies) | Spearman | Enriched AUROC | Depleted AUROC |
|---|---|---|---|---|
| CRISPR knockout | 97 (28) | 0.19 / 0.23 / 0.26 | 0.79 | 0.80 |
| CRISPR activation | 8 (2) | 0.02 / 0.02 / 0.04 | 0.52 | 0.57 |
| CRISPR interference | 2 (1) | 0.02 / 0.03 / 0.05 | 0.80 | 0.56 |
| Knock-in or open-reading-frame library | 1 (1) | 0.01 / 0.00 / 0.06 | 0.51 | 0.54 |

Outside knockout screens the model is close to chance; the CRISPR interference AUROC rests on two screens.

**The weights in this repository were trained on all 33 studies and have no held-out data, so they cannot be
scored this way.** The tables describe the method, not this checkpoint. The leave-one-study-out checkpoints are
not released; the benchmark scores of every method are in `funcmap/benchmark/` of the GitHub repository.

## Intended use and limits

- Prioritising genes for follow-up in pooled T-cell screens, from a pilot or a partial screen.
- The scores rank genes within one screen. They are not probabilities and carry no significance threshold.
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
  title  = {Predicting T-cell Function beyond Transcriptome},
  author = {Mao, Yuncong and Dann, Emma and Zou, Jiaru and Zhang, Harrison and Wu, Sean and
            Hartman, Austin and Choi, Yejin and Marson, Alexander and Prichard, Jonathan and
            Roth, Theo and Zou, James},
  year   = {2026},
  note   = {Preprint}
}
```
