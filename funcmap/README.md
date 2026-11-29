# FuncMap

FuncMap predicts the outcome of a pooled genetic screen in T cells from a handful of measured genes.
You describe the screen (what was perturbed, in which cells, what was read out), give the measured effect of
as few as ten genes, and the model returns, for every other gene, the predicted effect and a score for how
likely the gene is to be a hit.

It is the model of *Predicting T Cell Functions Beyond the Transcriptome* (Mao et al., 2026). The released weights
are **H**: adapters on the NVIDIA Kumo Tabular in-context model, trained on a database of 146 published
functional screens from 33 studies. For every gene, H predicts a distribution of the effect; the predicted effect,
its interval and the hit scores all come from that distribution.

This folder is one part of the `t-cell-function-corpus` repository; the curated database and the curator agent
are described in the [top-level README](../README.md).

## Install

FuncMap needs Python 3.11 or later and an NVIDIA GPU. A genome-wide prediction used at most 4.3 GB of GPU
memory and took about a minute and a half on an NVIDIA L40S, so an 8 GB GPU is enough.

```bash
git clone <repository URL> t-cell-function-corpus && cd t-cell-function-corpus/funcmap
pip install -c requirements-tested.txt -e .                # the versions the release was tested with
pip install --no-deps -r requirements-base-model.txt       # NVIDIA structured-data-models (the base model's package)
```

`requirements-tested.txt` pins PyTorch 2.6.0. The base-model package declares PyTorch 2.7 or later, which is
why it is installed with `--no-deps` here; with PyTorch 2.7 or later, drop both `-c requirements-tested.txt`
and `--no-deps` (that combination was not tested for this release).

Then fetch the files the model reads (about 1.7 GB, plus 0.8 GB for the base model on first use):

```bash
export FUNCMAP_ASSETS=/path/with/space
funcmap download
```

The files come from the Hugging Face model [`ymao17/funcmap`](https://huggingface.co/ymao17/funcmap) and dataset
[`ymao17/funcmap`](https://huggingface.co/datasets/ymao17/funcmap). To use other copies, set `FUNCMAP_MODEL_REPO`
and `FUNCMAP_DATA_REPO`, or point `FUNCMAP_ASSETS` at a folder that already has the files.

## Use

Two input files:

**`screen.yaml`** describes the screen. `funcmap fields` lists every field and its allowed values. The field
names of the immune-screen standardization schema (`phenotype_name`, `intervention_mode`, ...) are accepted too.

```yaml
readout_name: proliferation
readout_description: Primary human T cells were edited with a genome-wide knockout library, labelled with
  a proliferation dye, restimulated, and sorted into dividing and non-dividing cells.
organism: human
perturbation: CRISPRn          # CRISPRn, CRISPRi, CRISPRa, knock-in, overexpression, RNAi
cell_type: other               # CD4, CD8, other (for example bulk T cells)
receptor: TCR                  # TCR or CAR
selection: proliferation
readout_compartment: whole_cell_fate
readout_category: proliferation
readout_method: proliferation_dye
```

**`measured.csv`** holds the genes you measured, with columns `gene` and `effect`:

```csv
gene,effect
CD3E,-0.53
RASA2,0.45
...
```

- `gene` is a gene symbol or an Ensembl gene ID.
- `effect` is the effect of the perturbation on the readout: positive means the perturbation increased it.
  Any scale works (log fold change, z-score); the model standardises it and answers on the same scale.
- At least 10 genes. The model was trained with 10 to 1,000 measured genes and benchmarked at 10, 50 and 200.

Check the inputs (no GPU needed), then predict:

```bash
funcmap check   --screen screen.yaml --measured measured.csv
funcmap predict --screen screen.yaml --measured measured.csv --out results/
```

[`examples/liu_tumor_abundance/`](examples/liu_tumor_abundance) has a complete pair of input files: an in vivo screen of T cell abundance in tumors (Liu et al., 2026), the study of the paper's Figure 6.

## Output

`results/predictions.csv` has one row per gene:

| Column | Meaning |
|---|---|
| `gene_symbol`, `ensembl_id` | the gene |
| `status` | `measured`, `predicted`, or `no_prior_data` (no prior screen measured this gene, so it is not predicted) |
| `measured_effect` | your input, for measured genes |
| `predicted_effect` | predicted effect of the perturbation on the readout, on the scale of your input (the mean of H's distribution) |
| `effect_q05`, `effect_q95` | 5th and 95th percentiles of that distribution, on the same scale: a 90% interval |
| `enriched_score` | ranking score for hits that **increase** the readout; higher is more likely |
| `depleted_score` | ranking score for hits that **decrease** the readout; higher is more likely |
| `hit_score` | ranking score for a hit in either direction |
| `call` | one class per gene: `enriched`, `depleted`, or empty |

How to read it:

- For effect size and direction, use `predicted_effect`; `effect_q05` and `effect_q95` show how certain it is.
- For genes whose perturbation increases the readout, sort by `enriched_score`. The file comes sorted this way.
- For genes whose perturbation decreases the readout, sort by `depleted_score`.
- The scores are those the paper evaluates. With q05 and q95 the 5th and 95th percentiles of H's distribution,
  standardised by your measured genes and oriented so that positive means the perturbation increases the readout,
  and w = q95 − q05: `enriched_score` = q95 + 0.25·w, `depleted_score` = −q05, `hit_score` = max(q95, −q05) + 0.25·w.
- `call` gives each gene one class. The 50 best genes of the enriched ranking are called `enriched` and the 50
  best of the depleted ranking `depleted` (`--top` changes 50; it is a follow-up budget, not a significance
  cut-off). Other genes are left empty.
- A gene can rank high on both lists when its predicted distribution is wide (an uncertain direction). Such a
  gene gets the class of its predicted direction, and `run_report.json` names it under `calls.on_both_lists`.
- The scores rank genes within one screen. They are not probabilities and have no significance threshold;
  choose how many top genes to follow up.

`results/run_report.json` records the model version, how the screen description was read, how many measured
genes were used or dropped, how many prior screens informed the prediction, and any warnings.

## Train

To train the model yourself on the database in the assets folder (one GPU with
80 GB of memory, about three hours):

```bash
export FUNCMAP_ASSETS=/path/to/assets
python training/train.py --out runs/
funcmap predict --weights runs/weights --screen screen.yaml --measured measured.csv --out results/
```

To train with screens of your own, add each one to a copy of the database first. A screen is an effects file
(one row per gene: `gene,effect`, optionally `fdr`) and a description file:

```bash
funcmap add-screen --screen my_screen.yaml --effects my_effects.csv --out my_assets/
export FUNCMAP_ASSETS=my_assets
python training/train.py --out my_runs/
```

[`training/README.md`](training/README.md) explains the file formats with an example, what each training stage
does, and how to test an installation in 25 minutes (`--quick`).

## Limits

- **Scope.** The corpus is 146 screens in T cells: 95 human, 40 mouse and 11 rat (one study). Most are CRISPR
  knockout screens (103); 9 are CRISPRa, 3 CRISPRi and 31 knock-in or overexpression (15 independent
  experiments of one knock-in study, stored as 30 screens, and one overexpression screen). Other cell types
  and other kinds of screen are outside what the model has seen.
- **CRISPRa and overexpression screens.** These are hard to predict, because few studies in the corpus use
  these modalities.
- **Genes.** Predictions are made for genes that at least one prior screen measured (about 21,000 for human).
- **Reproducibility.** GPU inference is not bit-identical between runs; rankings agree to a rank correlation
  above 0.9999.
- **Your own corpus study.** If `study` is the name of a study in the corpus, that study's screens are not used
  as prior data. The weights were still trained on it.

## What is in this repository

```
funcmap/            the package and command line
  _upstream/        the research modules of the published model, vendored as run (see PROVENANCE.json)
examples/           a worked example for prediction, and a screen to add to the database
benchmark/          scores of the five-run benchmark and the summary script
training/           how the released weights were trained, and how to train and use your own
tests/              unit tests: `pip install -e ".[test]"`, then `pytest`; with `FUNCMAP_ASSETS` set, the checks against the real files run too
MODEL_CARD.md       model card (the README of the Hugging Face model repository)
DATA_CARD.md        data card (the README of the Hugging Face data repository)
```

The assets folder holds the prior-screen database (`corpus/`), gene-evidence features and stored screen
encodings (`features/`), the weights (`weights/`) and the text encoder (`text_encoder/`).

## Citation

> Mao, Y., Dann, E., Zou, J., Zhang, H., Wu, S., Lee, B. S., Hartman, A., Choi, Y., Marson, A.,
> Roth, T. & Zou, J. Predicting T Cell Functions Beyond the Transcriptome. Preprint (2026).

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

Correspondence: James Zou (jamesz@stanford.edu) and Theo Roth (troth@stanford.edu). For questions about the
code, please open an issue.

## Licence

| What | Licence |
|---|---|
| Code in this repository | MIT ([`LICENSE`](../LICENSE)) |
| FuncMap weights (adapters and heads) | MIT |
| NVIDIA Kumo Tabular base weights (downloaded separately) | OpenMDW 1.1, from NVIDIA |
| `NeuML/pubmedbert-base-embeddings` text encoder (downloaded separately) | Apache 2.0, from its authors |
| Prior-screen database and gene features | CC BY 4.0; please also cite the original studies (see the data card, [`DATA_CARD.md`](DATA_CARD.md)) |
