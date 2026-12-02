# TFuncDB

Code, data and models of *Predicting T Cell Functions Beyond the Transcriptome* (Mao et al., 2026):

- **A curated database** of published functional CRISPR screens in T cells, in one metadata schema. It
  catalogues 49 studies and 137 screen records, and holds 1.24 million gene-level effects from 114 screen
  records of 38 studies (93 screens when counted with the schema's definition of a screen; Supplementary
  Table 4 of the paper).
- **The curator agent**, an LLM agent that reads a paper and its supplementary tables and writes its screens
  into that schema. There is also a benchmark of the agent against a hand-curated reference.
- **FuncMap**, a model that predicts the outcome of a pooled T-cell screen, for every gene, from as few as ten
  measured genes.

| Folder | What it holds | Paper |
|---|---|---|
| [`curation/`](curation/) | the schema ([`SCHEMA.md`](curation/SCHEMA.md)), the curator agent, the retrieval and discovery agents, and the curation benchmark | Figs 1–2 |
| [`funcmap/`](funcmap/) | the FuncMap package and command line, training scripts, examples, and the scores of the prediction benchmark | Figs 3–6 |
| [`figures/`](figures/) | one script per main figure, redrawing it from the released tables | Figs 1, 2, 4–6 |

The database, the FuncMap tables and the FuncMap weights are on Hugging Face, not in git (see [Data and
weights](#data-and-weights)).

## Quick start

Pick the part you need. Each part installs on its own.

### Query the database

To browse it without installing anything, use the interactive explorer:
https://yuncongmao.github.io/t-cell-function-corpus-site/explore.html

To query it yourself:

```bash
pip install --prefer-binary duckdb huggingface_hub    # --prefer-binary: older Linux has no wheel for the newest duckdb
hf download ymao17/TFuncDB --repo-type dataset --include "database/*" --local-dir t_cell_db
```

```python
import duckdb
db = duckdb.connect("t_cell_db/database/corpus_2026-12-02.duckdb", read_only=True)
db.sql("select * from screen limit 5").df()
```

The tables follow [`curation/SCHEMA.md`](curation/SCHEMA.md). The data card lists them with their contents.

### Predict a screen with FuncMap

Needs Python ≥ 3.11 and an NVIDIA GPU with 8 GB of memory.

```bash
git clone <repository URL> TFuncDB && cd TFuncDB/funcmap
pip install -c requirements-tested.txt -e .
pip install --no-deps -r requirements-base-model.txt
export FUNCMAP_ASSETS=$HOME/funcmap_assets && funcmap download        # about 1.7 GB
funcmap predict --screen examples/liu_tumor_abundance/screen.yaml \
                --measured examples/liu_tumor_abundance/measured.csv --out results/
```

Write your own `screen.yaml` and `measured.csv` as described in [`funcmap/README.md`](funcmap/README.md). It
also covers training and adding your own screens to the database.

### Curate a paper with the agent

Needs Python ≥ 3.10 and an OpenAI API key (`gpt-5.5`, the configuration of the published benchmark).
Anthropic models are supported with `--backend anthropic`.

```bash
cd TFuncDB/curation
./setup.sh
cp secrets.example.sh ~/.immune_screen_keys.sh && nano ~/.immune_screen_keys.sh   # your keys
source agent/curator/env.sh
curator run --sources ~/papers/mystudy/tables/ --manuscript ~/papers/mystudy/paper.pdf --out runs/mystudy
```

See [`curation/README.md`](curation/README.md) for options, cost and output.

### Reproduce the paper's numbers and figures

These commands need no API keys and no GPU:

```bash
pip install -r figures/requirements.txt     # numpy, pandas, matplotlib
python curation/benchmark/compare.py        # curation benchmark tables (Fig 2)
python funcmap/benchmark/summarize.py       # prediction benchmark summary and paired tests (Figs 4–5)
python figures/make_all.py                  # redraw Figs 1, 2, 4–6 into figures/out/
```

To rerun the curation benchmark itself (API calls, about $2 per study):
`bash curation/benchmark/run_benchmark.sh`. Retraining FuncMap (one 80 GB GPU, about three hours):
`python funcmap/training/train.py --out runs/`.

## Data and weights

| What | Where | Size |
|---|---|---|
| Curated database (DuckDB) | Hugging Face dataset [`ymao17/TFuncDB`](https://huggingface.co/datasets/ymao17/TFuncDB), folder `database/` | 78 MB |
| FuncMap model tables: screens, gene features | the same dataset repo, folders `corpus/` and `features/` | 1.1 GB |
| FuncMap weights (H) | Hugging Face model [`ymao17/funcmap`](https://huggingface.co/ymao17/funcmap) | 75 MB |

`funcmap download` fetches the model tables and the weights, plus the PubMedBERT text encoder. The base model,
NVIDIA Kumo Tabular, downloads on first use. The data card (`funcmap/DATA_CARD.md`) and the model card
(`funcmap/MODEL_CARD.md`) are the READMEs of the two Hugging Face repositories.

The database and the model tables are the audited corpus of 20 November 2026. For that audit, every screen was
checked against the full text and supplements of its publication. Figures 4–6 were computed on these tables, and
the released weights were trained on them.

## Citation

> Mao, Y., Dann, E., Zou, J., Zhang, H., Wu, S., Lee, B. S., Hartman, A., Choi, Y., Marson, A.,
> Roth, T. & Zou, J. Predicting T Cell Functions Beyond the Transcriptome. Preprint (2026).

Please also cite the original studies when you use their data; the data card lists them with DOIs.

Correspondence: James Zou (jamesz@stanford.edu) and Theo Roth (troth@stanford.edu). For questions about the
code, please open an issue.

## Licence

Code and FuncMap weights: MIT ([`LICENSE`](LICENSE)). The database and the FuncMap model tables: CC BY 4.0. Please
also cite the original studies whose results the database holds; the data card lists them. The two benchmark studies shipped in full
(`curation/benchmark/studies/carnevale`, `henriksson`) are CC BY 4.0. The base model NVIDIA Kumo Tabular
(OpenMDW 1.1) and the text encoder `NeuML/pubmedbert-base-embeddings` (Apache 2.0) are downloaded separately
under their own licences.
