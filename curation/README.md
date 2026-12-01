
# Immune Screen Standardization

**A metadata standard for CRISPR screens in immune cells, an LLM agent that curates published
screens into it, and a benchmark of 11 published studies that measures how well it does.**

This folder is one part of the `TFuncDB` repository; FuncMap and the released database are
described in the [top-level README](../README.md).

Give the curator agent a paper and its supplementary tables. It works out which screens the
paper contains, fills in every field of the schema with a supporting quote for each value, maps
every gene to Ensembl, and writes a queryable database of screens and per-gene effect sizes.

![Overview of the CRISPR screen metadata schema: a pooled screen workflow (donors & cells → pooled gRNA library → CRISPR perturbation → culture & selection → phenotypic readout → effect-size analysis) mapped to the schema blocks cellular_system, target, intervention, assay, phenotype, and effect, all wrapped by screen-level metadata](crispr_schema_figure.svg)

- [What is in this repository](#what-is-in-this-repository)
- [1. Install](#1-install)
- [2. Reproduce the benchmark](#2-reproduce-the-benchmark)
- [3. Curate your own studies](#3-curate-your-own-studies)
- [Published results](#published-results)
- [The full pipeline](#the-full-pipeline-discovery--retrieval--curation)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License](#license)

## What is in this repository

|                                               |                                                                                                                                                                                                                                                                                                               |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **[`SCHEMA.md`](SCHEMA.md)**           | The metadata standard (version 0.2.0): seven blocks (`screen`, `cellular_system`, `intervention`, `assay`, `phenotype`, `target`, `effect`), with each field's required-ness, type and closed vocabulary. The agent reads it at run time, so editing the schema changes what the agent curates. |
| **[`agent/curator/`](agent/curator/)** | **The curation agent.** One study in, one schema-conformant database out.                                                                                                                                                                                                                               |
| **[`benchmark/`](benchmark/)**         | **The benchmark**: a hand-curated reference for 11 published T-cell screen studies (127 readout records in 55 screens), a scorer, the published comparison against two general-purpose agents, and a one-command runner.                                                                                |
| [`agent/retrieval/`](agent/retrieval/)       | Fetches a known study (DOI or PMID) with its openly accessible supplements. Optional.                                                                                                                                                                                                                         |
| [`agent/discovery/`](agent/discovery/)       | Finds candidate studies in PubMed, Europe PMC and OpenAlex. Optional.                                                                                                                                                                                                                                         |

## 1. Install

You need Linux or macOS with **Python ≥ 3.10** (we used 3.12) and internet access, for the
model APIs and for [mygene.info](https://mygene.info), which maps gene symbols to Ensembl IDs.

```bash
git clone <repository URL> TFuncDB
cd TFuncDB/curation
git lfs install && git lfs pull      # 2 large benchmark files (https://git-lfs.com)
./setup.sh                           # creates .venv/, installs the curator, runs its tests
```

`setup.sh` ends by running the curator's offline tests and printing the result (`141 passed`),
followed by the next steps. `./setup.sh --all` also installs the retrieval and discovery
agents; retrieval needs Docling, which pulls in PyTorch (several GB).

Add your API keys once. The key file lives outside the repository, so it cannot be committed by
accident:

```bash
cp secrets.example.sh ~/.immune_screen_keys.sh
chmod 600 ~/.immune_screen_keys.sh
nano ~/.immune_screen_keys.sh        # replace REPLACE_ME
```

| key                   | needed for                                                                                                        |
| --------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`    | the curator's default backend (`gpt-5.5`), which is also the backend benchmarked in the paper                   |
| `ANTHROPIC_API_KEY` | the benchmark's judge; the discovery and retrieval agents' model stages; the curator with `--backend anthropic` |

In every new shell, `source agent/curator/env.sh` activates the environment, loads your keys and
moves you into `agent/curator/`. `benchmark/run_benchmark.sh` does this for you.

## 2. Reproduce the benchmark

**The published tables, with no API calls:**

```bash
python benchmark/compare.py
```

**A fresh run of the curator**, in the configuration of the paper, scored and printed beside the
published result:

```bash
python benchmark/prepare_studies.py                    # which studies have their inputs?
bash benchmark/run_benchmark.sh carnevale henriksson   # the two studies that ship here (~$4)
bash benchmark/run_benchmark.sh                        # all 10 studies of the published comparison
```

Two of the eleven studies are openly licensed and are included in full. The other nine are not
redistributed: [`benchmark/README.md`](benchmark/README.md#get-the-study-inputs) explains how to
obtain their inputs, most of which `prepare_studies.py --fetch` downloads for you.

[`benchmark/README.md`](benchmark/README.md) has the rest: the reference, how a run is scored,
every setting, how to benchmark a different system on the same inputs, and the two baseline
arms.

## 3. Curate your own studies

### Get the inputs

The curator needs **one manuscript** (`.pdf`, `.md` or `.txt`) and **one folder of supplementary
tables** (`.xlsx`, `.xls`, `.csv`, `.tsv`).

- **By hand.** Download the article and its supplementary tables from the journal, and put the
  tables in one folder. There is no need to pick out the screen tables: the agent finds them
  and ignores sgRNA sequences, primer lists and the like.
- **From a DOI**, with the retrieval agent (needs `./setup.sh --all`):

  ```bash
  source agent/retrieval/scripts/setup_env.sh
  export RETRIEVAL_AGENT_EMAIL=you@example.edu
  retrieval-agent retrieve --doi 10.1016/j.cell.2018.11.044     # -> outputs/manifests/<study_id>.json
  source ../curator/env.sh
  python stage_corpus.py --out runs/corpus --manifest ../retrieval/outputs/manifests/<study_id>.json
  ```

  This leaves `runs/corpus/<study_id>/` holding the tables plus `MANUSCRIPT.md|pdf`. Only openly
  accessible files are fetched. If the article itself was not fetched, add the PDF you obtained
  as `MANUSCRIPT.pdf`, and re-run `stage_corpus.py` before adding anything by hand (it rebuilds
  the folder).

### Curate

```bash
source agent/curator/env.sh
curator run \
  --sources    ~/papers/mystudy/tables/ \
  --manuscript ~/papers/mystudy/paper.pdf \
  --out        runs/mystudy
```

| configuration | command                                                                                                                                                                     | notes                                                                                                                             |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| default       | `curator run …`                                                                                                                                                          | `gpt-5.5` for every stage (OpenAI backend).                                                                                     |
| benchmarked   | add `--backend openai --v3 --metadata-model gpt-5.5 --brief prompts/brief_v16.md --scope pooled`, and `export CURATOR_RESOLVE_MODEL=gpt-5.5 CURATOR_RESOLVE_EFFORT=low` | The configuration of the published benchmark. About $2 per study. Pooled screens only, the scope of the benchmark reference.      |
| Claude        | add `--backend anthropic`                                                                                                                                                 | `claude-opus-4-8` for every stage. About $7 per study. |

- **Scope.** Functional screens with at least 10 targets, pooled or arrayed. Single-cell and
  other molecular-profiling readouts are recorded as out of scope with a reason.
- **Screens without complete effect data.** The schema makes five effect fields mandatory (log
  fold change, p-value, FDR, the control definition and the statistical test). A screen whose
  source supplies no value at all for one of them is recorded with its metadata as
  `identified_not_curated`, with the reason, and without effect rows. The column mappings stay
  in `curated.json`.
- **Exit code.** `0` finished: what was declared was built, and every effect value was traced
  to its source row. `2` a declared column mapping could not run against the files (the reason
  is printed). `3` the model provider rejected a request. `4` the database was built but the
  provenance check failed. `1` any other stop, including a run that ended without building a
  database. The code is also recorded in `run.json` (`exit_code`), and warnings that do not
  change it (for example rows that share a key) are printed at the end of the run.
- **Notes.** If something about the sources needs explaining (which sheet is which, an unusual
  gene spelling), pass it with `--notes "..."` or `--notes notes.txt`.

### Read the results

| file in `runs/mystudy/`                | what it is                                                         |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `screens.duckdb`, `tables/*.parquet` | the curated study: one table per schema block                      |
| `curated.json`                         | every field with the quote from the paper that supports it         |
| `run.json`                             | outcome, build report, the agent's plain-English summary, and cost |
| `logs/transcript.jsonl`                | every model request and response                                   |

```python
import duckdb
db = duckdb.connect("runs/mystudy/screens.duckdb", read_only=True)
db.sql("SELECT screen_id, screen_title, screen_curation_status FROM screen")
db.sql("""SELECT screen_id, readout, target_name, effect_logfc, effect_fdr
          FROM effect WHERE effect_fdr < 0.05 ORDER BY abs(effect_logfc) DESC LIMIT 20""")
```

Join keys: `screen_id` links the screen-level tables; `(screen_id, readout)` links the
readout-level tables (`assay`, `phenotype`) to `effect`; `target_id` is an Ensembl gene ID.
[`SCHEMA.md`](SCHEMA.md) defines every column.

### Many studies

Put each study in its own folder under `agent/curator/runs/corpus/` (by hand or with
`stage_corpus.py`), then submit one Slurm array task per study. Finished studies are skipped,
so resubmitting is safe:

```bash
source agent/curator/env.sh && mkdir -p runs/slurm
N=$(ls -d runs/corpus/*/ | wc -l)
sbatch -p <partition> --array=0-$((N-1))%4 curate_array.sbatch
```

`python audit_corpus.py --runs runs/corpus_out --schema ../../SCHEMA.md --out runs/audit` then
checks the finished runs against the schema.

## Published results

Ten of the benchmark studies, one run per study, scored against the reference
([`benchmark/published/FINAL_COMPARISON.md`](benchmark/published/FINAL_COMPARISON.md) has the
intervals and the paired tests):

|                                          |         Curator | Claude Opus 4.8 tool loop | GPT-5.5 tool loop |
| ---------------------------------------- | --------------: | ------------------------: | ----------------: |
| Micro-averaged F1                        | **0.915** |                     0.814 |             0.459 |
| Micro-averaged precision                 | **0.911** |                     0.771 |             0.315 |
| Micro-averaged recall                    | **0.919** |                     0.862 |             0.843 |
| Exact (closed-vocabulary) field accuracy | **0.980** |                     0.953 |             0.937 |
| Cost per study (USD)                     |  **2.00** |                      8.39 |              2.84 |

- **The curator's advantage is mostly precision.** It finds the screens a paper reports without
  adding records the reference does not have. The general-purpose agents also record arrayed and
  single-cell experiments, which this benchmark puts out of scope.
- **These numbers measure metadata**, not per-gene effect values, and each arm was run once per
  study. [What the benchmark does not measure](benchmark/README.md#what-the-benchmark-does-not-measure)
  lists the limits.

## The full pipeline: discovery → retrieval → curation

```
discovery-agent run        ranked candidate studies                 agent/discovery/outputs/candidates/
        │
retrieval-agent retrieve   one study: paper + open supplements      agent/retrieval/outputs/manifests/<id>.json
        │
stage_corpus.py            manuscript + tables folder per study     agent/curator/runs/corpus/<id>/
        │
curator run                curated, schema-conformant database      agent/curator/runs/corpus_out/<id>/screens.duckdb
```

Each stage reads the previous stage's files from disk, so you can start at any point. Each
package README has the full options: [curator](agent/curator/README.md),
[retrieval](agent/retrieval/README.md), [discovery](agent/discovery/README.md).

## Troubleshooting

**`curator env: no virtual environment at …`.** Run `./setup.sh` from the `curation/` folder first.
If the venv is elsewhere, set `CURATOR_VENV`.

**`OPENAI_API_KEY=MISSING` or `ANTHROPIC_API_KEY=MISSING`.** Create `~/.immune_screen_keys.sh` as in [Install](#1-install),
or `export` the key in the shell. Point `CURATOR_KEYS_FILE` at another file to use a different
path.

**A Carnevale run fails, or an `.xlsx`/`.zip` under `benchmark/studies/` is ~130 bytes.** These
are Git LFS pointers. Run `git lfs install && git lfs pull`.

**Python comes from an environment module (HPC clusters).** Put the `module load` lines in
`agent/curator/env.local.sh`, which `setup.sh` and `env.sh` source first; there is a worked
example in [`agent/curator/env.local.sh.example`](agent/curator/env.local.sh.example). Then run
`PYTHON=python3.12 ./setup.sh`, and keep the venv on storage that is not purged.

**`pip` tries to compile numpy or pandas and fails** (older Linux, glibc < 2.28). `setup.sh`
installs prebuilt wheels first. If it still fails, install the pinned versions:
`.venv/bin/pip install --prefer-binary -r agent/curator/requirements.txt`.

**`BUILD INCOMPLETE — N unresolved mapping(s)` and exit code 2.** A declared column mapping does
not run against the real files. The message names the field, file and column. Explain the
sources with `--notes` and rerun.

**A screen has no effect rows.** Look at `screen_not_curated_reason` in the `screen` table: the
source did not supply one of the five mandatory effect fields, or publishes no per-target table.

**Two runs of the same study give different screen or readout counts.** Runs are not
deterministic, and where the schema does not settle how to group conditions into readouts, they
can differ. See [Known limitations](agent/curator/README.md#known-limitations).

**Tests.** These are offline and make no API calls:

```bash
source agent/curator/env.sh && python -m pytest tests -q
(cd agent/<pkg> && ../../.venv/bin/python -m pytest tests -q -m "not integration")   # after ./setup.sh --all
```

## Repository layout

```
SCHEMA.md                     the metadata standard
setup.sh                      one-command install
secrets.example.sh            API-key template → copy to ~/.immune_screen_keys.sh
benchmark/                    the curation benchmark
  groundtruth/                  the reference, per-study splits, validation report
  studies/<study>/              SOURCES.md for every study; the two CC BY studies in full
  prepare_studies.py            check / download study inputs
  run_benchmark.sh              curate + score + compare
  scoring/                      the scorer
  compare.py, published/        statistics; the published per-study results and tables
  baselines/                    the two general-purpose agents of the comparison
agent/
  curator/                    the curation agent
    curator/                    package: brain.py (orchestrator), agents/, schema.py, sources.py,
                                mappings.py, genes.py, db.py, verify.py, llm.py, llm_openai.py
    prompts/brief_v16.md        the orchestrator brief of the benchmarked configuration
    stage_corpus.py             retrieval output → curator input folders
    curate_array.sbatch         many studies on Slurm
    audit_corpus.py             schema checks over finished runs
  retrieval/  discovery/      upstream agents (fetch studies, find studies)
```

Run outputs and databases are not included.

## Citation

If you use the schema, the agent or the benchmark, please cite:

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

[`CITATION.cff`](../CITATION.cff) holds the same reference in machine-readable form. Correspondence:
James Zou (jamesz@stanford.edu) and Theo Roth (troth@stanford.edu). For questions about the
code, please open an issue.

## License

| what                                                                                                                                        | licence                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| the code, [`SCHEMA.md`](SCHEMA.md), and the documentation                                                                                  | [MIT](LICENSE)                                                                                  |
| the benchmark reference (`benchmark/groundtruth/`) and the published per-study results (`benchmark/published/`), which are our own work | [MIT](LICENSE)                                                                                  |
| `benchmark/studies/carnevale/` and `benchmark/studies/henriksson/`: the articles and their supplementary files                          | CC BY 4.0, © their authors; see each folder's `SOURCES.md`. Not covered by the MIT licence. |
| the other nine benchmark studies                                                                                                            | not included; `SOURCES.md` lists where to obtain them                                        |

The reference contains short field values and study titles taken from the cited publications as
facts about those studies.
