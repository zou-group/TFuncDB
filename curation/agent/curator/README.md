# curator

Curates one published CRISPR screen study into a database that conforms to
[`SCHEMA.md`](../../SCHEMA.md).

Input: the manuscript (`.md`, `.txt` or `.pdf`) and a folder of supplementary tables.
Output: a DuckDB database (and Parquet tables) with one record per screen and readout, every
metadata field backed by a quote from the paper, and every per-gene effect size mapped to
Ensembl and checked against its source row.

- [Quick use](#quick-use)
- [Configurations](#configurations)
- [How it works](#how-it-works)
- [Outputs](#outputs)
- [Options](#options)
- [Results](#results)
- [Known limitations](#known-limitations)
- [Design notes](#design-notes)

## Quick use

Install once from the `curation/` folder (`./setup.sh`), then in each shell:

```bash
source agent/curator/env.sh            # activates the venv, loads your API keys, cd's here
```

Curate one of the benchmark studies that ships with the repository, Carnevale et al. (*Nature* 2022, CC BY 4.0):

```bash
curator run \
  --sources    ../../benchmark/studies/carnevale/sources \
  --manuscript ../../benchmark/studies/carnevale/manuscript.md \
  --out        runs/carnevale
```

With the default configuration a run takes about 15 minutes and costs about $2.50 ($2.26 on 2026-11-29, $2.66
on 2026-12-01). It curates the study's six pooled screens with 105,515 gene-level effects and records the
screens it cannot curate as not curated, each with its reason; how many of those it records varies between runs
(one on 2026-11-29; six on 2026-12-01, including the condition-specific comparisons and the arrayed minipool). The study's large supplementary table is stored with Git LFS: clone with `git lfs` installed, or run
`git lfs pull` (see [Troubleshooting](../../README.md#troubleshooting) in the curation README).

To run and score benchmark studies in the configuration of the paper, use
[`benchmark/run_benchmark.sh`](../../benchmark/run_benchmark.sh) (see
[`benchmark/README.md`](../../benchmark/README.md)).

For your own study, point `--sources` at a folder holding its supplementary tables and
`--manuscript` at the paper. The agent works out on its own which tables hold screen data.

## Configurations

| | command | $ / study | what it is |
|---|---|---:|---|
| **default** | `curator run` with no extra flags | ~$2 | OpenAI backend, `gpt-5.5` for the orchestrator and every sub-agent (triage, extraction, gene resolution), the built-in brief, scope = pooled and arrayed functional screens. Needs `OPENAI_API_KEY`. |
| **benchmarked** | `--backend openai --v3 --metadata-model gpt-5.5 --brief prompts/brief_v16.md --scope pooled --audit`, with `CURATOR_RESOLVE_MODEL=gpt-5.5 CURATOR_RESOLVE_EFFORT=low` | ~$2 | The configuration of the published benchmark ("Curator v16"): `gpt-5.5` for the orchestrator, the metadata sub-agents and gene resolution; the frozen orchestrator brief; pooled screens only. `benchmark/run_benchmark.sh` sets this up (`PRESET=paper`). |
| Claude | `--backend anthropic` | ~$7 | The default flow on the Anthropic backend: `claude-opus-4-8` for the orchestrator and every sub-agent. Needs `ANTHROPIC_API_KEY`. |
| v3 on Claude | `--backend anthropic --v3`, with `CURATOR_RESOLVE_MODEL=claude-sonnet-5-5 CURATOR_RESOLVE_EFFORT=low` | ~$2–4 | `claude-opus-4-8` for structure and mappings, `claude-sonnet-5-5` for metadata. Not the benchmarked configuration. |

`--v3` changes the flow: the paper is inventoried first (every screen × readout × condition,
each marked in or out of scope), the orchestrator declares the structure and the effect-column
mappings, and a cheaper model fills the metadata in batches.

## How it works

```
orchestrator — SCHEMA.md + manuscript in its cached system prompt
  ├─ inventory_screens   (v3) every screen × readout × condition the paper describes,
  │                      each marked in or out of scope; finish refuses until all are accounted for
  ├─ run_triage          lists every sheet of every supplementary file
  ├─ read_table / query_table / read_rows / sheet_index / set_table_header
  │                      complete structure of a sheet; read-only SQL over every row (the query
  │                      can reach that sheet and nothing else); which row holds the header
  ├─ declare_screens     the partition into screens and readouts, and (v3) each readout's
  │                      effect-column mapping, executed against the real sheet on the spot
  ├─ curate_all / curate_screen
  │                      extraction sub-agents fill each schema block (v3: the metadata
  │                      model, batched, one shared cached prefix)
  ├─ check_must_fields / recurate_block
  │                      deterministic list of empty mandatory fields; targeted redo
  ├─ resolve_targets     gene symbol → Ensembl via mygene.info; a sub-agent classifies the residue
  ├─ build_database      deterministic; verifies every effect value against its source row
  └─ finish              refuses while any mandatory gap or in-scope screen is unaccounted for
```

Principles:

- **The schema is the only source of field names, required-ness and vocabularies.**
  `schema.py` parses `SCHEMA.md` into its seven blocks and the MUST/MAY split at run time,
  so editing the schema changes the prompts. There is no hand-copied vocabulary to drift.
- **The model decides, deterministic code executes.** The model declares *where* each value
  comes from. `mappings.py` validates every declaration against the real files before any
  row is generated, and `db.py` writes rows without interpreting anything. A mapping that
  cannot run is an error with a row count, never a silent null (exit code 2).
- **Whole sources, measured context.** The orchestrator reads the whole manuscript. A large
  table reaches it as its complete structure (every column, every distinct value of every
  low-cardinality column with counts) plus `query_table` for SQL over every row, rather than
  as a truncated sample. Stale tool results are cleared from context in batches.
- **Spend is measured and reported, not capped.** There is no dollar or token budget; the
  only limits are safety stops (200 orchestrator turns, 30 turns for gene resolution) and
  row caps on what a single tool call returns.

**Scope.** By default (`--scope functional`) the agent curates functional screens with at least
10 targets, pooled or arrayed, as [`SCHEMA.md`](../../SCHEMA.md) defines them. Single-cell,
Perturb-seq and other molecular-profiling readouts, and experiments below the target floor, are
recorded as out of scope with a reason. `--scope pooled` also puts arrayed experiments out of
scope; it is the scope the benchmark reference was curated with.

**Screens without complete effect data.** The schema's effect block makes five fields
mandatory: `effect_logfc`, `effect_pvalue`, `effect_fdr`, `effect_control_definition` and
`effect_statistical_test`. A screen whose source supplies no value at all for one of them
(typically a paper that publishes log fold changes but no per-gene p-values), or that
publishes no per-target table, is still declared: it is written with its metadata as
`identified_not_curated`, with the reason in `screen_not_curated_reason`, and without effect
rows. The column mappings stay in `curated.json`.

## Outputs

Under `--out`:

| file | what it is |
|---|---|
| `screens.duckdb` | One table per schema block: `screen`, `cellular_system`, `intervention`, `assay`, `phenotype`, `target`, `effect`. |
| `tables/*.parquet` | The same tables as Parquet. |
| `curated.json` | The declaration plus every extracted field with its evidence quote. `curator rebuild` regenerates the database from it. |
| `run.json` | Stop reason, build report (row counts, unresolved mappings, target resolution, provenance check), the orchestrator's plain-English summary, usage and cost. |
| `mapping_report.json`, `resolutions.json` | How every effect column was mapped; how every gene label was resolved. |
| `logs/transcript.jsonl` | Every request and response. `--audit` adds a complete, content-addressed trail under `logs/audit/`. |
| `evaluation.json`, `evaluation_fields.csv` | Written by `curator evaluate`. |

Gene labels with no Ensembl ID are kept with an empty `target_id`, their source spelling in
`_source_target_label` and `_target_resolution = 'unresolved'`. Only labels classified as
controls or non-genes are dropped. A combinatorial construct is one target with
`target_type = "combination"` and its component IDs joined with `|` in the source's own
order (see [Combinatorial targets](#combinatorial-targets)).

## Options

`curator run --help` lists every flag. The ones that matter:

| flag | default | |
|---|---|---|
| `--backend` | `openai` | `openai` (`gpt-5.5`) or `anthropic` (`claude-opus-4-8`); which provider runs the orchestrator and sub-agents (see `curator/llm_openai.py` for the three behaviours that differ) |
| `--v3` | off | paper-first inventory, orchestrator for structure and mappings only, a cheaper model for metadata |
| `--metadata-model` | `gpt-5.5` (OpenAI backend), `claude-sonnet-5-5` (Anthropic backend) | v3 metadata and inventory model (ignored without `--v3`) |
| `--scope` | `functional` | `functional` (pooled and arrayed screens) or `pooled` (the benchmark's scope) |
| `--effort` | `high` | orchestrator effort (`low` … `max`) |
| `--extract-effort` | `medium` | extraction sub-agent effort |
| `--brief FILE` | built-in | replace the orchestrator brief (HTML comments are stripped) |
| `--notes TEXT\|FILE` | — | a curator's note about this study's sources (see [Curator notes](#curator-notes)) |
| `--cheatsheet FILE` | — | curation cheatsheet: lessons from expert feedback on earlier studies, given to the orchestrator and extractors (`--playbook` is accepted as the earlier name) |
| `--audit` | off | full audit trail: every prompt, reply, tool call, cost and latency |
| `--table-budget` | `8000` | tokens above which a table is shown to the orchestrator as structure + `query_table` |
| `--subagent-table-budget` | `25000` | tokens of table view in every sub-agent's cached prefix |
| `--cache-ttl` | `1h` | orchestrator prompt-cache TTL |
| `--schema` | repo `SCHEMA.md` | curate against another schema revision |

Other commands: `curator rebuild` (rebuild the database from `curated.json`, no model calls;
header offsets declared during the run are restored first), `curator schema` (show how
`SCHEMA.md` parses), and `curator evaluate` (a quick field-by-field comparison with a reference
table; the benchmark uses its own scorer, [`benchmark/scoring/`](../../benchmark/scoring/)).

Exit codes of `curator run`:

| code | meaning |
|---:|---|
| 0 | finished: the declared screens were built and the provenance check passed (or the study has no screen in scope) |
| 1 | the run stopped without finishing, or finished without building a database |
| 2 | a declared column mapping could not be executed against the sources |
| 3 | the model provider rejected a request |
| 4 | the database was built, but some effect values are not in the source row they were mapped from, or the provenance check could not run |

The code is recorded in `run.json` as `exit_code`. Conditions that do not change it are printed
on stderr at the end of the run and listed under `database.problems`: effect rows that share a
`(screen, target, readout)` key, targets without a resolved identifier, and rows left out of a
malformed delimited file.

### Environment variables

| variable | default | what it does |
|---|---|---|
| `OPENAI_API_KEY` | — | required for `run` on the default (OpenAI) backend |
| `ANTHROPIC_API_KEY` | — | required for `run --backend anthropic` and for the judge in `evaluate` |
| `CURATOR_OPENAI_MODEL` | `gpt-5.5` | orchestrator and sub-agent model of the OpenAI backend (the default backend) |
| `CURATOR_MODEL` | `claude-opus-4-8` | the same for the Anthropic backend |
| `CURATOR_TRIAGE_MODEL`, `CURATOR_RESOLVE_MODEL` | the backend's model | per-stage model override (benchmarked configuration: resolve on `gpt-5.5`) |
| `CURATOR_RESOLVE_EFFORT` | `medium` | effort for the target-resolution sub-agent (benchmarked configuration: `low`) |
| `CURATOR_CONCURRENCY` | `6` | parallel sub-agent calls per study |
| `CURATOR_MAX_TOKENS` | `64000` | max output tokens per orchestrator turn |
| `CURATOR_GENE_CACHE` | `~/.cache/curator/ensembl.json` | cache of mygene.info symbol → Ensembl lookups |
| `CURATOR_VENV` | `<repo>/.venv` | virtual environment `env.sh` activates |
| `CURATOR_KEYS_FILE` | `~/.immune_screen_keys.sh` | shell file `env.sh` sources for API keys |

### Many studies

Stage one folder per study (`stage_corpus.py --manifest …` turns `retrieval-agent` output into
one), then submit a Slurm array. Each task curates one study and skips any that already
finished:

```bash
mkdir -p runs/slurm
N=$(ls -d runs/corpus/*/ | wc -l)
sbatch -p <partition> --array=0-$((N-1))%4 curate_array.sbatch
```

`CURATOR_ARGS="..."` in front of `sbatch` adds flags to every `curator run`. Afterwards,
`python audit_corpus.py --runs runs/corpus_out --schema ../../SCHEMA.md --out runs/audit`
checks the finished runs against the schema and lists what needs attention.

## Results

The benchmark and its published comparison are in [`benchmark/`](../../benchmark/):
[`benchmark/published/FINAL_COMPARISON.md`](../../benchmark/published/FINAL_COMPARISON.md) has
the tables, and `python benchmark/compare.py` regenerates them. In the benchmarked
configuration, on 10 studies and one run per study, the curator reached a micro-averaged F1 of
0.915 against 0.814 for a Claude Opus 4.8 tool loop and 0.459 for a GPT-5.5 tool loop, at
about $2 per study.

The curator's distinguishing property there is **precision**: it emits few records that the
reference does not have, while the general-purpose agents also record arrayed and single-cell
experiments that the benchmark puts out of scope.

## Known limitations

- **Runs are not deterministic.** The same study curated twice can differ in how conditions are
  grouped into readouts, and its benchmark F1 can move by up to 0.2. The effect rows are the
  same either way; the grouping differs.
- **Duplicated deposits.** When a paper deposits the same results twice under different names
  and publishes no per-target table, the duplicate records cannot be detected from the data
  (Goodman 2022 in the benchmark).
- **Malformed delimited files.** A row of a `.csv`/`.tsv` with more fields than its header
  cannot be placed in the table and is left out. The number of such rows is reported wherever
  the table is described (`sheet_index`, the table structure) and in the build's `problems`.
- **Plain-text tables.** A `.txt` file in the sources folder is not offered to the agent as a
  table; save it as `.csv` or `.tsv`. Legacy `.xls` workbooks are read (with `xlrd`).
- **Rows that share a key.** When two source labels resolve to the same gene, or a table holds
  several rows per target, effect rows collide on `(screen, target, readout)`. They are kept
  and counted (`primary_key_violations`), not merged; look at them before using the effects.
- **`curator evaluate`** is a quick comparison of one run with a reference table. Numbers you
  intend to report should come from the benchmark scorer,
  [`benchmark/scoring/`](../../benchmark/scoring/).

## Design notes

### Mappings

A per-row field says where its value comes from in a declaration the build executes and
never interprets. Three forms, all supported:

```json
{"schema_field": "effect_pvalue", "source_column": "p_value"}

{"schema_field": "effect_pvalue",
 "source": {"file": "out_screen_pval.csv"},
 "value":  {"operation": "column", "column": "il4"},
 "join":   {"left_key": "gene", "right_key": "gene", "cardinality": "one_to_one"}}

{"schema_field": "effect_pvalue",
 "value": {"operation": "choose_by_sign", "direction_column": "LFC",
           "negative_column": "neg|p-value", "positive_column": "pos|p-value",
           "zero_policy": "null"}}
```

`choose_by_sign` exists because MAGeCK-style output publishes a depleted and an enriched
statistic side by side; the value that belongs to a gene is the one from its own tail. It
selects a source column per row and never adds rows.

Every mapping is validated against the real sheets **before any row is generated**:
- the file exists, the sheet exists, and every named column exists;
- the operation and zero policy are supported;
- direction values are numeric or null;
- join keys exist, and the declared cardinality holds.

Nothing is inferred: a rule written in `note` is documentation and is never executed, and a
join key is never guessed. A mapping that cannot run is reported with the number of output
rows that depended on it. The build returns `status: "incomplete"`, `finish` refuses, and
the CLI exits 2.

`verify.py` then checks every effect value in the built database against its own source row.

A mapping can also carry a `transform` (`pow10`, `neg_pow10`) for a column stored as a log of a
p-value, and a single tail of a two-tailed source (a `neg|p-value` column beside a
`pos|p-value` column) is refused as a mapping for `effect_pvalue`: `choose_by_sign` is asked for
instead.

### Combinatorial targets

SCHEMA.md 0.2.0 curates a construct acting on — or assembled from — several genes as one
target: `target_type` `"combination"`, `target_id` the component Ensembl ids joined with `|`
**in the source's own order**. Order is identity: sorting `JDP2|MAFK|JUN` collides it with a
different construct on `(screen_id, target_id, readout)`, so nothing reorders it.

A combinatorial library reaches `agents/resolve.py` as the whole residue, because every
construct name fails a symbol lookup. `_sample` strides evenly across it, so the model sees
every family rather than one alphabetic neighbourhood. `_learn_tokens` then reads a separator
and a token→symbol map off the model's own answers, by majority vote. The rule must reproduce
the answers it came from (agreement ≥ 0.9) before it is applied to labels the model never saw,
and every expansion is checked against the identifier service. A construct with a member that
does not resolve is rejected whole, because dropping that member would curate the wrong
construct. On Takacsi-Nagy 2026 (12,282 constructs), the model classified 30 labels and the
learned rule resolved 12,219. The 33 left over were resolved in a second pass.

### Curator notes

`--notes` puts a human curator's statement about *this study's sources* (which sheet is
which, how a label is spelled, that `cJUN` means JUN) in front of the orchestrator and the
target-resolution sub-agent. It is framed as evidence about the sources, not as a curated
value or licence to depart from the schema, and is recorded verbatim in `run.json`.

### The validator is disabled

An LLM validator was measured over eleven runs: 48 verdicts, 8 of which changed a value. None
of the 8 changes improved a field's accuracy. Three made a correct value wrong (two replaced
`screen_id` with placeholder text from the schema), one filled an empty field with a wrong
value, and the rest were wrong-to-wrong or score-neutral. What replaced it is
deterministic:
- `check_must_fields` lists every empty mandatory field, together with the reason the
  extraction sub-agent gave for leaving it empty.
- `finish` refuses until each remaining gap is named with a non-empty reason.

`agents/validate.py` is kept, unwired, so the decision can be revisited.

### Things worth knowing

- **`screen_id` is computed, not extracted.** The schema defines its suffix as
  `sha1("{doi}|{screen_title}")[:12]`. Models asked for it emitted placeholder text, so
  `db.py` computes it and reports every recomputation.
- **Dense CSV tokenizes at ~1.4 characters per token**, not the ~4 of prose. Table views are
  measured with `count_tokens` rather than estimated.
- **`output_config.format` participates in the prompt-cache prefix.** Calls with different
  JSON output schemas do not share a cache entry, even when their system blocks are
  identical.
- **Request shape is fixed by Opus 4.8.** Adaptive thinking is requested explicitly. Depth is
  set with `output_config.effort` (temperature and budget parameters return 400), and
  structured output uses `output_config.format`.

## Tests

```bash
source agent/curator/env.sh && python -m pytest tests -q      # offline, no API calls
```
