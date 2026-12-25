# Curation benchmark

Eleven published T-cell CRISPR screen studies, a hand-curated reference of the screens each one
reports, a scorer, and the comparison published in the paper (Figure 2d,e): the curator agent
against two general-purpose agents.

- [What is here](#what-is-here)
- [Reproduce the published tables (no API calls)](#reproduce-the-published-tables-no-api-calls)
- [Run the curator on the benchmark](#run-the-curator-on-the-benchmark)
- [Get the study inputs](#get-the-study-inputs)
- [The reference](#the-reference)
- [How a run is scored](#how-a-run-is-scored)
- [Benchmark another system](#benchmark-another-system)
- [The two baseline arms](#the-two-baseline-arms)
- [What the benchmark does not measure](#what-the-benchmark-does-not-measure)

## What is here

| path | what it is |
|---|---|
| `groundtruth/` | the reference: 127 readout records in 55 screens from 11 studies |
| `studies/<study>/SOURCES.md` | the input files of each study, with size and SHA-256, and where they come from |
| `studies/carnevale/`, `studies/henriksson/` | the two openly licensed (CC BY) studies, complete |
| `studies/manifest.tsv` | every input file of every study: size, SHA-256, direct link where one exists |
| `prepare_studies.py` | checks the inputs you have, and downloads the ones with a direct link |
| `run_benchmark.sh` | curates studies with the curator, scores them, prints the comparison |
| `config.yaml` | study → inputs and reference, read by the scorer |
| `scoring/` | the scorer (`score_run.py` is the entry point; `GRADING.md` defines the grades) |
| `compare.py` | pooled metrics, bootstrap intervals and paired tests; regenerates the published tables |
| `published/` | per-study statistics of the three published arms, and the tables computed from them |
| `baselines/` | the two general-purpose agents of the comparison |

## Reproduce the published tables (no API calls)

```bash
python benchmark/compare.py
```

This recomputes Tables 1 to 3 of [`published/FINAL_COMPARISON.md`](published/FINAL_COMPARISON.md)
from [`published/figure2_per_study.json`](published/figure2_per_study.json), which holds each
arm's per-study counts, per-field scores and cost. It needs only the Python standard library.

| 10 studies | Curator | Claude Opus 4.8 | GPT-5.5 |
|---|---|---|---|
| Micro-averaged F1 | 0.915 (0.891–0.963) | 0.814 (0.650–0.867) | 0.459 (0.364–0.864) |
| Micro-averaged precision | 0.911 | 0.771 | 0.315 |
| Micro-averaged recall | 0.919 | 0.862 | 0.843 |
| Exact field accuracy | 0.980 | 0.953 | 0.937 |
| Cost per study (USD) | 2.00 | 8.39 | 2.84 |

## Run the curator on the benchmark

Install first (`./setup.sh` in the `curation/` folder) and put your keys in
`~/.immune_screen_keys.sh` (see `secrets.example.sh`). The published configuration needs
`OPENAI_API_KEY` for the agent and `ANTHROPIC_API_KEY` for the judge.

```bash
python benchmark/prepare_studies.py                 # which studies have their inputs?
bash benchmark/run_benchmark.sh carnevale henriksson   # the two studies that ship here
bash benchmark/run_benchmark.sh                     # the 10 studies of the published comparison
```

The runner curates each study, scores it, and prints your run beside the published one:
pooled metrics with intervals, then one line per study. Runs go to
`benchmark/runs/<RUN_TAG>/<study>/`, scores to `benchmark/runs/<RUN_TAG>/scores/<study>/`, and
the full tables to `benchmark/runs/<RUN_TAG>/comparison.md`.

`PRESET=paper` (the default) is the published configuration, called "Curator v16" in the
tables:

```bash
export CURATOR_RESOLVE_MODEL=gpt-5.5 CURATOR_RESOLVE_EFFORT=low
curator run --backend openai --v3 --metadata-model gpt-5.5 \
            --brief prompts/brief_v16.md --scope pooled --audit \
            --sources <study>/sources --manuscript <study>/manuscript.md --out <run dir>
```

`gpt-5.5` runs the orchestrator, the metadata sub-agents and gene resolution;
`prompts/brief_v16.md` is the frozen orchestrator brief; `--scope pooled` limits the run to
pooled screens, which is the scope the reference was curated with (the agent's default scope
also admits arrayed screens, which the reference does not contain). A study costs about $1 to $7 and takes
5 to 40 minutes. All settings are listed at the top of [`run_benchmark.sh`](run_benchmark.sh).

**Expect your numbers to differ from the published ones.** Each published arm is one run per
study, the models are not deterministic, and a single study's F1 moves by up to 0.2 between runs
of the same configuration. Read a pooled difference below about 0.03 as run-to-run noise.

**What a fresh run gave us.** A clean clone of this repository, run once on the 10 studies on
2026-11-17, reached a micro-averaged F1 of 0.920 (95% interval 0.896–0.964) against the published
0.915 (0.891–0.963); precision 0.912 against 0.911, recall 0.928 against 0.919, exact field
accuracy 0.984 against 0.980. Nine of the ten studies were within 0.03 of their published F1.
[`published/RELEASE_CHECK.md`](published/RELEASE_CHECK.md) has the per-study table, and the same
run at the agent's default scope.

## Get the study inputs

Each study has two inputs: `manuscript.md` (the article's full text) and `sources/` (its
supplementary tables). Two studies are openly licensed and are in this repository in full.
The other nine are not redistributed: obtain their files yourself, under the terms that apply
to you, and put them in `benchmark/studies/<study>/` under the names in that study's
`SOURCES.md`.

```bash
python benchmark/prepare_studies.py --fetch         # downloads the files that have a direct link
python benchmark/prepare_studies.py                 # reports what is still missing or different
```

- **Supplementary tables.** 29 of the 40 supplementary files of the nine studies have a direct link on the
  publisher's content server and are downloaded and checksum-verified by `--fetch`. The rest
  (the Science and Science Translational Medicine supplements, and a few renamed files) are
  listed with the page to get them from.
- **The article text.** `manuscript.md` is never downloaded. Make it from the article you have
  access to, for example with `retrieval-agent convert-pdf` (`./setup.sh --all`), or put the
  PDF in place and edit the `manuscript` path of that study in `config.yaml`: `curator run`
  reads `.pdf` directly. The SHA-256 in `SOURCES.md` identifies the exact text the benchmark
  used. Another conversion of the same article is a legitimate input, but it is not that text,
  so expect small differences.
- **Elsewhere on disk.** Set `BENCH_STUDIES=/path/to/studies` to keep the study folders outside
  the repository.
- **Large files.** Two shipped files exceed 100 MB and are stored with Git LFS. If
  `prepare_studies.py` reports an LFS pointer, run `git lfs install && git lfs pull`.

## The reference

`groundtruth/tcell_screen_metadata_MUST_v0.2.0.csv` has one row per **readout record**: one
screen (one library in one cellular system under one design) measured by one readout. Its 66
schema columns are the fields of [`SCHEMA.md`](../SCHEMA.md) 0.2.0, followed by three
provenance columns (`_study`, `_source_rows`, `_unresolved`). `groundtruth/per_study/<study>.tsv`
is the same table split by study, without the provenance columns; the scorer reads these.

| study | screens | readout records |
|---|---:|---:|
| belk | 7 | 14 |
| blaeschke | 16 | 60 |
| carnevale | 6 | 6 |
| freimer | 3 | 4 |
| garcia | 1 | 1 |
| goodman | 6 | 14 |
| henriksson | 3 | 5 |
| legut | 2 | 2 |
| roth | 2 | 6 |
| schmidt | 3 | 9 |
| shifrut | 6 | 6 |
| **all 11** | **55** | **127** |
| the 10 of the published comparison | 49 | 113 |

- **Metadata only.** The reference records what each screen is, not its per-gene results: the
  target and effect-value columns are empty by design.
- **Scope.** Pooled functional screens with at least 10 targets. Arrayed, single-cell and
  below-floor experiments were excluded and are listed, with the reason, in
  `groundtruth/EXCLUDED_below_floor.csv`.
- **One record per published result set.** A condition, timepoint or challenge that has its own
  per-target results in the supplement is its own record.
- **Checks.** `groundtruth/VALIDATION.md` reports the vocabulary, format and key checks (no
  problems) and the mandatory cells that are deliberately empty.
- **Goodman.** It is in the reference and can be run (`run_benchmark.sh all`), but is not in the
  published tables: its three proliferation sorts are deposited twice under different names and
  it publishes no per-target table, so duplicate records cannot be detected from the data.
  Including it gives a Curator F1 of 0.867.

## How a run is scored

```bash
python benchmark/scoring/score_run.py --run <run dir> --study <study> --out <score dir> \
    --scorer v4 --judge --judge-models claude-sonnet-5-5
```

1. **Export.** A `curator run` directory is exported to the flat contract of
   [`scoring/OUTPUT_FORMAT.md`](scoring/OUTPUT_FORMAT.md): `screens.csv`, one row per readout
   record with the schema's field names, and `effects.csv`.
2. **Align.** Emitted records are matched one-to-one to reference records of the same study.
3. **Score each field of each matched pair** by its class:
   - closed-vocabulary, ontology, numeric and identifier fields by exact match;
   - free-text fields by an LLM judge (`claude-sonnet-5-5` for the published numbers) that is
     given the curated value, the reference value and the whole paper, and returns
     `equivalent`, `overspecified`, `underspecified`, `contradicted` or `unsupported`;
   - derived fields (computed, not read from the paper) separately, outside the accuracy
     denominators.
4. **Pool.**
   - **Micro-averaged precision, recall, F1** are over field slots. True positives are the
     credit earned on matched records; the slots of reference records that were never matched
     are false negatives; the slots of extra emitted records are false positives. A fabricated
     screen costs precision and a missed one costs recall.
   - **Exact field accuracy** is over all exact-match field instances.
   - **Descriptive field conformance** scores `equivalent` and `overspecified` as 1,
     `underspecified` by the fraction of the reference's content recovered, everything else 0.
   - **Descriptive field information recovery** scores `underspecified` as 1 as well.
   - **Cost per study** is the API spend the run reported.

Judge verdicts are cached in `benchmark/runs/judge_cache.jsonl`, so re-scoring is free and
repeatable. `--scorer v4` is the scorer of the published numbers; `v1` to `v3` are its earlier
versions, kept so that older scores can be recomputed. [`scoring/GRADING.md`](scoring/GRADING.md)
is the original specification, and the later corrections are documented where they are
implemented, in `scoring/score.py` and `scoring/evaluate_run.py`.

`compare.py` then pools the per-study scores, bootstraps over studies and runs the paired tests.

## Benchmark another system

Give your system each study's `manuscript.md` and `sources/`, and the schema
([`SCHEMA.md`](../SCHEMA.md)). Have it write `screens.csv` (and optionally `effects.csv`) in the
format of [`scoring/OUTPUT_FORMAT.md`](scoring/OUTPUT_FORMAT.md) into one folder per study, then
score that folder as above: `score_run.py` scores a folder that already holds `screens.csv` as
it is. Put the scores in `benchmark/runs/<tag>/scores/<study>/` and `compare.py --run-tag <tag>`
reports them beside the published arms.

Keep the reference away from the system under test: stage a copy of the inputs outside the
repository, as the baseline arms do.

## The two baseline arms

`baselines/run_baselines.py` runs the two general-purpose agents of the published comparison:
`claude-opus-4-8` and `gpt-5.5`, each in the same plain tool loop (bash, read, write, edit, glob,
grep, plus a `delegate` tool for fan-out), with a prompt that requires reading the whole
manuscript and every row of every table, and with prompt caching enabled. Its header lists
the conditions and how to score the output.

```bash
export BENCH_WORK=/somewhere/outside/the/repository      # blinded workspaces go here
python benchmark/baselines/run_baselines.py claude_matched,gpt belk,roth
```

With caching enabled the two arms cost about $2.8 per study (Opus) and $1.2 (GPT-5.5); both
cache about 89% of their input tokens. The published runs of 2026-10-15 instead ran these
arms with caching disabled while the Curator kept its own, and cost $8.4 and $1.6 billed
($2.8 for GPT-5.5 with every input token priced uncached); that condition and its code are
gone, and `published/figure2_per_study.json` keeps all three cost bases. Per-study costs,
token counts and cache shares: `published/matched_cache_rerun.json`. The price tables inside
the two arm modules are placeholders, so price the token counts yourself.

## What the benchmark does not measure

- **Effect values.** The reference holds no per-gene effect sizes, so the benchmark scores
  metadata. The curator checks every effect value it writes against the source row it came
  from, which is a provenance check, not agreement with an expert effect-size standard.
- **Run-to-run variance.** One run per arm per study; see the note above.
- **One study is not blind for the curator.** The benchmarked orchestrator brief
  (`agent/curator/prompts/brief_v16.md`, section 9) uses Schmidt 2022 as its worked example and
  quotes that study's reference curation; the baselines were not given it. Without Schmidt the
  comparison is unchanged: on the other nine studies the F1 is 0.915 for the curator, 0.817 for
  Claude Opus 4.8 and 0.444 for GPT-5.5, and the curator is ahead in 9 of 9 and 8 of 9 studies
  (exact one-sided Wilcoxon p = 0.002 and 0.006).
- **Generalisation beyond these papers.** The agent's instructions and checks were developed
  against these same eleven studies: successive versions were diagnosed on their failures here,
  and the reference was corrected over the same period. The two baselines were run with a fixed
  prompt. The comparison is therefore in-sample for the curator, and performance on unseen
  studies is not measured by this benchmark.
- **A second judge.** Free-text fields were graded by one model.
