# Discovery Agent

> **Where this fits.** Step 1 of the optional pipeline *discovery → retrieval → curator*
> (see the [top-level README](../../README.md#the-full-pipeline-discovery--retrieval--curation)).
> It finds candidate studies; [`agent/retrieval`](../retrieval/) fetches one of them, and
> [`agent/curator`](../curator/) curates it. You do not need it to run the curator or the
> [benchmark](../../benchmark/).

A production-oriented **discovery pipeline** that identifies candidate studies involving
genetic perturbations or gene-focused investigations with functional phenotypic readouts in
**T-cell systems**. Its output is a **candidate-study registry** for downstream eligibility
screening — it does *not* perform full metadata curation, screen decomposition, or
summary-statistic extraction.

## Design

Hybrid **deterministic + LLM** architecture:

- **Deterministic Python** (reproducible, auditable, cheap) handles config loading, query
  planning, API calls, caching, normalization, deduplication, lexical relevance pre-scoring,
  logging, and artifact generation.
- **LLM-assisted** (optional, budget-capped) handles vocabulary expansion, query
  expansion, ambiguous relevance/duplicate resolution, and candidate rationale. Every LLM
  output is logged, versioned, and reviewable, and kept separate from curated baselines.

Deterministic baseline queries always run first. LLM query expansion is **on by default**
(`config/llm_query_expansion.yaml`) and runs when an Anthropic API key is available; without a
key, or with `enabled: false`, the run is the deterministic baseline only.

## MVP status (this build)

- **Working source adapters:** PubMed (NCBI E-utilities), Europe PMC, OpenAlex; arXiv
  (title search only, disabled for `run`).
- **Stub adapters** implementing the common interface: bioRxiv, GEO, Semantic Scholar.
- **Working pipeline:** deterministic query planning → search + caching → normalization →
  deterministic deduplication → lexical relevance pre-scoring → ranked candidate registry +
  logs + report.
- **LLM layer:** query expansion on by default (needs `ANTHROPIC_API_KEY`); the relevance
  re-ranker and the duplicate resolver are off by default. Not invoked in the smoke path.
- **Environment:** set `DISCOVERY_AGENT_EMAIL` (contact address sent to NCBI and OpenAlex) and,
  optionally, `NCBI_API_KEY` for a higher PubMed rate limit.

## Install

From the `curation/` folder, `./setup.sh --all` installs this package (with the others) into
`.venv/`. Then `source .venv/bin/activate` and run from `agent/discovery/`.

To install it on its own:

```bash
# from agent/discovery/
python -m pip install -e ".[dev]"          # core + test deps
python -m pip install -e ".[dev,llm]"      # also install the Anthropic SDK
```

Searches hit public APIs and are light, but on a shared cluster run full discoveries inside a
job rather than on a login node.

## Run

```bash
# Tiny end-to-end smoke run (few queries, few records per source)
bash scripts/run_smoke_test.sh

# or directly
discovery-agent run --smoke --sources pubmed,europe_pmc

# Larger pilot / full runs
bash scripts/run_pilot.sh
bash scripts/run_full_discovery.sh
```

### Look up a paper by exact title

Search sources directly by a known paper title (defaults to PubMed + arXiv):

```bash
discovery-agent search-title "Genome-wide CRISPR Screens in Primary Human T Cells Reveal Key Regulators of Immune Function"

# choose sources / format
discovery-agent search-title "Some paper title" --sources pubmed,europe_pmc,arxiv --json
```

Title search reuses each adapter's cached, logged search path and targets the source's title
field (PubMed `field=title`, Europe PMC `TITLE:`, arXiv `ti:`). Any source configured in
`sources.yaml` can be targeted, whether or not it is enabled for discovery `run`s.

Outputs land under [`outputs/`](./outputs):
`raw/`, `normalized/`, `candidates/`, `logs/`, `reports/`, `cache/`.

**Next step:** `outputs/candidates/candidates_<run_id>.jsonl` holds one ranked candidate per
line, and any single line is a handoff record for the retrieval agent:

```bash
sed -n 1p outputs/candidates/candidates_<run_id>.jsonl > /tmp/study.json    # the top-ranked candidate
cd ../retrieval && retrieval-agent retrieve --study-json /tmp/study.json
```

## Configuration

Editable YAML under [`config/`](./config) — vocabularies are **not** hardcoded in Python:

| File | Purpose |
|---|---|
| `concepts.yaml` | Curated T-cell / perturbation / phenotype vocabularies (versioned) |
| `sources.yaml` | Approved sources, endpoints, rate limits, enable flags |
| `query_plan.yaml` | Deterministic query families |
| `relevance_rules.yaml` | Lexical relevance feature weights and signals |
| `llm_query_expansion.yaml` | LLM model/prompt/budget config (optional features) |
| `test_seeds.yaml` | Seed studies + smoke-mode limits |
