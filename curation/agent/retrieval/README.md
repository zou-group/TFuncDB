# Retrieval Agent

> **Where this fits.** Step 2 of the optional pipeline *discovery → retrieval → curator*.
> Give it a DOI and it downloads the paper and its supplementary files. Then
> `agent/curator/stage_corpus.py` turns the result into the two inputs the
> [curator](../curator/) needs (a manuscript and a folder of tables). The
> [benchmark](../../benchmark/) studies are already staged, so you do not need this to run it.

A production-oriented **retrieval pipeline** that operates on an *already-known* study (a DOI,
PMID, PMCID, exact title, or a discovery-agent handoff record) and produces a complete,
auditable **study-level source inventory**: canonical identity, every linked/accession-linked
artifact, downloaded raw files with checksums and stable IDs, access/licensing records, and
Docling-converted structured text for PDFs.

It starts **after** `agent/discovery`. It does **not** do broad candidate discovery, relevance
ranking, screen decomposition, or effect-size curation. See [`docs/DESIGN.md`](./docs/DESIGN.md)
for the design.

## Pipeline

```text
study seed
  -> intake -> study resolution -> Paperclip preflight -> artifact enumeration -> access/licensing
  -> fetch -> checksums + stable IDs -> file normalization -> Docling
  -> study inventory assembly -> human + machine reports
  -> asset waterfall -> RetrievalManifest + gap report  (assets/, docs/DESIGN.md)
```

The **asset layer** (`src/retrieval_agent/assets/`) generalizes supplements into
`ResearchAsset`s and adds a resolution waterfall (Paperclip preflight → legacy mapped assets →
JATS → accession mining → PublisherRegistry → landing-page harvest → Unpaywall/OpenAlex),
candidate dedup +
evidence merge, download validation, expected-inventory/gap detection, domain (CRISPR/
single-cell) screen completeness checks, and a machine-readable `RetrievalManifest`
(`outputs/manifests/{study_id}.json`) + structured failure artifacts. See
[`docs/DESIGN.md`](./docs/DESIGN.md).

Design principles: **deterministic first**, explicit provenance, cache-aware, append-only JSONL
logs, clean adapter boundaries. Identity is content/identifier-derived, never random:

```text
study_id    = "study_"    + sha1(best_canonical_identifier)[:12]
artifact_id = "artifact_" + sha1(study_id|kind|normalized_url|label)[:12]
file_id     = "file_"     + sha256(file_bytes)[:16]
```

## MVP status (this build)

- **Resolution:** NCBI ID Converter (DOI↔PMID↔PMCID) + Europe PMC core record (metadata,
  full-text URLs, open-access/license, cross-referenced accessions); title→identifier lookup.
- **Implemented adapters:** PubMed Central / Europe PMC (full text, supplementary zip, OA
  package + PDF + license), Publisher (Crossref landing/PDF/license/preprint), GEO (record +
  deterministic supplementary archive), SRA / BioProject / BioSample (accession links).
- **Repository fetch:** mined Zenodo deposits are expanded via the Zenodo API into their
  individual files and downloaded over HTTPS (with a size guard — oversized files are recorded as
  open pointers, not pulled). Figshare/Dryad share the shape (follow-ons).
- **Fetch + normalize:** streaming download with checksums, file-type inference, archive
  unpacking (zip/tar, traversal-safe) with parent/child bookkeeping. `ftp://` URLs (e.g. PMC OA
  packages) stream via urllib where FTP egress is allowed, and degrade cleanly where it is blocked.
- **Docling:** **required by default** (`config/extraction.yaml` → `pdf.require: true`); a core
  dependency, auto-installed if missing. Emits Markdown + Docling JSON, records version. If Docling
  cannot be made available, a `retrieve` that would convert PDFs **aborts** — pass `--no-convert-pdf`
  (or set `pdf.require: false`) to run without structured-text conversion.
- **LLM asset stages (advisory):** an optional Claude-backed layer refines generic/unknown
  asset roles, plans the recovery of files the deterministic pipeline missed (open routes
  only), labels the fetched files and audits completeness. It is a *candidate producer only* — outputs flow through
  the same dedup/evidence/validation machinery and never override validated deterministic results;
  every proposal is grounded in the article text. See [LLM asset stages](#llm-asset-stages) below.

## Install

From the `curation/` folder:

```bash
./setup.sh --all                        # installs discovery, retrieval and extract into .venv/ (Docling: several GB)
source agent/retrieval/scripts/setup_env.sh
```

`setup_env.sh` activates the repository venv and loads your API keys from
`~/.immune_screen_keys.sh`. It sources `agent/curator/env.local.sh` first, which is where
cluster `module load` lines go. It also points the Docling model cache away from a small
`$HOME`, and moves you into `agent/retrieval/`. Then set a contact address (Unpaywall and
OpenAlex ask for one) and check readiness:

```bash
export RETRIEVAL_AGENT_EMAIL=you@example.edu
retrieval-agent validate        # config hash, Docling, Paperclip and LLM readiness
```

Retrieval downloads files and runs Docling on CPU, so on a shared cluster run it inside a job:

```bash
mkdir -p outputs/logs
sbatch -p <partition> scripts/run_full_retrieval.sbatch 10.1126/scitranslmed.abm1463
```

To install only this package: `python -m pip install -e ".[dev]"` from `agent/retrieval/`.

## Run

> `source scripts/setup_env.sh` must be active. With the LLM asset stages enabled (default), an
> interactive `retrieve`/`inventory` **prompts for your Anthropic API key** (hidden input, used for
> that run only — never written to disk). Press Enter to skip and run deterministically. In a
> non-interactive job, set `ANTHROPIC_API_KEY` in the environment, or the LLM stages are skipped.
> Paperclip (a separate command-line tool that serves a pre-ingested copy of the PubMed Central
> open-access corpus) is an optional extra source, **off by default** and not part of this
> repository. If you have it, set `assets.paperclip.enabled: true` in `config/extraction.yaml`;
> it is then tried first in the asset waterfall, and `retrieval-agent validate` reports whether
> the `paperclip` CLI is on `PATH`.

```bash
# Bounded end-to-end smoke run (resolve + enumerate + fetch a few files + convert)
bash scripts/run_smoke_test.sh
# or directly
retrieval-agent retrieve --smoke

# By identifier
retrieval-agent retrieve --doi 10.1016/j.cell.2018.10.024
retrieval-agent retrieve --pmcid PMC6289223
retrieval-agent retrieve --title "Genome-wide CRISPR Screens in Primary Human T Cells ..."

# From a discovery handoff record
retrieval-agent retrieve --study-json path/to/discovery_record.json

# Inventory only (resolve + enumerate + assess, no downloads)
retrieval-agent inventory --doi 10.1016/j.cell.2018.10.024

# Convert a local PDF with Docling
retrieval-agent convert-pdf --input path/to/file.pdf

# Validate config + report Docling and LLM readiness (SDK installed, key present, budgets)
retrieval-agent validate
```

Outputs land under [`outputs/`](./outputs):

```text
manifests/{study_id}.json            # machine-readable RetrievalManifest (assets + gaps + status)
inventory/{study_id}.json            # machine-readable study rollup
artifacts/{study_id}/manifest.json   # machine-readable artifact manifest
reports/{study_id}.md                # human-readable retrieval report
raw/{study_id}/...                    # downloaded source-of-truth bytes (incl. zenodo_* files)
structured_text/{study_id}/{artifact_id}.md(.docling.json)
snippets/{study_id}/llm_{stage}.json # LLM provenance (model, prompt/context hash, tokens, cache)
failures/{study_id}/...              # structured gap/validation-failure artifacts
logs/retrieval_{run_id}.jsonl        # append-only audit log
cache/                                # deterministic resolution/metadata + LLM response cache
```

## Configuration

Editable YAML under [`config/`](./config) — endpoints and rules are not hardcoded in Python:

| File | Purpose |
|---|---|
| `sources.yaml` | Resolvers + artifact adapters, endpoints, rate limits, enable flags |
| `extraction.yaml` | PDF/Docling + archive-unpacking + **asset layer** settings: `assets.paperclip`, `assets.repository_fetch` (Zenodo), and `assets.llm` (LLM stages + budgets) |
| `licensing_rules.yaml` | Access-hint and license → reuse-permission rules |
| `publisher_registry.yaml` | Per-publisher supplement-URL strategies |
| `test_seeds.yaml` | Smoke seed + bounded smoke-mode knobs |

## From retrieval to the curator

```bash
retrieval-agent retrieve --doi 10.1016/j.cell.2018.10.024          # -> outputs/manifests/<study_id>.json
source ../curator/env.sh
python stage_corpus.py --out runs/corpus --manifest ../retrieval/outputs/manifests/<study_id>.json
curator run --sources runs/corpus/<study_id> \
            --manuscript runs/corpus/<study_id>/MANUSCRIPT.* --out runs/corpus_out/<study_id>
```

Only openly accessible files are fetched. The agent identifies itself with an honest
User-Agent, sends no login cookies and uses no institutional proxy; a route that needs a
login, a subscription or a browser check is recorded as a gap in the manifest and is not
worked around. Two publisher sources are used because the files themselves are served
openly: supplementary files on the Elsevier and Springer Nature content servers (found from
the article's identifier), and figure images with captions on the Springer Nature media
server. Set `assets.supplement_fetch.enabled` / `assets.figure_fetch.enabled` to `false` in
`config/extraction.yaml` to switch either off, and check the terms that apply to you before a
large retrieval. If the article itself was not fetched, put the PDF you obtained into the
staged folder as `MANUSCRIPT.pdf`.

## LLM asset stages

The asset waterfall has an optional, advisory LLM resolver layer (`src/retrieval_agent/assets/llm/`).
It is **on by default** but only calls Claude when both the `anthropic` SDK is installed **and** an
API key is available; otherwise it gracefully no-ops, so offline runs and tests are unaffected.

Design: the LLM is just one more *candidate producer* feeding the existing dedup/evidence merge.
LLM-sourced claims carry the lowest source weight, may only refine generic/unvalidated asset types
(never override a validated deterministic type unless `assets.llm.allow_type_override`), and every
proposed identifier/quote must be grounded in the article text. Each call is cached and writes a
provenance artifact (`outputs/snippets/{study_id}/llm_{stage}.json`).

```yaml
# config/extraction.yaml  ->  assets.llm
llm:
  enabled: true            # set false to disable; off-by-graceful-skip without SDK/key anyway
  model: claude-opus-4-8
  effort: medium
  stages: [classify, extract_da, recover, expected, planner, describe, audit]
                           # wired: classify, planner, describe, audit; the other three have prompts only
  allow_type_override: false
  max_corpus_chars: 60000
  max_calls_per_run: 50         # hard budget ceilings (exceeding any one -> graceful skip)
  max_calls_per_study: 20
  max_input_tokens_per_run: 200000
  max_output_tokens_per_run: 40000
  max_usd_per_run: 10.0
```

**API key:** never put it in scripts/env files. An interactive `retrieve`/`inventory` prompts for
it (hidden input, used for that run only). For batch jobs, export `ANTHROPIC_API_KEY` in the job
script; if unset, the LLM stages are skipped and the deterministic pipeline runs unchanged.

## Tests

```bash
pytest -m "not integration"     # offline unit tests (fixtures, no live network)
pytest -m smoke                 # one end-to-end study (needs network)
```
