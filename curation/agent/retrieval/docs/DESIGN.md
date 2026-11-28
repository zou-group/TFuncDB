# Retrieval asset layer — design

This document describes the **asset layer** (`retrieval_agent.assets`), which generalizes the
original "supplement" pipeline into a model of *paper-associated research assets* and produces a
machine-readable **retrieval manifest** for downstream extraction/curation.

The retrieval command now performs a Paperclip preflight immediately after study resolution, before
live publisher enumeration/fetching. The asset layer then consumes those Paperclip assets plus the
legacy output **plus** new resolvers, merges everything into deduplicated, validated,
evidence-backed assets, and writes a `RetrievalManifest`.

---

## 1. Vocabulary: article / version / asset / supplement / accession / repository

| Term | Meaning | Model |
|---|---|---|
| **Article** | The work being retrieved, identified by DOI/PMID/PMCID. | `CanonicalStudyRecord` (`study_id`) |
| **Version** | One *resolvable* instance of the work: published, accepted/author manuscript, preprint, corrected. Different versions can carry different assets. | `ArticleVersion` |
| **Asset** | Any retrievable artifact associated with the article — the umbrella concept. | `ResearchAsset` |
| **Supplement** | An asset that is a supplementary file (`asset_type` ∈ `supplement`, `source_data`, `extended_data`, …). A *subtype* of asset, not the whole world. | `ResearchAsset` |
| **Accession** | A pointer into a data archive (GEO/SRA/BioProject/EGA/PRIDE/dbGaP/…). An asset whose `file_type="accession"`. | `ResearchAsset` (`accession` set) |
| **Repository** | A code/data/protocol repository (GitHub, Zenodo, Figshare, Dryad, OSF, protocols.io). An asset whose `file_type="repository"`. | `ResearchAsset` |

`ResearchAsset` (see `assets/models.py`) carries: `asset_id`, `parent_article_id`, `label`,
`title`, `asset_type` (controlled vocab), `url`, `source`, `version_id`/`version_type`,
`file_type`, `accession`, `access_status`, `license`, `checksum`, `size_bytes`, `local_path`,
`confidence`, `evidence[]`, `mirror_urls[]`, plus validation + normalized-key fields.

**Versions are never silently merged.** A supplement found only on a preprint is tagged
`version_type="preprint"`; published assets get the published `version_id`. See
`AssetPipeline._build_versions`.

---

## 2. The resolution waterfall

`AssetPipeline.run` (`assets/pipeline.py`) collects candidates from resolvers in order of
authority — cheap/structured first, generic fallback last:

1. **Paperclip corpus** (`assets/paperclip_source.py`) — first fallback after study resolution:
   if the paper is present in the pre-ingested PMC OA / NIHMS corpus, collect real figure bytes
   and supplement inventory pointers before trying live publisher routes. A miss or missing CLI
   is a no-op and the rest of the waterfall continues.
2. **Legacy pipeline** — PMC OA, Crossref, GEO/SRA, Elsevier CDN (already enumerated + fetched),
   mapped to `ResearchAsset` via `assets/mapping.py`.
3. **JATS / article XML** (`assets/jats.py`) — PMC / Europe PMC `fullTextXML`:
   `<supplementary-material>`, `<media>`, `<ext-link>`, `<related-object>`, `<custom-meta>`, and
   structured sections (Data/Code Availability, Key Resources Table, STAR Methods).
4. **Accession + repository mining** (`assets/accession_miner.py`) over all text (title/abstract,
   PDF-extracted markdown, JATS sections, resolved accessions).
5. **Data-/Code-Availability parsing** (`assets/data_availability.py`).
6. **PublisherRegistry strategies** (`assets/publisher_registry.py`) — template-driven supplement
   probing (e.g. Elsevier `pii_mmc_cdn`, PLOS `plos_file_template`).
7. **Generic landing-page harvest** (`assets/harvest.py`) — embedded `ld+json`, `citation_*`
   meta, `<link rel>`, `__NEXT_DATA__` / Redux / Apollo JSON islands, supplement anchors. Optional
   headless-browser render behind `assets.enable_headless` (off by default).
8. **Unpaywall / OpenAlex** OA locations (`assets/external_oa.py`).

Every network call is guarded: a resolver that errors records a failure and is skipped; it never
aborts the run.

---

## 3. Candidate collection + evidence merging (no "first hit wins")

All resolvers contribute candidates; `assets/dedup.py::merge_candidates` then:

1. **Normalizes** label / filename / URL (`assets/normalize.py`).
2. **Groups duplicates** across mirrors via `same_asset`: identical checksum, accession, canonical
   URL, normalized filename (must have an extension), or normalized label.
3. **Merges evidence** from every source onto one asset.
4. **Picks the best download URL** by source priority (JATS/PMC > publisher API/registry > Crossref
   > landing/HTML), keeping the rest as `mirror_urls`.
5. **Scores confidence** (`confidence_from_evidence`): best source weight + corroboration across
   distinct sources + validation bonus; a validation *failure* caps confidence at 0.4.

Label equivalence: `Table S1` ≡ `Supplementary Table 1` ≡ `Supp. Table 1` → `tables1`;
`Source Data Fig. 3` → `sourcedatafigs3`; `mmc4` → `mmcs4`.

Dedup signals: canonical URL, DOI/component DOI (via URL), normalized filename, normalized label,
file size, checksum, MIME, title similarity (corroborating only).

---

## 4. Download validation

`assets/validation.py` — a URL is **not** "fetched" until its bytes validate. Checks: HTTP status,
final URL, content-type, extension, magic bytes, nonzero size, parseability (PDF/XLSX/ZIP/CSV), and
detection of HTML **login / paywall / CAPTCHA / JS-redirect / error** pages served instead of a
file. On failure it sets `validated=False`, `failure_reason`, and an asset-level `access_status`
(e.g. `requires_institution`, `requires_authorization`, `not_found`).

**Access/license is per-asset**, not per-article: a paper may have a paywalled main text, open
supplements, public GEO data, and controlled-access dbGaP/EGA sequencing. Access vocab: `open`,
`requires_institution`, `requires_free_account`, `requires_authorization`, `controlled_access`,
`embargoed`, `not_found`, `unknown`.

---

## 5. Expected inventory and gap detection

`assets/completeness.py` builds an `ExpectedInventory` of expected **labels** and **asset types**
(not just a count) from multiple sources: JATS `<supplementary-material>`, landing-page lists,
PDF/article text mentions (`Table S1`, `Data S1`, …), Data/Code Availability, and the accession
miner. Each source has an enumeration trust weight.

**Conflict handling:** if Crossref says 2 components but the HTML lists 6 supplements, the conflict
is recorded and the **richer** source sets `expected_min_count` — we never assume the smaller
source is complete.

Gaps = `expected_labels − fetched_labels` and `expected_asset_types − fetched_asset_types`. A
labelled item expected by a *strong* source (JATS tag / caption) but not retrieved is `high`
severity.

`assets/screen_checks.py` adds **domain** completeness for CRISPR / Perturb-seq / CROP-seq /
single-cell screens: it infers the modality and flags whether sgRNA library, guide-/gene-level
results, FACS/gating, phenotype table, raw accession, count matrix, MAGeCK files, sc matrix, guide
assignment, cell metadata, and code repo are present **or referenced**. Missing domain assets emit
warnings even when the generic supplement count looks complete.

---

## 6. The retrieval manifest + statuses

`assets/manifest.py::build_manifest` assembles the `RetrievalManifest`
(`outputs/manifests/{study_id}.json`): `article_id`, ids, `versions[]`, `assets[]`,
`data_availability`, `expected_inventory`, `gaps[]`, `screen_check`, `status`, `warnings[]`.

**Statuses** (`compute_status`):

| Status | Meaning |
|---|---|
| `complete` | Expectation established and met; no gaps. |
| `likely_complete` | No gaps, but no firm expectation to confirm against (or only asset-type gaps). |
| `partial` | Missing labelled supplements / high-severity gaps / domain-screen warnings. |
| `needs_manual_review` | A resolved URL failed validation (login/CAPTCHA/etc.) — a human should look. |
| `failed` | No assets resolved at all. |

---

## 7. Structured failure artifacts (active learning)

`assets/failure_artifacts.py` writes one YAML per gap / validation failure / resolver error to
`outputs/failures/` with: `publisher`, `doi`, `url`, `missing_label`, `resolver_failed`,
`candidate_links_seen`, `html_snippet_path`, `xml_snippet_path`, `failure_reason`,
`suggested_registry_update`. These are designed to be triaged into new registry entries or fixtures.

---

## 8. How to add a new PublisherRegistry entry

Edit `config/publisher_registry.yaml`, add under `publishers:`:

```yaml
my_publisher:
  match:
    doi_prefixes: ["10.xxxx"]
    host_substrings: ["example.com"]
  supplement_strategies:
    - type: pii_mmc_cdn          # or plos_file_template, or omit for HTML-only
      cdn_base: "https://cdn.example.com/..."
      mmc_max: 16
      stop_after_consecutive_misses: 2
      extensions: ["xlsx", "pdf", "zip"]
  html:
    link_hints: ["supplementary", "/download/"]
```

Matching is by DOI prefix and/or host substring. `supplement_strategies` *generate* candidate URLs
that the waterfall HEAD-probes (the registry never touches the network). To add a new strategy
*type*, extend `PublisherEntry.candidate_supplement_urls` and probe it in
`AssetPipeline._probe_descriptors`.

---

## 9. How to add a new golden fixture

1. Create `tests/golden/cases/<name>.yaml` with `study`, optional inline `http.epmc_jats` /
   `http.landing_html`, `head_200` (URLs whose HEAD returns 200), `artifacts` (each with an optional
   `file:` type — `valid_xlsx` / `valid_pdf` / `valid_zip` / `login_html`), optional `corpus`, an
   `expect` block, and a `snapshot` block.
2. Add the name to `config/golden_fixtures.yaml` under the appropriate group with
   `status: implemented`.
3. Run `pytest tests/golden -k <name>`; copy the printed status/labels/asset_types/n_assets into the
   `snapshot` block to lock it.

CI fails if an expected label/type is missing, a fetched asset fails validation unexpectedly,
duplicate assets are over-counted, an asset lacks an access status, or the snapshot drifts. Planned
(not-yet-recorded) fixtures are listed in the index and reported as skips, never silently passed.

---

## 10. Interpreting retrieval statuses (for downstream curation)

- `complete` / `likely_complete` → safe to proceed to extraction; `likely_complete` means no firm
  expectation existed (e.g. accession-only deposits).
- `partial` → some expected supplements/domain assets are missing; check `gaps[]` and `warnings[]`.
- `needs_manual_review` → at least one URL resolved to a non-file (paywall/login/CAPTCHA); see the
  failure artifacts and `mirror_urls`.
- `failed` → nothing resolved; re-check identifiers / open-access status.
