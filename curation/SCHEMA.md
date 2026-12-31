# CRISPR Screen Metadata Schema for Immune Cells

Version: 0.2.0

The key words "MUST", "MUST NOT", "REQUIRED", "SHALL", "SHALL NOT", "SHOULD", "SHOULD NOT", "RECOMMENDED", "NOT RECOMMENDED" "MAY", and "OPTIONAL" in this document are to be interpreted as described in [BCP 14](https://tools.ietf.org/html/bcp14), [RFC2119](https://www.rfc-editor.org/rfc/rfc2119.txt), and [RFC8174](https://www.rfc-editor.org/rfc/rfc8174.txt) when, and only when, they appear in all capitals, as shown here.

## Background {#background}

CRISPR screens have become a powerful tool for understanding gene function in immune cells. However, the lack of standardized metadata for sharing screen data leads to duplicated efforts and prevents meaningful integration across studies. This is particularly problematic given the rich phenotypic and functional information that screens can provide about cell type-specific gene function.

**This schema targets screens in immune cells specifically.** Existing screen resources — BioGRID ORCS, DepMap/Achilles, the Genomics of Drug Sensitivity in Cancer — are built around essentiality and drug-response screens in cancer cell lines, where the readout is usually proliferation or viability and the cellular context is a tumour line. Immune-cell screens differ in the ways that matter for aggregation: the cells are frequently primary and donor-derived, the phenotypes read out immune function (cytokine production, activation, exhaustion, cytotoxicity, trafficking), and the assay context — stimulation, co-culture, antigen receptor — is part of the result. Those facets are not captured in essentiality-oriented schemas, which is why this one exists. It is initially focused on T cells, with planned expansion to other immune cell types.

### Goals {#goals}

1. **Enable data aggregation**: Standardized metadata allows combining results across studies. This means aggregating not only genome-wide and other large-scale screens, but also **minipools and focused validation screens**, which are numerous and typically buried in supplementary tables. Many of the same genes are screened repeatedly across different cell systems, intervention modes, stimulation conditions, and readouts; collecting the small screens alongside the large ones is what makes that variation visible and turns a set of one-off results into a resource for asking how context-dependent a gene's effect is (see [Screen scale](#scope-scale)).
2. **Make screens findable, whether or not their effect sizes can be curated**: screen-level metadata is worth curating on its own. A great many published screens report no per-target effect sizes at all — only per-guide counts, a figure, a hit list, or nothing machine-readable — and they are consequently invisible to anyone asking whether an experiment has already been done. Curating their metadata answers that question directly: has anyone perturbed this kind of target in this cell system, under this stimulation or selection pressure, with this readout, in this organism? Today that requires reading the literature; here it is a query over `cellular_system_*`, `intervention_*`, `assay_*` and `phenotype_*`. Broad metadata coverage with narrower effect-size coverage is therefore the expected shape of this resource and a success rather than a shortfall — metadata for hundreds of studies and curated effect sizes for a subset is a substantially more useful artifact than effect sizes alone for the subset. This is what [`screen_curation_status`](#screen_curation_status) encodes: a screen recorded as `"identified_not_curated"` is a complete, findable record whose [`screen_not_curated_reason`](#screen_not_curated_reason) states why the effect sizes are absent, which both keeps a study's screen inventory complete and separates "no such screen exists" from "the screen exists and its numbers were not recoverable". Only the required fields that describe curated data fall away; the rest apply, since a screen that could not be curated still has a title, a publication, a cell system, an intervention and a readout.
3. **Be machine-readable, so that curation and harmonization can be automated**: this document is written to be parsed, not only read. Field names, required-ness, dtypes and closed vocabularies are declared in a fixed structure so that code and LLM agents can derive their behaviour from the schema itself rather than from a hand-copied transcription of it — the schema is the single source of truth, and everything downstream (extraction prompts, runtime vocabularies, validators) is generated from it. This matters because the work is only tractable when automated: the data lives in heterogeneous supplementary tables across hundreds of studies, with no shared column names, and harmonizing it by hand does not scale. Closed vocabularies are what make that automation checkable — they turn extraction into classification against a known set of values instead of free-text generation, so a curated record can be validated rather than merely trusted, and a value outside the vocabulary is a detectable error rather than a silent new category.
4. **Give data generators a reference for what to report**: the schema doubles as a reporting checklist for authors publishing a new screen. Its required fields are the elements that must be present for a screen to be comparable to another — what the effect size was computed against (`effect_control_definition`), how (`effect_statistical_test`), in which cells and from how many donors, under what stimulation and at what timepoint, with which library and intervention mode. These are cheap to state at publication time and frequently impossible to recover afterwards, at which point the screen is readable but not comparable. Authors reporting them, in the vocabularies used here, make their screen integrable on deposit rather than dependent on a later curator's inference.
5. **Support cell-type-specific gene function representations**: Structured phenotype annotations enable learning embeddings that capture gene function in specific cellular contexts
6. **Facilitate comparisons with human genetics**: Harmonized effect sizes enable comparison with GWAS/eQTL data

### Scope {#scope}

#### T cell screens only {#scope-t-cells}

**This version curates screens performed in T cells.** The fields are immune-cell-general and the intent is to widen to other immune lineages (see [Background](#background)); until then the curated corpus is T cells, so that the cell systems in it are comparable rather than a thin sample of every lineage.

- The cells the perturbation library was introduced into MUST be T cells: primary T cells of any subset (CD4+, CD8+, regulatory, γδ, naive, effector, memory), a T cell line such as Jurkat, or T cells differentiated from iPSCs — with or without an engineered antigen receptor. `cellular_system_ontology_term_id` MUST accordingly be a CL term denoting a T cell (a descendant of `"CL:0000084"`) or a CLO term for a T cell line.
- A screen performed in any other cell type — NK cells, macrophages, B cells, dendritic cells, haematopoietic stem and progenitor cells, tumour lines, non-immune cells — MUST NOT be curated. It MUST be recorded with `screen_curation_status` of `"identified_not_curated"` and a `screen_not_curated_reason` naming the cell type, so that it stays discoverable and can be curated when the scope widens.
- In a co-culture screen the cellular system is the **perturbed** population, never its co-culture partner. A tumour line the perturbed T cells were challenged with belongs in `assay_selection_pressure`; a tumour line recorded as the cellular system is either a mis-curated co-culture partner or a screen that is out of scope.

#### Gene targets only {#scope-gene-targets}

**Only genes are curated as targets in this version.**

- Every curated target MUST be a gene, or a combination of genes: `target_type` MUST be `"gene"` or `"combination"`, and `target_id` MUST be an Ensembl gene identifier or a composite of them (see [`target_id`](#target_id) and [combinatorial perturbations](#scope-combinatorial)).
- A screen whose perturbed units are not genes — enhancer or promoter tiles, variants installed by base or prime editing, non-coding RNAs, synthetic-construct variants — MUST NOT be curated as gene targets. It MUST be recorded with `screen_curation_status` of `"identified_not_curated"` and a `screen_not_curated_reason` naming the target type.
- Where a study contains both gene and non-gene arms, the gene arms MAY be curated and the non-gene arms MUST be excluded. A combinatorial construct every one of whose members is a gene is a gene target under this rule; see [combinatorial perturbations](#scope-combinatorial).

A non-gene target needs descriptive fields the [`target`](#target-(target-metadata)) block does not have — coordinates and an assembly for a regulatory element, an rsID and alleles for a variant. Curating one as a gene is therefore worse than not curating it: `target_id` holds an identifier that resolves to nothing, and `intervention_expected_mrna_effect` / `intervention_expected_protein_effect` describe a consequence the perturbation does not have. The restriction is expected to lift as those sub-schemas are added — see [Open Questions](#open-questions).

#### Gene-level, not guide-level {#scope-gene-level}

This schema describes screen results at the level of the **perturbed gene**, never the individual perturbation reagent.

- Each curated record MUST report the effect of perturbing **one target**, aggregated across whatever guides, ORFs, or constructs were used to perturb it.
- Per-guide records MUST NOT be curated as separate targets. Guide-level tables (per-sgRNA counts, per-sgRNA log-fold-changes, guide efficiency or off-target scores) are out of scope for this schema.
- Where a source publication reports only guide-level results, the guides MUST be aggregated to the target level before curation, using the aggregation the authors report where one is available.
- The reagents used MAY be described at the screen level in the `intervention` block (`intervention_library_name`, `intervention_n_guides_per_target`), which records *how* targets were perturbed without making the guide a unit of curation.

This is a deliberate boundary. Guide-level data is large, library-specific, and rarely comparable across studies; the aggregated target-level effect is the unit that supports cross-study integration, which is this schema's purpose.

#### One construct per record: combinatorial perturbations {#scope-combinatorial}

**Screens that perturb two or more genes simultaneously are in scope, as a target composed of several genes.** This lifts the blanket exclusion that stood in 0.1.0.

- Each record MUST describe the perturbation delivered by exactly **one** construct, and that construct MAY act on more than one gene. A construct acting on one gene is a `"gene"` target; a construct acting on several is a `"combination"` target.
- A `"combination"` target MUST identify every gene it acts on, in `target_id` and `target_name`, using the composite forms defined under [`target_id`](#target_id) and [`target_name`](#target_name). A combination MUST NOT be collapsed to one of its members, and MUST NOT be curated as several single-gene records.
- **Component order is part of the target's identity.** Where a library builds constructs by placing genes in distinct positions — fusion or chimera slots, a promoter-proximal and a promoter-distal cassette, a fixed vector architecture — two constructs holding the same genes in different positions are different targets and MUST keep the source's order. Component order MUST NOT be sorted or otherwise normalised: doing so collides distinct constructs on the [primary key](#unit-of-curation) and silently discards rows. Where a library is genuinely unordered (a pairwise interaction library delivering two guides with no positional meaning), the source's own order is still what is recorded, and consumers treating the target as a set do so themselves.
- A study MAY contain both single-gene and combinatorial arms. Both MAY be curated, in the same screen, and both MUST be distinguished by `target_type`.
- **A construct assembled *from* several genes is a `"combination"` of them**, as much as one acting *on* several genes: a fusion protein, a chimera, a domain-recombination library that cuts a protein family into parts and reassembles them. Its components are the genes the parts came from, in the construct's own positional order. What a record of this kind asserts is exactly what its fields say — that introducing this construct produced this effect — and nothing about the components individually. It MUST NOT be read as the three genes having been perturbed together, and a consumer that needs that distinction MUST take it from `intervention_*` and `target_is_endogenous` rather than from `target_type`, which does not encode it.
- A combinatorial screen is only in scope on the same terms as any other: its cell system, its targets and its readouts must satisfy the rest of this section. A combinatorial library over units that are not genes remains out of scope under [Gene targets only](#scope-gene-targets).

**What this does and does not represent.** An `effect_logfc` on a `"combination"` target is the measured effect of that construct, on the same footing as any other record — it is **not** an interaction or epistasis term. The schema still has no field for an interaction effect, and a record MUST NOT hold one: a genetic interaction is a derived quantity computed from a combination's effect and its members' single-gene effects, all of which are curated here as ordinary records, and it belongs to the analysis that computes it. Where a publication reports interaction scores directly and no per-construct effect size, the screen has no curatable effect and is recorded as `"identified_not_curated"`.

The 0.1.0 exclusion was representational rather than biological, and what it was waiting for — a target-set representation — is what the composite `target_id` above provides. Expressing an interaction term as a first-class field remains deferred; see [Open Questions](#open-questions).

#### Screen scale: minipools are in scope {#scope-scale}

**Small, targeted screens are in scope and are a primary motivation for this effort.** Validation minipools and other focused screens are frequently reported only as supplementary tables and are consequently scattered and hard to reuse; collecting them alongside genome-wide screens in one harmonized place is a core goal, not an edge case.

- A screen MUST perturb **at least 10 distinct targets** to be curated under this schema. Below that threshold an experiment is treated as targeted validation of individual genes rather than a screen.
- There is no upper bound and no preference for scale. A 40-gene validation minipool and a genome-wide library are equally valid curated records, and MUST be described using the same fields.
- Scale MUST NOT be inferred from the record's size. Curators SHOULD record the number of distinct targets and readouts explicitly (see `screen_n_targets` and `screen_n_phenotypes`) so that consumers can filter by scale rather than guessing from row counts.
- Consumers comparing effect sizes across screens SHOULD account for scale, since ranking statistics, normalization, and control composition differ systematically between focused and genome-wide libraries. That is a caveat for analysis, not a reason to exclude a screen from curation.

## Overview {#overview}

This schema describes metadata for CRISPR screen results at the level of a single **target × readout within one screen** — each record reports the effect of perturbing one target on one phenotypic readout, measured in one experimental context.

### Unit of curation {#unit-of-curation}

A curated **screen** is one perturbation library introduced into one cellular system by one intervention, together with the readouts measured on it. Within a screen, the unit of curation is one **target × one readout**.

A **readout** is one distinct combination of `assay_*` and `phenotype_*` values — what was measured, and under what conditions. Most screens have exactly one. A readout is not the same thing as a phenotype: two arms measuring the same `phenotype_name` under different stimulation are two readouts.

The primary key of the curated effect-size data is therefore `(screen_id, target_id, readout)`, and a curated screen MUST NOT hold two effect values for the same key. This applies to every serialization, not only the `.h5ad`: in a tabular or structured submission the readout is identified by its `assay_*` and `phenotype_*` columns jointly, and in the [AnnData representation](#data-representation) by the `.var` index. Two rows sharing a key are either duplicates, or they differ in something the record does not express — see [What makes two screens two screens](#screen-splitting).

Three terms are used throughout with fixed and distinct meanings:

- **screen** — the unit above, identified by `screen_id` and described by the `screen` metadata block.
- **record** — one `(screen_id, target_id, readout)` row of curated effect-size data.
- **study** — one publication, which MAY describe several screens. A study is not a unit of curation; study-level objects are derived artifacts (see [Data Representation](#data-representation)).

### What makes two screens two screens {#screen-splitting}

Experimental context is carried at two levels, and the level a difference falls on decides whether two experimental arms are one screen or two.

- `cellular_system_*` and `intervention_*` are **screen-constant** — one value per screen, shared by every record in it. Arms differing in cell type, organism, donor cohort, intervention mode, delivery system, or perturbation library MUST be curated as separate screens, each with its own `screen_id`.
- `assay_*` and `phenotype_*` are **per readout** — they vary along the readout axis within a screen. Arms differing only in stimulation, timing, selection pressure, culture conditions, or in what was measured MAY be curated as two readouts of one screen, counted by `screen_n_phenotypes`.

Under-splitting is the more damaging error, because it is silent: two arms folded into one screen collide on `(screen_id, target_id, readout)`, and one of the two effect values is then overwritten or dropped rather than flagged. Over-splitting is recoverable — a consumer can concatenate screens sharing a target universe or a readout — but it fragments a study's screen inventory. Curators SHOULD therefore use the readout axis wherever the schema expresses the difference, and a separate screen where it does not.

Where a difference between arms is expressible in no field of this schema, the arms MUST be curated as separate screens, with the distinguishing condition stated in `assay_description`. Two records a consumer cannot tell apart are worse than two screens they can.

## General Requirements {#general-requirements}

### Data Format {#data-format}

The canonical data format for CRISPR screen data submissions is tabular (TSV/CSV) or structured (JSON/YAML). Each row is one record as defined in [Unit of curation](#unit-of-curation) — one target × one readout within one screen. Curated screen results SHOULD additionally be serialized as an AnnData `.h5ad` object following the [Data Representation](#data-representation) below.

### Data Representation (AnnData / h5ad) {#data-representation}

The curated effect-size data for a single screen MUST be serialized as an [AnnData](https://anndata.readthedocs.io/) `.h5ad` file. The file name MUST be `{screen_id}.h5ad`, and the object MUST follow this mapping:

- **`.obs`** — one row per perturbed target, indexed by `target_id`. It MUST carry the record-level target fields (`target_name`, and `target_genomic_location` when available) and the screen-constant `cellular_system_*` and `intervention_*` fields, broadcast to every row.
- **`.var`** — one row per phenotypic readout, carrying the `assay_*` and `phenotype_*` fields. Most screens have a single readout (`n_var == 1`), in which case `.var` is indexed by `screen_id`. Screens that measure many readouts on the same targets (e.g. Perturb-seq, where each measured gene is a readout) MUST index `.var` by a readout identifier unique within the screen, and `n_var` MUST equal `screen_n_phenotypes`.
- **`.layers`** — effect-size matrices of shape `n_obs × n_var`. `effect_logfc`, `effect_pvalue`, and `effect_fdr` are REQUIRED; `effect_standard_error` is OPTIONAL. `.X` mirrors the `effect_logfc` layer. Each `(target, readout)` pair addresses exactly one cell, which makes the [primary key](#unit-of-curation) structural — if two source rows describe the same pair, either they are duplicates or the arms differ and the screen has been [under-split](#screen-splitting).
- **`.uns`** — the canonical screen-level metadata: the `screen` block, `schema_version`, the canonical `cellular_system` / `intervention` / `assay` / `phenotype` / `effect` dictionaries, and a `provenance` record (source, build time, organism, genome assembly).

`.uns` is authoritative. The broadcast `.obs` columns are a denormalized convenience view and MUST equal the corresponding `.uns` values.

Multiple single-screen objects MAY be concatenated into a study-level object — along `var` when they share a target universe but differ in readout, or along `obs` when they share a readout but differ in cellular context. Study-level objects are derived artifacts and are not themselves part of the curated record.

### Reserved Names {#reserved-names}

- The names of the metadata keys specified by the schema are reserved and MUST be unique. A given field name MUST have exactly one authoritative location; the same field MUST NOT be stored in two places, since two copies can disagree and no consumer can tell which is correct.
- Metadata key names MUST match `^[a-z][a-z0-9_]*$` — lowercase ASCII, digits and underscores, starting with a letter — except where this document specifies otherwise (the `cellular_system_AIRR_*` fields retain their uppercase infix).
- Metadata key names MUST NOT begin with an underscore. Leading-underscore names are reserved for consumer-internal use, so a curated record that uses them can collide with a consumer's own columns during aggregation.

### Text Values {#text-values}

These apply to every `str`-typed field in this schema.

- Text values MUST NOT contain control characters, including embedded newlines and tabs, which break TSV/CSV round-tripping.
- Text values MUST NOT have leading or trailing whitespace, and internal runs of whitespace SHOULD be collapsed to a single space. Otherwise two values that differ only in whitespace compare as distinct.
- Text values SHOULD be Unicode-normalized to NFC. Curators SHOULD prefer an ASCII spelling where one is conventional (`"IFN-gamma"` rather than `"IFN-γ"`), so that the same entity is not recorded under several byte-different names.
- Absent information MUST be represented as an absent or null value, never as the literal strings `"none"`, `"nan"`, `"NA"`, `"N/A"`, `"unknown"`, or the empty string — those are indistinguishable from a real value. (`"none"` and `"other"` remain valid where a controlled vocabulary explicitly lists them.)

---

## Metadata Blocks {#metadata-blocks}

The remainder of this document defines the fields themselves. They are grouped into seven **blocks**, each describing one facet of a record and each named by the prefix its fields carry. The blocks follow the order of the experiment they describe: what was perturbed, in which cells, by what means, under what conditions, measuring what, with what result, reported where.

**Every block defines two sets of fields: mandatory and optional.** The mandatory fields are those a curated record MUST carry; across the seven blocks they are the minimum that makes a screen comparable to another, what a validator checks, and what the reporting checklist in [Goals](#goals) refers to. The optional fields are those a record MAY carry, adding resolution where the source supports it. Each block below therefore has two parts, introduced by "Curators MUST annotate the following fields" and "Curators MAY annotate the following optional fields", in that order.

| Block | Describes | Varies along | [AnnData](#data-representation) location |
|---|---|---|---|
| [`target`](#target-(target-metadata)) | the gene or element that was perturbed | one value per curated target | `.obs` |
| [`cellular_system`](#cellular_system-(cellular-system-metadata)) | the cells used, as they were *before* the library was introduced — cell type, organism, source, antigen receptor | screen-constant | `.obs` (broadcast) and `.uns` |
| [`intervention`](#intervention-(intervention-metadata)) | how the targets were perturbed — perturbation modality, delivery, guide library | screen-constant | `.obs` (broadcast) and `.uns` |
| [`assay`](#assay-(assay-metadata)) | the experimental conditions applied *after* library introduction — stimulation, selection pressure, culture, timing | per readout | `.var` and `.uns` |
| [`phenotype`](#phenotype-(phenotypic-readout-metadata)) | what was measured, and by which method | per readout | `.var` and `.uns` |
| [`effect`](#effect-(effect-size-metadata)) | the quantitative result, and what it was computed against | per target × readout | `.layers` (values); `.uns` (control, test) |
| [`screen`](#screen-(screen-metadata)) | the screen as a whole and the publication reporting it | one value per screen | `.uns` |

Four things generalize across all seven blocks.

**The block a field belongs to determines which axis it varies along.** `cellular_system_*` and `intervention_*` are screen-constant, so a difference in any of them makes two arms two screens; `assay_*` and `phenotype_*` vary within a screen, so a difference in them makes two arms two readouts of one screen. This is the mechanism described in [What makes two screens two screens](#screen-splitting), and it is why stimulation lives in `assay` and not in `cellular_system_name`.

**Every field is prefixed with its block name, with two exceptions.** `organism_ontology_term_id` belongs to `cellular_system` and `schema_version` belongs to `screen`; both keep their conventional unprefixed names, which other schemas share. Each field name has exactly one authoritative location (see [Reserved Names](#reserved-names)).

**"Optional" covers three different situations**, and each optional field's own definition says which one applies to it. A field may not apply to every screen (`screen_genome_assembly` is meaningful only where coordinates are recorded; `screen_not_curated_reason` only where a screen is uncurated). The information may frequently not exist or not have been shared (`screen_publication_pmid`, since preprints have none; `screen_raw_data_url`, since raw counts are often not deposited). Or the field may add resolution beyond the comparability minimum (`cellular_system_AIRR_binder`, `_signalling` and `_antigen`, which decompose a receptor construct into facets that can be grouped on). Only the first kind is genuinely inapplicable; in the other two, an optional field is one whose value is often unavailable rather than one that may be left out when it is available.

**Requirement is conditional in both directions**, so the two lists in each block are a default rather than the whole rule. An optional field can become REQUIRED in context: `screen_genome_assembly` MUST be populated once any `target_genomic_location` is recorded, and `screen_not_curated_reason` MUST be populated for an uncurated screen. A mandatory field can conversely become forbidden: where `screen_curation_status` is `"identified_not_curated"`, the required fields describing curated data — `screen_data_url`, `screen_annotation_release`, `screen_n_targets`, `screen_n_phenotypes` — MUST be absent (see the [`screen`](#screen-(screen-metadata)) block). Such conditions are stated in the field's own definition, in the definition of the field it depends on (the requirement to record an assembly in `screen_genome_assembly` is stated under `target_genomic_location`), or in the block's preamble.

Each field definition states a dtype, whether the vocabulary is closed (`This MUST be one of:` followed by the permitted values) or free text, and, where a constraint needs justifying, the failure it prevents.

---

## `target` (Target Metadata) {#target-(target-metadata)}

Target metadata describes the **gene** being perturbed: one gene per record, identified by a stable accession rather than a symbol, and carrying the effect of perturbing that gene aggregated across whatever reagents were used to perturb it.

In this version of the schema a target is always a gene, or a combination of genes delivered by one construct ([Gene targets only](#scope-gene-targets), [combinatorial perturbations](#scope-combinatorial)). The fields below describe the target as a whole; a combination has one `target_id`, one `target_name` and one `target_type`, not one record per member. Where the units a screen perturbs are something else — regulatory-element tiles, variants, non-coding RNAs, synthetic-construct variants — the screen MUST NOT be curated: it is recorded with `screen_curation_status` of `"identified_not_curated"` and a `screen_not_curated_reason` naming the target type, and no target records are created for it. A curator who finds mid-curation that the unit is not a gene should stop and record the screen that way rather than fitting it to these fields.

Curators MUST annotate the following fields:

### target\_id {#target_id}

`str`. A unique identifier for the target.

- This MUST be an Ensembl gene identifier (e.g., `"ENSG00000141510"` for human TP53, `"ENSMUSG00000059552"` for mouse Trp53). A target that has no such identifier is not a gene, and its screen is out of scope for curation (see [Gene targets only](#scope-gene-targets)).
- The identifier's prefix MUST be consistent with `organism_ontology_term_id`: `ENSG` for `"NCBITaxon:9606"`, `ENSMUSG` for `"NCBITaxon:10090"`, `ENSRNOG` for `"NCBITaxon:10116"`. An identifier from the wrong species is a silent species mix-up rather than a missing value.
- `target_id` MUST NOT be a bare gene symbol. Symbols are ambiguous across species and unstable over time; they belong in `target_name`. The Ensembl release used for resolution MUST be recorded in `screen_genome_assembly`'s companion field `screen_annotation_release`.
- **Where `target_type` is `"combination"`**, `target_id` MUST be the identifiers of every gene the construct acts on, joined with a vertical bar and no surrounding whitespace, in the source's own component order: `"ENSG00000177606|ENSG00000124092|ENSG00000123685"`. Every component MUST satisfy the two rules above — a real Ensembl gene identifier, of this screen's organism. A component that does not resolve makes the whole target unresolvable: the construct MUST NOT be curated with the component dropped or with a symbol standing in for it.
- The bar is a separator, not a set operator. It MUST NOT be sorted, deduplicated or reordered ([combinatorial perturbations](#scope-combinatorial)), and a combination whose components repeat a gene (`"ENSG1|ENSG1|ENSG2"`) is recorded as the library built it.

### target\_name {#target_name}

`str`. The human-readable name of the target.

- For human genes, this SHOULD be the HGNC symbol  
- For mouse genes, this SHOULD be the MGI symbol
- For rat genes, this SHOULD be the RGD symbol
- The symbol MUST use the capitalization of its source nomenclature — HGNC symbols are upper case (`"CD8A"`), MGI and RGD symbols are title case (`"Cd8a"`). Case is therefore *meaningful*: two records differing only in the case of `target_name` are either the same gene recorded twice or a gene attributed to the wrong species, and MUST NOT both be curated.
- Where the source publication uses a different or outdated symbol, curators SHOULD record the canonical symbol here and retain the source's spelling in the curation provenance.
- **Where `target_type` is `"combination"`**, `target_name` MUST be the canonical symbols of the components, joined with a vertical bar and no surrounding whitespace, in the same order as `target_id`: `"JUN|ATF6B|BATF3"`. Each component MUST use its own nomenclature capitalization, as above. The source's own construct name (`"cJUN_ATF6B_BATF3"`, `"Natural: ATF2"`) is the source's spelling and belongs in the curation provenance, not here.

### target\_type {#target_type}

categorical with `str` categories. This MUST be one of:

- `"gene"` — Protein-coding gene  
- `"combination"` — One construct acting on, or assembled from, two or more genes  
- `"noncoding_rna"` — Non-coding RNA (lncRNA, miRNA, etc.)  
- `"regulatory_element"` — Enhancer, promoter, or other regulatory region  
- `"other"` — Other target type

On a curated record this MUST be `"gene"` or `"combination"` ([Gene targets only](#scope-gene-targets)). It MUST be `"combination"` exactly when `target_id` carries more than one component, and `"gene"` exactly when it carries one — the two fields MUST NOT disagree. The remaining three values are reserved: they name the target types the schema will support once each has a sub-schema, and a screen whose targets take one of them is recorded as `"identified_not_curated"` rather than curated.

Curators MAY annotate the following optional fields:

### target\_genomic\_location {#target_genomic_location}

`str`. Genomic coordinates in the format `"chr:start-end"` (e.g., `"chr17:7661779-7687550"`).

- The genome assembly MUST be specified in `screen_genome_assembly`

### target\_is\_endogenous {#target_is_endogenous}

`bool`.

- `true` if the target is an endogenous element  
- `false` if it is exogenous (e.g., a transgene or reporter)

---

## `cellular_system` (Cellular System Metadata) {#cellular_system-(cellular-system-metadata)}

Cellular system metadata describes the cell type, source, and isolation of the cells the perturbation library was introduced into — that is, everything about the starting material *before* the perturbation library is introduced.

Those cells MUST be T cells ([T cell screens only](#scope-t-cells)): a primary T cell subset, a T cell line, or T cells differentiated from iPSCs, engineered with an antigen receptor or not. A screen performed in any other cell type MUST NOT be curated; it is recorded with `screen_curation_status` of `"identified_not_curated"` and a `screen_not_curated_reason` naming the cell type, which keeps it findable for when the scope widens to other immune lineages.

In a co-culture screen this block describes the **perturbed** T cells only. The cells they were co-cultured with — tumour lines, antigen-presenting cells, target cells in a killing assay — are part of the assay and belong in `assay_selection_pressure`, not here.

Curators MUST annotate the following fields:

### cellular\_system\_name {#cellular_system_name}

`str`. Human-readable name of the cell type, and nothing else.

- Examples: `"CD8+ T cells"`, `"Jurkat"`
- This MUST NOT restate information carried by another field. Specifically it MUST NOT name the organism (that is `organism_ontology_term_id`), the primary-vs-line distinction (`cellular_system_class`), or the antigen receptor (`cellular_system_AIRR_class` / `_name` / `_antigen`). `"Primary human CD4+ T cells"` MUST be recorded as `"CD4+ T cells"` with those three facets in their own fields.
- Assay-specific context MUST NOT appear here either — a description such as an exhaustion-model setup belongs in `assay_description`.
- The reason is that a decorated name fragments the vocabulary: the same cell type acquires several names, and grouping by cell type silently splits. Keeping the name bare also makes `cellular_system_ontology_term_id` resolvable.

### cellular\_system\_ontology\_term\_id {#cellular_system_ontology_term_id}

`str`. This MUST be a [Cell Ontology (CL)](https://cell-ontology.github.io/) or a Cell Line Ontology term (CLO), written as a CURIE with a colon separator (`"CL:0000084"`, never `"CL_0000084"`). The most accurate term available SHOULD be used — a CD8+ T cell MUST NOT be recorded as the generic `"CL:0000084"` when `"CL:0000625"` applies.

- Within a dataset, a given `cellular_system_name` MUST resolve to exactly one `cellular_system_ontology_term_id`. The same described system cannot be two cell types, so two records sharing a name but carrying different terms means at least one mapping is wrong.
- The converse does not hold: several names MAY share one term, since a term may have synonyms. The constraint is one-way — name determines term, not the reverse.
- Common values for T cell screens:  
  - CD3+ T cell → `"CL:0000084"`  
  - CD4+ T cell → `"CL:0000624"`  
  - CD8+ T cell → `"CL:0000625"`  
  - Jurkat → `"CLO:0007043"`  
  - regulatory T cell → `"CL:0000815"`  
  - naive T cell → `"CL:0000898"`  
  - effector T cell → `"CL:0000911"`  
  - memory T cell → `"CL:0000813"`
- A subset qualifier combined with a lineage is its own term, and under the
  most-accurate-term rule above it is the one to use. These are the combinations this corpus
  actually contains, and omitting them led curators to fall back to the lineage term alone:  
  - naive CD4+ T cell → `"CL:0000895"`  
  - naive CD8+ T cell → `"CL:0000900"`  
  - T-helper 1 (Th1) cell → `"CL:0000545"`  
  - T-helper 2 (Th2) cell → `"CL:0000546"`  
  - T-helper 17 (Th17) cell → `"CL:0000899"`  
  - CD4+ CD25+ regulatory T cell → `"CL:0000792"`

### organism\_ontology\_term\_id {#organism_ontology_term_id}

categorical with `str` categories. The organism the cells were derived from. This MUST be one of:

- `"NCBITaxon:9606"` — *Homo sapiens*
- `"NCBITaxon:10090"` — *Mus musculus*
- `"NCBITaxon:10116"` — *Rattus norvegicus*

This is a closed vocabulary rather than "any NCBI Taxonomy term" on purpose. The set of organisms an immune-screen registry curates is small and known, whereas an open namespace admits well-formed but nonsensical values — a real taxonomy identifier that names a bacterium is indistinguishable from a correct one under a format-only rule. Extend this list when the registry's scope genuinely widens; do not work around it per record.

### cellular\_system\_class {#cellular_system_class}

categorical with `str` categories. This MUST be one of:

- `"primary"` — Primary cells isolated from tissue  
- `"cell_line"` — Established cell line  
- `"iPSC_derived"` — Cells differentiated from iPSCs  
- `"other"` — Other source

### cellular\_system\_replicates\_n {#cellular_system_replicates_n}

`int`. Number of donors or biological replicates.

### cellular\_system\_AIRR\_class {#cellular_system_airr_class}

categorical with `str` categories. The class of antigen receptor carried by the cells. This MUST be one of:

- `"TCR"` — T cell receptor, whether the cells' endogenous repertoire or a transgenic TCR
- `"CAR"` — Chimeric antigen receptor
- `"other"` — Other antigen-receptor configuration

Receptor class is recorded as a facet of its own, rather than being left implicit in `cellular_system_name` or in the construct name below, so that consumers can include or exclude CAR screens with a single filter instead of parsing construct names.

### cellular\_system\_AIRR\_name {#cellular_system_airr_name}

`str`. Name of the antigen-receptor construct, identifying the receptor, its antigen specificity and its signalling domain together.

- This is not a closed vocabulary, but where a construct has a conventional name, curators SHOULD use it in the spelling given here rather than describing the construct afresh.
- `"Endogenous TCR"` — No receptor engineering; the cells' native mouse or human TCR repertoire
- `"1G4"` — NY-ESO-1-binding human TCR
- `"OT-I"` — Ovalbumin-binding mouse CD8 TCR (SIINFEKL peptide)
- `"OT-II"` — Ovalbumin-binding mouse CD4 TCR (ISQAVHAAHAEINEAGR peptide)
- `"Yescarta"` — the approved product axicabtagene ciloleucel: CD19-directed CAR (FMC63 scFv), CD28 hinge and transmembrane, CD28 costimulation (`"CD28-CD3Z"`)
- `"Kymriah"` — the approved product tisagenlecleucel: CD19-directed CAR (FMC63 scFv), CD8α hinge and transmembrane, 4-1BB costimulation (`"41BB-CD3Z"`)
- `"Breyanzi"` — the approved product lisocabtagene maraleucel: CD19-directed CAR (FMC63 scFv), IgG4 hinge, CD28 transmembrane, 4-1BB costimulation (`"41BB-CD3Z"`)
- `"Abecma"` — the approved product idecabtagene vicleucel: BCMA-directed CAR, CD8α hinge and transmembrane, 4-1BB costimulation (`"41BB-CD3Z"`)
- `"other"` — A receptor that cannot be named by the rules below, e.g. because the source does not identify it

**Product names are for products.** A product name MUST be used only when the cells carry that product, or a construct the source states is identical to it. A research CAR that shares a product's antigen and costimulatory domain is not that product and MUST NOT be given its name.

**A CAR with no listed name is named descriptively**, as `"<antigen>-<costimulation>z"`: the antigen, then the costimulatory domain abbreviated as `28` (CD28), `BB` (4-1BB) or the domain's own short name, then `z` for the CD3ζ activation domain. Examples: `"CD19-28z"`, `"CD19-BBz"`, `"BCMA-BBz"`, `"GD2-28z"`.

- A CAR with no costimulatory domain is `"<antigen>-z"` (e.g. `"CD19-z"`).
- A binder variant that the source names as part of the construct MAY prefix the antigen (e.g. `"HA-GD2-28z"`, the high-affinity GD2 CAR).
- Where the signalling domain is itself the perturbation — a library of CAR signalling domains on a shared backbone — the construct is named by its antigen with `"CAR (signalling-domain library)"` (e.g. `"CD19 CAR (signalling-domain library)"`).
- Spelling follows this form even where the source writes it otherwise (`"19-28z"`, `"CD19-28z CAR"` and `"CD19.28ζ"` are all recorded as `"CD19-28z"`), so that the same construct is not fragmented across spellings.
- Hinge, transmembrane and binder are not part of the descriptive name; they belong in the facet fields below.

The three optional fields below decompose the same construct into its binder, its signalling domains and its antigen. They are recorded separately because a construct name on its own cannot be grouped on: comparing all CD19-directed screens, or all 4-1BB-costimulated screens, requires those facets to be queryable independently of the name.

Curators MAY annotate the following optional fields:

### cellular\_system\_AIRR\_binder {#cellular_system_airr_binder}

`str`. The antigen-binding moiety of the receptor. This is not a closed vocabulary.

- Examples: `"Endogenous TCR"`, `"Synthetic TCR"`, `"FMC63 scFv"` (the CD19 binder shared by Yescarta, Kymriah and Breyanzi)

### cellular\_system\_AIRR\_signalling {#cellular_system_airr_signalling}

`str`. The costimulatory and activation signalling domains of the receptor. This is not a closed vocabulary.

- Examples: `"Endogenous TCR Complex"` (unengineered — the native TCR/CD3 complex), `"CD28-CD3Z"`, `"41BB-CD3Z"`

### cellular\_system\_AIRR\_antigen {#cellular_system_airr_antigen}

`str`. The antigen the receptor recognizes. This is not a closed vocabulary.

- Examples: `"Endogenous"` (the native repertoire, with no single defined specificity), `"Ovalbumin"`, `"NY-ESO-1"`, `"CD19"`, `"BCMA"`, `"HER2"`

### cellular\_system\_tissue\_ontology\_term\_id {#cellular_system_tissue_ontology_term_id}

`str`. This MUST be an UBERON term describing the tissue of origin.

- Examples: `"UBERON:0002371"` (bone marrow), `"UBERON:0000178"` (blood)

### cellular\_system\_isolation\_strategy {#cellular_system_isolation_strategy}

`str`. Description of how cells were isolated prior to library introduction.

- Examples: `"FACS sorting on CD3+CD8+"`, `"magnetic bead selection"`, `"Ficoll gradient + negative selection"`

---

## `intervention` (Intervention Metadata) {#intervention-(intervention-metadata)}

Intervention metadata describes the perturbation method used.

Curators MUST annotate the following fields:

### intervention\_mode {#intervention_mode}

categorical with `str` categories. This MUST be one of:

- `"CRISPRn"` — CRISPR nuclease; indels disrupt the coding sequence of the target
- `"CRISPRi"` — CRISPR interference; a dead Cas fused to a repressor blocks transcription
- `"CRISPRa"` — CRISPR activation; a dead Cas fused to an activator drives transcription
- `"CRISPRoff"` — Epigenetic silencing; heritable repression of the target's promoter
- `"CRISPRon"` — Epigenetic activation; heritable de-repression of the target's promoter
- `"overexpression"` — Transgenic overexpression from an exogenous construct
- `"knock-in"` — The target coding sequence is knocked into a genomic locus, which expresses it from that locus
- `"RNAi"` — RNA interference; the transcript is degraded or its translation blocked
- `"other"` — Other intervention type

`"knock-in"` and `"overexpression"` share their expected molecular consequence and differ in how the construct is carried: a knock-in integrates the coding sequence at a defined locus (the ORF libraries delivered by homology-directed repair in primary T cells), whereas `"overexpression"` expresses it from a non-integrated or randomly integrated exogenous construct. They are separate values because the distinction changes copy number, expression level and the genomic context of the transgene, none of which other fields record.

The molecular consequence of each mode is not free to vary. `intervention_expected_mrna_effect` and `intervention_expected_protein_effect` are determined by this field, per the table under [`intervention_expected_mrna_effect`](#intervention_expected_mrna_effect).

### intervention\_expected\_mrna\_effect {#intervention_expected_mrna_effect}

categorical with `str` categories. The effect the intervention is *designed* to have on the target's mRNA level. This MUST be one of:

- `"up"` — Expected increase in target mRNA levels
- `"down"` — Expected decrease in target mRNA levels
- `"none"` — No expected effect on target mRNA levels

This is the intended consequence of the intervention, not a measured outcome: nothing in a screen verifies it, and a record MUST NOT be adjusted to match knockdown efficiency or a validation western blot. For every `intervention_mode` other than `"other"`, the pair of values is therefore determined by the mode and MUST be as follows:

| `intervention_mode` | `intervention_expected_mrna_effect` | `intervention_expected_protein_effect` | why |
|---|---|---|---|
| `"CRISPRi"` | `"down"` | `"down"` | transcription is blocked at the promoter, so less transcript and less protein |
| `"CRISPRoff"` | `"down"` | `"down"` | the same, by heritable epigenetic silencing |
| `"RNAi"` | `"down"` | `"down"` | the transcript is degraded or its translation blocked |
| `"CRISPRa"` | `"up"` | `"up"` | transcription is driven from the endogenous promoter |
| `"CRISPRon"` | `"up"` | `"up"` | the same, by heritable epigenetic activation |
| `"overexpression"` | `"up"` | `"up"` | an exogenous construct adds transcript and protein |
| `"knock-in"` | `"up"` | `"up"` | the knocked-in coding sequence is transcribed and translated from its new locus |
| `"CRISPRn"` | `"none"` | `"down"` | indels disrupt the reading frame; the locus is still transcribed, the functional protein is not made |
| `"other"` | stated by the curator | stated by the curator | not determined by the mode; see below |

The two fields are recorded rather than derived so that a consumer reading one record needs no lookup table, and so that a disagreement between the three fields is detectable rather than silent. Because `intervention_mode` is screen-constant, both are too; a study running two modes MUST be curated as two screens (see [What makes two screens two screens](#screen-splitting)) rather than given a blended value.

`"CRISPRn"` is the row most often recorded wrongly. A frameshifted transcript is frequently degraded by nonsense-mediated decay, so knockout cells often do show less mRNA — but that is a downstream consequence of the edit rather than what the intervention was designed to do, it does not hold for in-frame indels or edits in the last exon, and recording it as `"down"` makes CRISPRn indistinguishable from CRISPRi, which is one of the comparisons these fields exist to support.

Where `intervention_mode` is `"other"`, no row applies and both fields MUST be set from the intervention's design. Common cases:

| intervention | mRNA | protein | why |
|---|---|---|---|
| targeted protein degradation (dTAG, auxin degron) | `"none"` | `"down"` | the transcript is untouched; the protein is degraded |
| base editing installing a premature stop (CRISPR-STOP, iSTOP) | `"none"` | `"down"` | translation terminates early; the locus is still transcribed |
| RNA-targeting nuclease (e.g. Cas13) | `"down"` | `"down"` | the transcript itself is cleaved |
| base or prime editing installing a missense variant | `"none"` | `"none"` | neither level changes — the perturbation alters the protein's *activity*, which these fields do not express (see [Open Questions](#open-questions)) |
| knock-in of a tag or reporter with no intended expression change | `"none"` | `"none"` | the perturbation is to the protein's sequence, not its abundance |

### intervention\_expected\_protein\_effect {#intervention_expected_protein_effect}

categorical with `str` categories. The effect the intervention is *designed* to have on the target's protein level or activity. This MUST be one of:

- `"up"` — Expected increase in target protein levels or activity
- `"down"` — Expected decrease in target protein levels or activity
- `"none"` — No expected effect on target protein levels or activity

Determined by `intervention_mode` under the table in [`intervention_expected_mrna_effect`](#intervention_expected_mrna_effect), which is authoritative for both fields. Note that the two do not move together: `"CRISPRn"` is `"none"` for mRNA and `"down"` for protein.

### intervention\_delivery\_system {#delivery_system}

categorical with `str` categories. Denotes how the library/perturbation reagent was introduced into cells. This MUST be one of:

- `"lentiviral"` — Lentiviral transduction
- `"retroviral"` — Retroviral (e.g., gamma-retroviral) transduction
- `"AAV"` — Adeno-associated virus
- `"transposon"` — Non-viral transposon integration (e.g., PiggyBac, Sleeping Beauty)
- `"electroporation_RNP"` — Electroporation/nucleofection of ribonucleoprotein (RNP)
- `"other"` — Other delivery method

Curators MAY annotate the following optional fields:

### intervention\_nuclease\_type {#intervention_nuclease_type}

`str`. The type of nuclease (or catalytically modified effector) used for the perturbation.

- Examples: `"SpCas9"`, `"dCas9-KRAB"`, `"dCas9-VPR"`, `"Cas12a"`, `"SaCas9"`, `"base editor (ABE)"`

### intervention\_library\_name {#intervention_library_name}

`str`. Name of the guide RNA library (e.g., "Brunello", "GeCKO v2")

### intervention\_library\_reference {#intervention_library_reference}

`str`. Addgene ID, DOI, or other persistent identifier for the library, if available.

- Example: `"Addgene:73179"` for Brunello

### intervention\_library\_mode {#intervention_library_mode}

Categorical with `str` categories. This MUST be one of:

- `"pooled"` — Pooled screens  
- `"arrayed"` — Arrayed screens

### intervention\_n\_guides\_per\_target {#intervention_n_guides_per_target}

`int`. Number of guide RNAs targeting each gene in the library.

### intervention\_moi {#intervention_moi}

`float`. Targeted multiplicity of infection

---

## `assay` (Assay Metadata) {#assay-(assay-metadata)}

Assay metadata describes the experimental conditions applied *after* the perturbation library is introduced, including stimulation, selection pressure, co-culture, and timing of readout. These fields capture the context in which phenotypic effects are measured.

Curators MUST annotate the following fields:

### assay\_stimulation {#assay_stimulation}

`str`. Description of the stimulation or activation conditions the cells are under when the phenotype is selected or measured.

- This includes a stimulation that began before library introduction and continues through the screen (e.g. cells kept on the activation plates they were transduced on). An activation that ended before the screen's own stimulation (e.g. a bead or plate activation used only to permit transduction, followed by a separate restimulation, co-culture or in vivo challenge) is not recorded here; the stimulation the readout is measured on is.
- Where the only activation ended before the screen and the cells are then only expanded in cytokine, record that culture condition (e.g. `"IL-2 only"`).

- Where cells were deliberately left unstimulated, this MUST record `"unstimulated"` rather than being left absent, so that "no stimulation was applied" stays distinguishable from "stimulation was not reported".

- Examples: `"anti-CD3/CD28 beads"`, `"ImmunoCult"`, `"PMA/ionomycin"`, `"antigen-loaded APCs"`, `"IL-2 only"`, `"unstimulated"`

### assay\_harvest\_timepoint {#assay_harvest_timepoint}

`str`. Elapsed time to harvest/readout, as a duration alone. What the duration is counted from is recorded separately, in [`assay_harvest_timepoint_reference`](#assay_harvest_timepoint_reference).

- This MUST be a duration in hours or days: `"48h"`, `"7d"`, `"7.5d"`, or a range where the source gives one, `"14-21d"`. It MUST match `^~?[0-9]+(\.[0-9]+)?(-[0-9]+(\.[0-9]+)?)?(h|d)$`, optionally prefixed with `~` where the source is approximate.
- It MUST NOT name its own reference point (`"6 days after electroporation"`), restate the assay (`"endpoint after seven rounds of co-culture"`), or hold an absolute study day (`"day 9 of culture"`). A reference point belongs in the companion field, a workflow description in `assay_description`, and an absolute day is only interpretable against a timeline the record does not carry.
- `assay_harvest_timepoint_reference` MUST be populated whenever this field is.
- Where a source reports only a round count or an undated endpoint and no elapsed time, this is left absent and the endpoint is described in `assay_description`, rather than converted into a duration the source does not state.

### assay\_harvest\_timepoint\_reference {#assay_harvest_timepoint_reference}

categorical with `str` categories. The event [`assay_harvest_timepoint`](#assay_harvest_timepoint) is counted from. This MUST be one of:

- `"library_introduction"` — transduction, transfection or electroporation of the perturbation library
- `"stimulation"` — the first stimulation or activation applied to the cells
- `"restimulation"` — a later stimulation, where the source counts from it
- `"adoptive_transfer"` — infusion or injection of the cells into a recipient
- `"infection"` — pathogen or viral challenge of the recipient
- `"tumor_implantation"` — inoculation of the tumour the cells were challenged with
- `"isolation"` — isolation or thaw of the starting material

**This MUST be populated whenever `assay_harvest_timepoint` is populated.** A bare duration is not comparable across screens: `"7d"` counted from library introduction and `"7d"` counted from adoptive transfer describe cells at different ages and different points of an experiment, and nothing in the record distinguishes them. The reference MUST be the one the **source** counts from; a duration MUST NOT be converted to another reference point by adding stages of the protocol, since the result is an inferred value indistinguishable from a reported one.

Consumers comparing timepoints across screens SHOULD group on this field, and MUST NOT assume that two durations sharing a value share a reference point.

Curators MAY annotate the following optional fields:

### assay\_stimulation\_timepoint {#assay_stimulation_timepoint}

`str`. Elapsed time to the stimulation named in `assay_stimulation`, as a duration alone, counted from the event in [`assay_stimulation_timepoint_reference`](#assay_stimulation_timepoint_reference).

- Same form as [`assay_harvest_timepoint`](#assay_harvest_timepoint): a duration in hours or days, no reference point in the value.
- `assay_stimulation_timepoint_reference` MUST be populated whenever this field is.
- This field does not assume that stimulation follows library introduction. Primary T cells are routinely activated **before** the library is introduced, and that ordering is expressed by a reference of `"isolation"` or `"stimulation"` rather than by a zero or negative duration. Where stimulation preceded library introduction and the source gives no interval, this field is left absent; `"0h"` MUST NOT be used to mean "before" or "at the same time as" library introduction.
- Where the readout follows a later restimulation, this field records the interval to the stimulation the readout is measured on, with the reference set accordingly.

### assay\_stimulation\_timepoint\_reference {#assay_stimulation_timepoint_reference}

categorical with `str` categories. The event `assay_stimulation_timepoint` is counted from. The vocabulary is the one defined under [`assay_harvest_timepoint_reference`](#assay_harvest_timepoint_reference), restated here so that it is parseable from this field's own definition. This MUST be one of:

- `"library_introduction"` — transduction, transfection or electroporation of the perturbation library
- `"stimulation"` — the first stimulation or activation applied to the cells
- `"restimulation"` — a later stimulation, where the source counts from it
- `"adoptive_transfer"` — infusion or injection of the cells into a recipient
- `"infection"` — pathogen or viral challenge of the recipient
- `"tumor_implantation"` — inoculation of the tumour the cells were challenged with
- `"isolation"` — isolation or thaw of the starting material

**This MUST be populated whenever `assay_stimulation_timepoint` is populated**, for the reason given under the harvest-timepoint reference: a duration with no reference point cannot be compared across screens.

### assay\_selection\_pressure {#assay_selection_pressure}

`str`. Description of any *phenotypic* selection pressure or challenge applied during the screen (e.g., co-culture with tumor cells, drug treatment, in vivo transfer).

- This MUST NOT be used for antibiotic/marker selection of transduced (guide-positive) cells — that step is part of library introduction and belongs in `assay_description`.
- This MUST NOT contain source-file, table, sheet or figure identifiers. A value such as `"S3k CD69 screen neg vs unsorted"` records where the curator found the data, not what pressure the cells experienced; that belongs in the curation provenance.
- This field describes the pressure in the curator's own words and is not a controlled vocabulary. Cross-study filtering and grouping MUST use `assay_selection_pressure_category` instead, which MUST be populated whenever this field is.
- Where no phenotypic selection pressure was applied, this SHOULD be left absent and the fact recorded as `assay_selection_pressure_category` of `"none"` — a free-text `"none"` is indistinguishable from an unrecorded value (see [Text Values](#text-values)).
- Examples: `"co-culture with B16 melanoma cells at 1:1 E:T ratio"`, `"adoptive transfer into tumor-bearing mice"`, `"serial restimulation (3 rounds)"`

### assay\_selection\_pressure\_category {#assay_selection_pressure_category}

categorical with `str` categories. A high-level classification of the selection pressure described in `assay_selection_pressure`, to enable filtering and cross-study comparison. This MUST be one of:

- `"none"` — No extrinsic selection beyond basal in vitro culture
- `"proliferation"` — Proliferation/fitness-based selection (expansion or dropout)
- `"activation"` — Acute TCR or costimulatory activation
- `"chronic_stimulation"` — Repetitive, chronic, or tonic stimulation (e.g., exhaustion models)
- `"cytokine_polarization"` — Polarizing or differentiation-inducing cytokine conditions
- `"differentiation"` — Developmental or differentiation pressure (e.g., development co-culture)
- `"tumor_challenge"` — Tumor co-culture or in vivo tumor models
- `"infection"` — Pathogen or viral infection challenge
- `"suppressive_condition"` — Immunosuppressive or metabolic-stress conditions
- `"trafficking"` — Selection on tissue migration, homing, or sequestration
- `"marker_sorting"` — FACS/reporter sorting on a marker or secreted-cytokine readout
- `"other"` — Other selection pressure

**This MUST be populated whenever `assay_selection_pressure` is populated.** It is listed as optional because it does not apply to a screen whose selection pressure was never recorded, not because a pressure that *has* been described may be left unclassified. A described pressure with no category is invisible to every cross-study query, which is the one thing this field exists to prevent; where no listed value fits, `"other"` is the answer rather than absence.

### assay\_culture\_conditions {#assay_culture_conditions}

`str`. Description of culture conditions during the screen that go beyond stimulation (e.g., cytokine supplementation, hypoxia, media type).

- Examples: `"RPMI + 10% FBS + 100 U/mL IL-2"`, `"5% O2 hypoxia"`, `"TexMACS + IL-7/IL-15"`

### assay\_description {#assay_description}

`str`. Free-text description of the assay workflow for cases not fully captured by the structured fields above.

- Example: `"Cells were stimulated with anti-CD3/CD28 for 24h, rested for 48h, then restimulated before FACS sorting on IFNγ expression"`

---

## `phenotype` (Phenotypic Readout Metadata) {#phenotype-(phenotypic-readout-metadata)}

Phenotype metadata describes what phenotypic readout was measured in the screen — the property of the cells whose change the effect size quantifies. Cytokine production, surface-marker level, proliferation or dropout, target-cell killing, tissue localization and transcript abundance are all phenotypes. The conditions the cells were under while it was measured are not (those are `assay_*`), and neither is the number that came out (`effect_*`).

Two fields are required, and they are what makes a readout comparable across studies: `phenotype_name` says which readout in the source's own terms, and `phenotype_category` places it in a closed set so that readouts from different papers can be grouped without matching free text. The optional fields add resolution — by which technique it was measured (`phenotype_method`), what exactly was quantified (`phenotype_description`), and what the sign of an effect means (`phenotype_direction_convention`).

Together with `assay_*`, this block defines the readout axis: one distinct combination of `assay_*` and `phenotype_*` values is one readout (see [Unit of curation](#unit-of-curation)). Two arms measuring the same phenotype under different stimulation share their `phenotype_*` values and differ in `assay_*`, which makes them two readouts of one screen rather than two screens.

Curators MUST annotate the following fields:

### phenotype\_name {#phenotype_name}

`str`. Human-readable name of the phenotype.

- Examples: `"IL-2 production"`, `"proliferation"`, `"cytotoxicity"`
- Within a dataset, one phenotype MUST have one name. Two readouts whose names differ only in case, punctuation, Unicode form, or an optional qualifier — `"IFN-gamma production"` vs `"IFN-γ production"`, `"proliferation"` vs `"T cell proliferation"` — are the same readout recorded twice, and any per-phenotype aggregation over them silently splits. See [Text Values](#text-values) for the normalization rules that prevent this.

### phenotype\_category {#phenotype_category}

categorical with `str` categories. This MUST be one of:

- `"protein_expression"` — Surface or intracellular protein expression (e.g., CD69, IFNγ, PD-1)  
- `"rna_expression"` — Gene expression readout (e.g., Perturb-seq, CROP-seq)  
- `"proliferation"` — Cell division or growth (e.g., expansion, survival)  
- `"trafficking"` — Cell localization or migration to a specific site (e.g., tumor infiltration, tissue homing)  
- `"persistence"` — Sustained abundance or function over time/repeated challenge (e.g., serial stimulation, long-term engraftment)  
- `"differentiation"` — Cell state or fate change (e.g., exhaustion, memory formation)  
- `"functional"` — Cellular function assay (e.g., cytotoxicity, cytokine secretion)  
- `"viability"` — Cell survival or death (e.g., apoptosis, fitness)  
- `"other"` — Other phenotype type

Curators MAY annotate the following optional fields:

### phenotype\_method {#phenotype_method}

categorical with `str` categories. A high-level classification of the **measurement technique** used to capture the readout named in `phenotype_name` and classified by `phenotype_category` — the instrument or assay the numbers came from. This MUST be one of:

- `"guide_sequencing"` — Enrichment or dropout quantified by next-generation sequencing of guide/barcode abundance
- `"flow_cytometry"` — Flow cytometry or FACS-based measurement or sorting (surface, intracellular, or binding)
- `"scRNA_seq"` — Single-cell transcriptomics (e.g., Perturb-seq, CROP-seq)
- `"proliferation_dye"` — Division tracking via dye dilution (e.g., CellTrace, CFSE)
- `"cytotoxicity_assay"` — Target-cell killing assay (e.g., chromium release, luciferase-based killing)
- `"cytokine_secretion_assay"` — Secreted-cytokine quantification (e.g., ELISA, Luminex, cytokine capture)
- `"other"` — Other measurement technique

This field is the *how*, and it is independent of the *what*: `phenotype_name` and `phenotype_category` say which biology was read out, `assay_*` says under what conditions, and this says by which technique. The same phenotype is routinely measured in several ways, so the value MUST record the technique actually used and MUST NOT be inferred from `phenotype_category`:

| readout | measured by | value |
|---|---|---|
| cytokine production | intracellular staining, or capture-and-sort, read by FACS | `"flow_cytometry"` |
| cytokine production | ELISA or Luminex on culture supernatant | `"cytokine_secretion_assay"` |
| proliferation / fitness | dropout or enrichment of guide abundance over time | `"guide_sequencing"` |
| proliferation | CellTrace or CFSE dilution | `"proliferation_dye"` |
| surface-marker expression | sorting into marker-high and marker-low bins | `"flow_cytometry"` |
| target-cell killing | luciferase or chromium-release co-culture assay | `"cytotoxicity_assay"` |
| transcriptional state | single-cell RNA-seq of perturbed cells | `"scRNA_seq"` |

Nearly every pooled screen ends in guide sequencing, because guides are how abundance is counted at all. `"guide_sequencing"` therefore MUST be used only where guide abundance *is* the measurement — a fitness, dropout or enrichment screen. Where cells were first separated on a phenotype and the resulting bins were then sequenced, the technique that produced the readout is the separation (`"flow_cytometry"` for a FACS sort), not the sequencing that counted it.

**Optional because a guessed technique is worse than an absent one.** What was measured is required; by which technique adds resolution beyond the comparability minimum, and sources frequently do not state it unambiguously. Where the source does not make the technique explicit, curators MUST leave this absent rather than infer it — an inferred value is indistinguishable from an observed one, and a column of inferred values cannot support the filtering the field exists for.

### phenotype\_description {#phenotype_description}

`str`. Detailed description of the phenotype.

- Curators SHOULD populate this wherever `phenotype_name` and `phenotype_category` do not by themselves identify what was measured — the marker and gate, the substrate, or the quantity the effect size is computed on.
- Example: `"intracellular IFN-gamma staining, %-positive among live CD8+ cells"`

### phenotype\_direction\_convention {#phenotype_direction_convention}

`str`. Description of what a positive vs. negative effect means for this phenotype.

- Example: `"positive logFC indicates increased proliferation"`

---

## `effect` (Effect Size Metadata) {#effect-(effect-size-metadata)}

Effect size metadata describes the quantitative results of the screen. The N for the test should be reported in `cellular_system` and `intervention` metadata.

Curators MUST annotate the following fields:

### effect\_logfc {#effect_logfc}

`float`. Log2 fold change of the phenotype comparing perturbation to control.

- The reference (denominator) MUST be specified in `effect_control_definition`

### effect\_pvalue {#effect_pvalue}

`float`. P-value from the statistical test. The test used MUST be specified in `effect_statistical_test`

### effect\_fdr {#effect_fdr}

`float`. False discovery rate (adjusted p-value).

### effect\_control\_definition {#effect_control_definition}

`str`. Description of the control/reference condition for the effect size calculation.

- Examples: `"non-targeting guide controls"`, `"untreated cells"`, `"safe-targeting guides"`

### effect\_statistical\_test {#effect_statistical_test}

`str`. Statistical test or method used.

- Examples: `"MAGeCK"`, `"DESeq2"`, `"t-test"`

Curators MAY annotate the following optional fields:

### effect\_standard\_error {#effect_standard_error}

`float`. Standard error of the effect size estimate.

---

## `screen` (Screen Metadata) {#screen-(screen-metadata)}

Screen metadata describes the individual screen and its associated publication.

**Fields that describe curated data are required only when there is curated data.** A screen recorded with `screen_curation_status` of `"identified_not_curated"` has no effect sizes, so `screen_data_url`, `screen_annotation_release`, `screen_n_targets`, `screen_n_phenotypes` and `screen_data_object` do not apply to it and MUST be absent. Every other required field below applies to every screen record, curated or not — a screen that could not be curated still has a title, a publication, and a reason it was not curated.

Curators MUST annotate the following fields:

### screen\_id {#screen_id}

`str`. Unique identifier for the screen, formed by concatenating a human-readable descriptive slug and a deterministic hex suffix: `{descriptive_slug}_{hex}`.

- The descriptive slug follows `{first_author}{year}_{intervention_mode}_{phenotype_short}_{cell_type_short}` (e.g., `"schmidt2022_crispri_il2_cd4"`).
- A multi-readout screen cannot enumerate its readouts in the slug; `phenotype_short` SHOULD then name the readout family (e.g. `"perturbseq"`, `"cytokines"`). The slug is a readability aid, and `screen_n_phenotypes` is what records the count.
- The hex suffix MUST be the first 12 characters of `sha1("{screen_publication_doi}|{screen_title}")`, so the same screen always resolves to the same id. Both inputs are required fields, and `screen_title` is what distinguishes two screens of one publication.
- Example: `"schmidt2022_crispri_il2_cd4_7acb7db30422"`.
- The descriptive slug aids readability; the hex guarantees uniqueness and reproducibility.

### screen\_title {#screen_title}

`str`. Title or brief description of the screen.

- Example: `"Genome-wide CRISPRi screen for regulators of T cell exhaustion"`

### screen\_publication\_doi {#screen_publication_doi}

`str`. DOI of the associated publication, if available.

- If not yet published, this MAY be `"unpublished"`  
- Note: Multiple screens may share the same DOI

### screen\_publication\_title {#screen_publication_title}

`str`. Title of the associated publication.

- This MUST be the publication's own title, not a description of the screen — that is `screen_title`.
- This MUST NOT be a generated placeholder. A value such as `"Functional genetic screen — 10.1038/…"` records only that the title was never resolved, and is indistinguishable from a real title to a consumer.

### screen\_publication\_first\_author {#screen_publication_first_author}

`str`. Family name of the publication's first author.

- Examples: `"Schmidt"`, `"Datlinger"`
- Family name only, as used in the `screen_id` slug.

### screen\_publication\_year {#screen_publication_year}

`int`. Year of publication.

- For a preprint later published in a journal, this SHOULD be the year of the version the curated data came from.

### screen\_publication\_journal {#screen_publication_journal}

`str`. Name of the journal or preprint server.

- Examples: `"Nature"`, `"Science"`, `"bioRxiv"`

### screen\_data\_url {#screen_data_url}

`str`. The URL the curated effect sizes were actually downloaded from.

- This MUST be present when `screen_curation_status` is `"curated"`. If a screen carries effect data in this database, the provenance of that data MUST be recordable.
- This MUST be the specific resource the values came from — a supplementary file, a repository record, or a direct download link — not a landing page for the article. If the effect sizes came from Supplementary Table 3, this points at that file.
- Where the source is behind a portal that cannot be linked directly, this SHOULD be the most specific stable URL available, with the file identified in `screen_data_object`.
- This is distinct from `screen_raw_data_url` (original counts) and from `screen_publication_doi` (the article).

### screen\_annotation\_release {#screen_annotation_release}

`str`. The gene-annotation release used to resolve `target_name` symbols to the `target_id` Ensembl identifiers.

- Examples: `"Ensembl 112"`, `"Ensembl 110"`
- Gene symbols are reassigned and retired between releases, so a symbol-to-identifier mapping is only reproducible if the release is recorded. Two screens curated against different releases MAY legitimately map the same symbol to different identifiers.

### screen\_n\_targets {#screen_n_targets}

`int`. Number of distinct targets perturbed in this screen.

- This MUST be at least `10` (see [Screen scale](#scope-scale)).
- This MUST equal the number of distinct `target_id` values in the screen's curated data (`n_obs` of the `.h5ad`).
- Recording it explicitly lets consumers filter by screen scale without loading the effect-size data, and lets a validator detect a truncated or partially-ingested screen.

### screen\_n\_phenotypes {#screen_n_phenotypes}

`int`. Number of distinct phenotypic readouts measured in this screen.

- This MUST equal the number of distinct readouts in the screen's curated data (`n_var` of the `.h5ad`).
- For a single-readout screen this is `1`. Multi-readout screens (e.g. Perturb-seq, where each measured gene is a readout) report the true count.
- A readout is one distinct combination of `assay_*` and `phenotype_*` values (see [Unit of curation](#unit-of-curation)), not one distinct `phenotype_name`. Two arms measuring the same phenotype under different stimulation are two readouts, and count as two here.

### screen\_curation\_status {#screen_curation_status}

categorical with `str` categories. Whether this screen's effect-size data is curated. This MUST be one of:

- `"curated"` — effect sizes are curated and a data object exists
- `"identified_not_curated"` — the screen is described in the publication and has been recorded here, but its effect sizes are not curated

A screen record MAY exist without curated data. Recording every screen a study describes — including those that cannot currently be curated — is deliberate: it makes a study's screen inventory complete, distinguishes "we did not find this screen" from "we found it and could not use it", and lets the uncurated ones be revisited. A screen with no data and no stated reason is indistinguishable from a silent pipeline failure, which is why the reason below is required.

### schema\_version {#schema_version}

`str`. This MUST be `"0.2.0"`.

Curators MAY annotate the following optional fields:

### screen\_raw\_data\_url {#screen_raw_data_url}

`str`. URL to the original data (raw counts) repository.

- Optional because raw counts are frequently not deposited, and their absence does not affect the usability of the curated effect sizes.
- Examples: a GEO series, an SRA BioProject.

### screen\_genome\_assembly {#screen_genome_assembly}

`str`. Genome assembly used for coordinate-based annotations.

- Optional because it is only meaningful when coordinate-based annotations are present. It MUST be populated when any `target_genomic_location` is recorded, since a coordinate without an assembly is uninterpretable.
- Examples: `"GRCh38"`, `"GRCm39"`, `"mRatBN7.2"`

### screen\_publication\_pmid {#screen_publication_pmid}

`str`. PubMed identifier of the associated publication.

- Example: `"40993398"`
- Optional because preprints and some publications have none.

### screen\_publication\_pmcid {#screen_publication_pmcid}

`str`. PubMed Central identifier, where the publication is deposited there.

- Example: `"PMC12545207"`
- Its presence indicates an open-access full text, which is what makes supplementary files retrievable.

### screen\_data\_object {#screen_data_object}

`str`. Repository-relative path to the curated AnnData object holding this screen's effect-size data (see [Data Representation](#data-representation)).

- Default: `"data/{screen_id}.h5ad"`
- Distinct from `screen_data_url` (external processed-data source) and `screen_raw_data_url` (external raw counts).
- This MUST be absent when `screen_curation_status` is `"identified_not_curated"`.

### screen\_not\_curated\_reason {#screen_not_curated_reason}

`str`. Why the effect sizes are not curated.

- This MUST be populated when `screen_curation_status` is `"identified_not_curated"`, and MUST be absent otherwise. It is listed as optional because it does not apply to a curated screen, not because the reason may be omitted when it does apply.
- Examples: `"no per-target effect sizes published; only per-guide counts available"`, `"combinatorial library reports interaction scores only; no per-construct effect size published"`, `"summary statistics not published; would require reanalysis of raw Perturb-seq data"`, `"supplementary table not machine-readable"`, `"fewer than 10 targets perturbed (out of scope)"`
- When a screen is not curated because the effect sizes would have to be recomputed, that MUST be stated here rather than resolved by recomputing them.

---

## Open Questions {#open-questions}

1. **Interaction effects**: 0.2.0 curates a combination as a target (see [combinatorial perturbations](#scope-combinatorial)), which settles the representation of the *target* but not of the *effect*. A genetic-interaction score is a property of a combination and its members' single-gene effects jointly, and there is still no field for it: consumers recompute it from the ordinary records, which requires that a screen curate both the combination and its members, and leaves the choice of null model to them. Should the schema carry an interaction term, and if so does it need a declared null model (multiplicative, additive, best-single) to be interpretable? A second open question is the component-order rule: it is correct for positional libraries and merely harmless for unordered ones, at the cost that an unordered pair may appear under two `target_id`s if a library built it both ways.

2. **Guide-level information**: guide-level data is currently out of scope (see [Gene-level, not guide-level](#scope-gene-level)), and the reagents are described only at the screen level. But some of what a consumer needs in order to trust or weight a target-level effect is a property of the guides: how many guides actually targeted the gene in that library, how many passed filtering, how concordant they were, and whether the aggregated effect rests on one outlier guide. A gene called a hit by four consistent guides and one called by one guide are not equally strong records, and the schema currently cannot tell them apart. What is the minimum guide-derived summary worth carrying per record — a guide count, a concordance or dispersion measure, the aggregation method the authors used — without reopening per-guide tables as a unit of curation? Relatedly: where a study reports only guide-level results and curators must aggregate themselves, how should that aggregation be declared so it is distinguishable from an author-reported one?

3. **Target scope — single perturbations of genetic elements other than genes**: can the schema expand to cover targets that are not genes — enhancers and other regulatory elements, SNPs and other variants, non-coding RNAs — perturbed one at a time? These screens are single-target, so they raise none of the representational problems of [combinatorial perturbations](#scope-combinatorial); what they need is different *descriptive* fields. A gene target is identified by a stable accession and a symbol and has a well-defined expected mRNA and protein consequence; an enhancer is identified by coordinates and needs its assembly, its putative gene target, and its distance to that target; a SNP needs an rsID, the reference and alternate alleles, and which allele the perturbation installs. `intervention_expected_mrna_effect` and `intervention_expected_protein_effect` are gene-specific and do not describe a base-edited variant at all.

   The envisaged direction is that the [`target` block](#target-(target-metadata)) grows a **sub-schema per target type**, selected by `target_type`, with the fields common to all targets staying at the top level and the type-specific fields living in their own group. That is future work and is not specified here.

   The restriction to gene targets, and what to do with a screen that has other ones, is normative and stated in [Gene targets only](#scope-gene-targets); this entry is about what it would take to lift it. Researchers perturbing other element types are nonetheless encouraged to use the rest of this schema — the `cellular_system`, `intervention`, `assay`, `phenotype`, `effect` and `screen` blocks are all target-type-agnostic and apply unchanged; only the `target` block is currently gene-shaped. Adopting those blocks now means such screens become mergeable with this resource once the target sub-schemas exist, rather than needing re-curation.

   Open sub-questions: what is the minimum shared target interface across types (an identifier, a name, a type, coordinates where they apply)? Do the gene-specific `intervention_expected_*_effect` fields move into the gene sub-schema, or do they generalize to an "expected effect on the target's activity"? And at first pass, shall we include binder screens?
4. **N definition**: How should `effect_n` be defined—number of guides, number of cells, or number of biological replicates? Current proposal separates these into distinct fields.  
