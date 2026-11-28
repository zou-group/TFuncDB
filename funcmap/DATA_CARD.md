---
license: cc-by-4.0
pretty_name: FuncMap T-cell screen database
tags:
  - biology
  - genetics
  - crispr-screen
  - t-cell
size_categories:
  - 1M<n<10M
---

# FuncMap T-cell screen database

This repository holds two things:

- **`database/`**: the full curated database of T-cell functional screens, as one DuckDB file in the schema of
  `SCHEMA.md` in the GitHub repository.
- **`corpus/` and `features/`**: the model tables that FuncMap reads when it predicts a new screen, and that
  the released FuncMap weights were trained on. They hold 146 pooled genetic screens in primary T cells from
  33 published studies, harmonised to one table of gene-by-screen effects, plus the gene features the model
  uses.

Code and usage: the `t-cell-function-corpus` GitHub repository. Paper: *Predicting T-cell Function beyond the
Transcriptome* (Mao et al., 2026).

Both come from the audited corpus of 20 November 2026 (`corpus_2026-11-20_auditfix_rulings3`). For that audit,
every screen was checked against the full text and supplements of its publication. The paper's prediction
benchmark (Figures 4 to 6) was run on these same model tables.

## `database/`: the curated database

`corpus_2026-11-20_auditfix_rulings3.duckdb` (78 MB). Open it with DuckDB (`pip install duckdb`):

```python
import duckdb
db = duckdb.connect("database/corpus_2026-11-20_auditfix_rulings3.duckdb", read_only=True)
db.sql("select * from screen limit 5").df()
```

| Table | Rows | Contents |
|---|---|---|
| `publication`, `study` | 57 | the source publications |
| `screen` | 151 | one row per screen: library, perturbation type, scale. 121 are `curated`; 30 are `identified_not_curated`, with the reason in `screen_not_curated_reason` |
| `cellular_system`, `intervention` | 151 | cells, organism, donor, antigen receptor; the perturbation |
| `assay_context`, `functional_assay_instance`, `phenotype_readout` | 240 | each measured readout: what was measured, how and when |
| `target` | 60,232 | perturbed genes, with Ensembl identifiers |
| `effect_active` (view) | 1,256,561 | the gene-level effects in use, one row per target per readout (113 screens of 38 studies) |
| `effect_observation` | 1,450,565 | every extracted effect row, including the ones retired by later curation (`effect_active` filters them out) |
| `author_hit_definition` | 5 | each study's own hit rule, where the paper states one |

`author_hit_patch_audit` and `blaeschke_backfill_log` record two curation fixes. The `addgene_*`,
`perturbation_reagent`, `plasmid_design_evidence` and `statistical_contrast` tables are part of the schema
but empty in this release.

### How the database relates to the model tables

The model tables were built from this database file (`BUILD_AUDITFIX.json` records its SHA-256), keeping what
passes the model's inclusion rules:

- **38 studies have effect data** in the database; **33 are in the model tables**. The other five: Fumagalli 2026,
  Gurusamy 2020 and LaFleur 2019 measured fewer than 100 genes in every readout (the model needs at least 100);
  Rathore 2026 was curated after the model's screen set was fixed; Ye 2019 has no signed effect score.
- **19 further studies (36 screens) are catalogued without effect data**, with the reason in
  `screen_not_curated_reason` where one applies.
- **"Screen" means different things.** In the database, a screen is one experiment of a publication (151 in
  total). In the model tables, a screen is one readout of one experimental arm (146). The counts are not
  comparable.

## Model tables

| | |
|---|---|
| Screens | 146 (95 human, 40 mouse, 11 rat) |
| Studies | 33 |
| Perturbation | 103 CRISPR knockout, 9 CRISPR activation, 3 CRISPR interference, 31 other (knock-in and open-reading-frame libraries) |
| Gene-by-screen effects | 1,235,305 |
| Genes | 26,590 identifiers (uppercased gene symbol, shared across species), 26,580 of them measured in at least one screen |

`funcmap download` places these files under one folder. `MANIFEST.json` lists every file with its size and
SHA-256, and `BUILD_AUDITFIX.json` records how they were built from the database.

### `corpus/`: the screens

| File | Contents |
|---|---|
| `obs.csv` | One row per gene per screen (1.24 million rows). The columns are described below. |
| `screens.csv` | One row per screen: study, readout, organism, perturbation type, cell type, antigen receptor, selection, harvest, statistic, number of genes. |
| `screen_extra_meta.csv` | Further protocol fields per screen: time points, stimulation, culture conditions, guides per gene, multiplicity of infection, replicates. |
| `pheno_table.csv` | One row per readout (122): name, readout class, category, measurement method, compartment, reporter gene where the readout is a protein, and a one-paragraph description. |
| `pheno_feats.npz` | Stored encodings of the 122 readouts (text embedding, reporter-protein embedding, category codes). |
| `maps.json` | Integer codes of every categorical field and of the genes. |
| `gene_feats_esm2.csv` | Per-gene columns used by the model's prior-screen table: protein language model embedding (128-d), STRING network embedding (64-d), baseline expression in resting and stimulated T cells, and network degrees. |
| `folds.csv` | The benchmark's held-out units (screens and studies) for the three tasks of the paper. |
| `direction_v3_1/` | Directional hit calls used to train the enriched-hit expert and to score enriched and depleted hits: `matrices.npz` holds gene-by-screen matrices of the effect (`Y`), enriched hits (`E`), depleted hits (`D`) and hits of either direction (`H`); `direction_registry.csv` describes each screen's rule and evidence; `genes.csv` lists the genes. This folder covers 182 screens, a superset of the 146. |

Columns of `obs.csv`:

| Column | Meaning |
|---|---|
| `gene_id`, `gene_u` | Gene identifier (0 to 26,589) and uppercased symbol |
| `target_id` | Ensembl gene identifier of the source organism where it could be resolved (99.6% of rows) |
| `screen_id` | Screen (0 to 145); joins to `screens.csv` |
| `unified_signed` | The effect, in the screen's own units, signed so that **positive means the gene promotes the readout**. For a loss-of-function screen this is the negative of the perturbation's effect. |
| `sig_rz` | `unified_signed` transformed within the screen to zero mean and unit variance, keeping the order |
| `direction` | -1 for loss-of-function perturbations, +1 for gain-of-function |
| `fdr` | The adjusted p-value deposited by the study's authors, where one exists (87 screens) |
| `hit` | 1 or 0 where a hit label exists (105 screens). Where the study states a hit rule, the label is the authors' own call (their published list, or their rule applied to their deposited statistics), and no other rule is used for that screen. Otherwise it is `fdr < 0.1`, or p < 0.05 where only a p-value was deposited. Empty for 41 screens: those whose authors made no hit calls and deposited no p-values (Blaeschke 2023 among them), and those whose label would be constant. |
| other `*_id` columns | Integer codes of the screen's metadata, repeated per row |

The `funcmap` command line takes and returns effects in the other convention (positive means the perturbation
increases the readout) and converts on the way in and out.

### `features/`: gene evidence and stored screen encodings

| File | Contents |
|---|---|
| `cache_sources.npz` | Per-gene embeddings from six sources, each with a presence mask: two gene-text embeddings, two STRING interaction-network embeddings, DepMap dependency profiles, and a protein language model |
| `raw_gene_text.npy`, `raw_gene_text_have.npy` | The gene-text embedding at full width (3,072-d) and its presence mask |
| `sections5.npz` | Per-gene text embeddings of five annotation sections: GO biological process, GO molecular function, GO cellular component, disease associations, gene groups |
| `depmap_columns.npz`, `gene_prior_columns.npz` | Per-gene summary columns: mean DepMap dependency, fraction of dependent cell lines, eight dependency components, and three frequent-hitter summaries |
| `screen_meta.npz` | Stored metadata encodings of the 146 screens (categorical codes, numeric fields, readout and protocol text embeddings, reporter embedding) |
| `context_texts.json` | The protocol text of each screen as embedded, and the text encoder used |
| `levels.json` | Categorical vocabularies and numeric scaling, so that one more screen can be encoded the same way |
| `genes.csv` | Gene identifier, symbol, Ensembl identifiers per organism, number of screens per organism |

## How it was built

Effects and metadata were extracted from the supplementary tables and text of each publication and harmonised
to one schema: values were copied from the authors' tables, not recomputed, and the sign was set from the
authors' description of the contrast. Mouse and rat genes share an identifier with the human gene of the same
uppercased symbol.

## Things to know

- Two screens of Carnevale 2022 (screens 5 and 63) are computed from the same sequencing data as two screens of
  Shifrut 2018 (screens 27 and 113), analysed differently; their gene-level effects correlate at 0.85. The two
  studies are not independent of each other when one is held out.
- Blaeschke 2023 contributes 30 of the 146 screens but only 3,000 of the effects: its library is 100 knock-in
  transcription-factor constructs, and the 30 screens are the arms in which that library was combined with four
  antigen receptors across the study's conditions. Many are timepoints rather than independent experiments: the
  five "Stim" arms of each of three receptors are the five successive stimulations of one repetitive-stimulation
  culture, and "Day 8", "Day 12" and "Day 16" are three harvests of one tonic-signalling culture. The study's
  surface-receptor and combinatorial libraries are not in the model tables.
- Hit labels come from three rules (authors' calls, adjusted p-value, p-value; see `hit` above), so a hit does not
  mean the same thing in every screen.
- Effects are in each screen's own units (log fold changes, scores or z-statistics) and are comparable across
  screens only after standardising within the screen.
- 26 gene symbols of Liu 2026 (104 rows over its 4 screens) are numbers such as `45356`. They are gene names that
  a spreadsheet program turned into dates in the published supplement (the MARCHF and SEPTIN families). They are
  kept as published; the model treats them as separate genes.

## Compared with earlier builds

The model tables keep every identifier of the earlier builds: the same gene, screen, readout and study ids, and
the same benchmark folds. The audit of 20 November 2026 changed the following, and the paper's Figures 4 to 6
were rerun on the result:

- **Effects.** 1,235,305 rows, 3,259 fewer than the build of 30 October 2026. Of the removed rows, 3,174 are
  Henriksson 2019 zeros for genes the authors did not measure; 60 are the reporter genes GFP and RFP of
  Blaeschke 2023, stored as genes; 7 are the control pool of Belk 2022's mini-pool screens, stored as gene
  `CTRL`; and 18 are from Hong 2023 and Chen 2025.
- **Signs.** Two Datlinger 2025 screens (69 and 89) had the opposite sign in earlier builds; the audit corrected
  them. No other screen changed sign.
- **Hit labels.** The authors' own hit rules replace the generic thresholds wherever a study states one (see
  `hit` above).
- **Metadata.** Statistic, `in_vivo`, harvest, cell group and compartment are derived with corrected rules
  (for example, intracellular cytokine stains are `intracellular`, not `secreted`), 12 readouts were renamed to
  what was measured, and the protocol text of 122 screens was re-embedded.

`BUILD_AUDITFIX.json` lists the source of every file and the renamed readouts.

## Sources

Every value in `corpus/` comes from one of these studies. Please cite the original study when you use its data.

| Study | Screens | Organism | DOI |
|---|---|---|---|
| Arce 2025 | 3 | human | [10.1038/s41586-024-08314-y](https://doi.org/10.1038/s41586-024-08314-y) |
| Belk 2022 | 8 | mouse | [10.1016/j.ccell.2022.06.001](https://doi.org/10.1016/j.ccell.2022.06.001) |
| Blaeschke 2023 | 30 | human | [10.1016/j.cell.2023.08.013](https://doi.org/10.1016/j.cell.2023.08.013) |
| Carnevale 2022 | 6 | human | [10.1038/s41586-022-05126-w](https://doi.org/10.1038/s41586-022-05126-w) |
| Chen 2025 | 1 | human | [10.1038/s41586-025-08795-5](https://doi.org/10.1038/s41586-025-08795-5) |
| Cortez 2020 | 1 | mouse | [10.1038/s41586-020-2246-4](https://doi.org/10.1038/s41586-020-2246-4) |
| Curtis 2024 | 3 | human | [10.1101/2024.03.16.583115](https://doi.org/10.1101/2024.03.16.583115) |
| Datlinger 2025 | 8 | human | [10.1038/s41586-025-09507-9](https://doi.org/10.1038/s41586-025-09507-9) |
| Freimer 2022 | 3 | human | [10.1038/s41588-022-01106-y](https://doi.org/10.1038/s41588-022-01106-y) |
| Freitas 2022 | 2 | human | [10.1126/science.abn5647](https://doi.org/10.1126/science.abn5647) |
| Fu 2021 | 3 | mouse | [10.1038/s41586-021-03692-z](https://doi.org/10.1038/s41586-021-03692-z) |
| Henriksson 2019 | 5 | mouse | [10.1016/j.cell.2018.11.044](https://doi.org/10.1016/j.cell.2018.11.044) |
| Hong 2023 | 2 | mouse | [10.1038/s41590-023-01498-x](https://doi.org/10.1038/s41590-023-01498-x) |
| Huang 2021 | 2 | mouse | [10.1016/j.cell.2021.02.021](https://doi.org/10.1016/j.cell.2021.02.021) |
| Johansen 2022 | 2 | mouse | [10.1126/scisignal.abl9169](https://doi.org/10.1126/scisignal.abl9169) |
| Kendirli 2023 | 11 | rat | [10.1038/s41593-023-01432-2](https://doi.org/10.1038/s41593-023-01432-2) |
| Knudsen 2025 | 6 | human | [10.1038/s41586-025-09489-8](https://doi.org/10.1038/s41586-025-09489-8) |
| Kumar 2021 | 1 | mouse | [10.1158/2159-8290.CD-20-1144](https://doi.org/10.1158/2159-8290.CD-20-1144) |
| Legut 2022 | 1 | human | [10.1038/s41586-022-04494-7](https://doi.org/10.1038/s41586-022-04494-7) |
| Lin 2024 | 3 | mouse | [10.1016/j.ccell.2024.02.006](https://doi.org/10.1016/j.ccell.2024.02.006) |
| Liu 2026 | 4 | human | [10.1038/s41586-026-10906-9](https://doi.org/10.1038/s41586-026-10906-9) |
| Long 2021 | 4 | mouse | [10.1038/s41586-021-04109-7](https://doi.org/10.1038/s41586-021-04109-7) |
| Loo 2020 | 2 | mouse | [10.1016/j.immuni.2020.07.010](https://doi.org/10.1016/j.immuni.2020.07.010) |
| McCutcheon 2023 | 4 | human | [10.1038/s41588-023-01554-0](https://doi.org/10.1038/s41588-023-01554-0) |
| Schlabach 2023 | 3 | human, mouse | [10.1172/JCI163096](https://doi.org/10.1172/JCI163096) |
| Schmidt 2022 | 7 | human | [10.1126/science.abj4008](https://doi.org/10.1126/science.abj4008) |
| Shifrut 2018 | 4 | human | [10.1016/j.cell.2018.10.024](https://doi.org/10.1016/j.cell.2018.10.024) |
| Szeto 2022 | 1 | mouse | [10.1038/s41590-022-01378-w](https://doi.org/10.1038/s41590-022-01378-w) |
| Ting 2018 | 4 | human | [10.1038/s41592-018-0149-1](https://doi.org/10.1038/s41592-018-0149-1) |
| Umhoefer 2026 | 2 | human | [10.1016/j.immuni.2025.10.020](https://doi.org/10.1016/j.immuni.2025.10.020) |
| Wang 2021 | 6 | human | [10.1158/2159-8290.CD-20-1243](https://doi.org/10.1158/2159-8290.CD-20-1243) |
| Wei 2019 | 2 | mouse | [10.1038/s41586-019-1821-z](https://doi.org/10.1038/s41586-019-1821-z) |
| Zhao 2021 | 2 | mouse | [10.1016/j.celrep.2021.110083](https://doi.org/10.1016/j.celrep.2021.110083) |

The gene features in `features/` are derived from DepMap, STRING, NCBI Gene, the Gene Ontology and protein and
text embedding models; the paper's Methods give the versions.

## Licence

The database and the model tables are released under the
[Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/)
(CC BY 4.0). You may share and adapt them for any purpose, including commercial use, provided you credit this
database (see [Citation](#citation)).

- **Please also cite the original studies.** Every effect value comes from one of the studies listed under
  [Sources](#sources). Citing them is a request, not a condition of the licence.
- **The studies' own files are not redistributed here.** The database holds harmonised values with references
  to their source. The supplementary files, papers and raw data of each study remain under the terms of their
  publishers.
- **Gene features** in `features/` are derived from DepMap, STRING and the Gene Ontology (each CC BY 4.0) and
  from NCBI Gene (public domain); credit those sources when you use the features.

## Citation

```bibtex
@article{mao2026tcellfunction,
  title  = {Predicting T-cell Function beyond the Transcriptome},
  author = {Mao, Yuncong and Dann, Emma and Zou, Jiaru and Zhang, Harrison and Wu, Sean and
            Hartman, Austin and Choi, Yejin and Marson, Alexander and Prichard, Jonathan and
            Roth, Theo and Zou, James},
  year   = {2026},
  note   = {Preprint}
}
```
