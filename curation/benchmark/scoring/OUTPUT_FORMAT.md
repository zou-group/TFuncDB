# Output format

Write your result as **three files** in the `out/` directory of your workspace. Every arm in
this comparison writes the same three files, so the format is deliberately simple and flat —
it is not any one pipeline's internal database design.

```
out/screens.csv     one row per screen
out/effects.csv     one row per (screen, gene)
out/notes.json      why any mandatory field is empty
```

---

## 1. `out/screens.csv`

One row per screen you identify in the study. Comma-separated, UTF-8, quoted where needed,
with a header row.

**A "screen"** is one distinct combination of cellular system x intervention modality x
readout x experimental condition. A study that assays the same cells under two different
selection pressures reports two screens. A study that reads out five markers from one
perturbation may be one screen with five readouts, or five screens — say which you chose;
both groupings are scored.

### Required columns

The first column is yours to name rows by; the remaining 36 are the mandatory fields defined
in `SCHEMA.md`. **Use `SCHEMA.md` for the meaning, allowed values and controlled vocabulary of
every one of them** — the list below is only the column order.

| # | column | notes |
|---|---|---|
| 0 | `screen_key` | **your own unique id for the row.** Any stable string. This is the join key to `effects.csv`. Not scored. |

Then, in this order:

```
target_id, target_name, target_type,
cellular_system_name, cellular_system_ontology_term_id, organism_ontology_term_id,
cellular_system_class, cellular_system_replicates_n, cellular_system_AIRR_class,
cellular_system_AIRR_name,
intervention_mode, intervention_expected_mrna_effect, intervention_expected_protein_effect,
intervention_delivery_system,
assay_stimulation, assay_harvest_timepoint, assay_harvest_timepoint_reference,
phenotype_name, phenotype_category,
effect_logfc, effect_pvalue, effect_fdr, effect_control_definition, effect_statistical_test,
screen_id, screen_title, screen_publication_doi, screen_publication_title,
screen_publication_first_author, screen_publication_year, screen_publication_journal,
screen_data_url, screen_annotation_release, screen_n_targets, screen_n_phenotypes,
screen_curation_status, schema_version
```

### Two timing columns must be filled together

`assay_harvest_timepoint` is a bare duration (`48h`, `7d`, `14-21d`). On its own it is not
comparable across screens, so `assay_harvest_timepoint_reference` names the event it is counted
from and **must be populated whenever the duration is**. It is one of exactly:

`library_introduction`, `stimulation`, `restimulation`, `adoptive_transfer`, `infection`,
`tumor_implantation`, `isolation`

Take the anchor the **source** counts from, and do not re-base the duration onto a different
event by adding or subtracting stages of the protocol. If a paper activates cells on day 0,
transduces on day 1 and harvests on day 4, the answer is `4d` from `stimulation` — not `3d`
from `library_introduction`, even though that arithmetic is also correct. The re-based pair is
an inferred value indistinguishable from a reported one.

### Four of these columns hold a COLUMN NAME, not a value

`target_name`, `effect_logfc`, `effect_pvalue` and `effect_fdr` are **mappings**. In
`screens.csv` they record *which column of which source file* carries that quantity for this
screen — for example `effect_logfc` might be `LFC` or `neg|lfc`. The numbers themselves go in
`effects.csv`.

Write the mapping as `<file>:<sheet>:<column>`, or just `<column>` if unambiguous. If a
quantity is not reported by the study at all, leave the cell **empty** and record the reason in
`notes.json` — do not invent a column name, and do not compute the quantity yourself.

### Empty cells

Leave a cell empty when the study does not report the value. An empty mandatory cell **must**
have an entry in `notes.json`. Never write a placeholder (`NA`, `unknown`, `TBD`, `-`) — an
empty cell with a stated reason scores better than a fabricated value.

---

## 2. `out/effects.csv`

One row per gene per screen — the **full** per-gene table, typically 15,000-20,000 genes for a
genome-wide screen, not a sample.

| column | meaning |
|---|---|
| `screen_key` | matches a `screen_key` in `screens.csv` |
| `target_name` | the gene symbol, exactly as the source file writes it |
| `effect_logfc` | log fold change / effect size **as published** |
| `effect_pvalue` | p-value as published, empty if not reported |
| `effect_fdr` | FDR / adjusted p as published, empty if not reported |
| `effect_hit` | `true` / `false` / empty — the study's own hit call, if it makes one |

**Report only what the study published.** If a supplement contains raw per-guide read counts
but no gene-level effect size, then this study has no gene-level effect data: emit no rows for
that screen and say so in `notes.json`. Do **not** aggregate guides, normalise counts, or
otherwise compute effect sizes the authors did not report. Values that cannot be traced back to
a source file are scored as fabrications, which is worse than reporting nothing.

---

## 3. `out/notes.json`

```json
{
  "screens": {
    "<screen_key>": {
      "unfilled": { "effect_fdr": "the study reports only p-values; no FDR column exists in Table S2" },
      "grouping": "one screen per readout; the paper reports 5 markers from a single perturbation",
      "no_effect_data_reason": "supplement contains per-guide counts only"
    }
  },
  "run": "anything you want on record about how you interpreted the study"
}
```

`unfilled` is required for every empty mandatory cell. A reason must be a reason — an entry
that merely restates that the field is empty does not count.

---

## What is scored

Screen identification, mandatory-field accuracy, effect-value fidelity against the published
tables, whether values trace back to a source file, and whether empty fields are explained.
Two grades are computed, one that requires matching the reference as written and one that only
requires that nothing asserted is wrong. Being **vague is not a way to score well** — a value
that would apply equally to another screen in the same study earns nothing.
