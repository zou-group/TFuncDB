# Grading specification — curator vs general-purpose agents

*Draft, 2026-08-30. Freeze before the first scored run.*

Two grades are reported for every run. They differ in **exactly two places** and are
identical everywhere else, so the gap between them is interpretable: it measures how much
of a result rests on those two judgement calls and nothing else.

| | **EXACT-CONFORMANCE** | **INFORMATION-RECOVERY** |
|---|---|---|
| question it answers | would this record pass as a drop-in replacement for the hand curation? | did the agent recover the science without asserting anything false? |
| screen set | scored per screen row, as written | scored per screen *tuple* (see §1) |
| descriptive field, less specific than truth | 0.5 | 1.0 |
| everything else | identical | identical |

Neither is "the" answer. They bracket it. The cross-arm headline uses
information-recovery, because arms differ in grouping and formatting conventions nobody
cares about; the "can this replace hand curation" claim uses exact-conformance.

---

## 0. Field classes

The 36 MUST fields are not one population. They are scored in three separate denominators
and never pooled into a single accuracy number.

### 0a. DERIVED / LOOKUP — 10 fields, scored as *build correctness*, not accuracy

`target_id`, `target_type`, `intervention_expected_mrna_effect`,
`intervention_expected_protein_effect`, `screen_id`, `screen_n_targets`,
`screen_n_phenotypes`, `screen_annotation_release`, `screen_curation_status`,
`schema_version`.

These are deterministic functions of things already decided — a sha1, a count, a lookup, or
a table in SCHEMA.md. Whether an arm implements the rule is a real and interesting
difference, but it is not "misread the Methods", and mixing it into extraction accuracy is
what produced the `intervention_expected_mrna_effect` artifact already documented in
`README.md` (curator derives `none` for CRISPRn from the schema's own mode table; all four
ground truths say `down` under a superseded convention — the reference is wrong, not the
agent). Reported as *rule implemented / rule not implemented / rule implemented wrongly*.

### 0b. EXACT — 10 fields, never judged, identical at both levels

| subclass | fields |
|---|---|
| closed vocabulary (5) | `cellular_system_class`, `cellular_system_AIRR_class`, `intervention_mode`, `intervention_delivery_system`, `phenotype_category` |
| ontology CURIE (2) | `cellular_system_ontology_term_id`, `organism_ontology_term_id` |
| numeric (1) | `cellular_system_replicates_n` |
| identifier (2) | `screen_publication_doi`, `screen_publication_year` |

Exact match after normalisation. **No LLM judge ever sees these.** There is no coherent
lenient reading of CRISPRi-vs-CRISPRa, and a judge asked whether "2 donors" and "4 donors"
are equivalent may well reason that both denote a small replicate count — which is how the
now-disabled validator once inflated a run to a spurious 36/36 by writing `2` against a
truth of `4`.

Ontology fields get **hierarchy credit in both levels**: a CL term that is a descendant of
the truth term is correct, provided the source supports it (§2, `unsupported`). This is
correctness, not leniency.

### 0c. MAP — 4 fields, not string-scored

`target_name`, `effect_logfc`, `effect_pvalue`, `effect_fdr` declare *which source column*
carries the value. Comparing the declared column name to a ground-truth string measures the
wrong thing. Scored binary as **mapping resolves / does not resolve**; whether the mapped
column carries the right numbers is measured directly by the effect-fidelity tier.

### 0d. DESCRIPTIVE — 11 scored fields, judged (§2)

Short constrained text (5): `cellular_system_name`, `cellular_system_AIRR_name`,
`phenotype_name`, `screen_publication_first_author`, `screen_publication_journal`.

Free text (7): `screen_title`, `screen_publication_title`, `assay_stimulation`,
`assay_harvest_timepoint`, `effect_control_definition`, `effect_statistical_test`,
~~`screen_data_url`~~.

`screen_data_url` is **excluded from scoring at both levels**: a publisher landing page is
not recoverable from the PDF and supplements, so it is not a fair extraction target. This
carries over the same exclusion made by the legacy scorer, and applies to all arms equally.

---

## 1. Screen nomination

**Exact-conformance.** Recall, precision and F1 over screen rows, via the existing
alignment matcher. A paper with 4 ground-truth screens and 5 extracted screens takes a
precision hit.

**Information-recovery.** Both the ground truth and the prediction are flattened to
*screen tuples* — `(cellular_system x intervention_mode x readout x condition)` — and
scored as set overlap. This is the level the user's example lives at: a study with 4 main
screens plus 1 validation screen, where the ground truth recorded only 4, does not penalise
the arm that found 5.

Flattening also fixes the mirror-image case, which is the more common one in this corpus.
Curator returns henriksson as **1 screen carrying 5 readouts** against a ground truth of
**5 screens**, and rasa2 as 3 against 6. The information is all present; only the grouping
differs. Scoring row-to-row charges that as a recall failure; scoring tuple-to-tuple does
not. Leniency has to be symmetric or it silently rewards over-splitting and punishes
under-splitting for the same underlying correctness.

### The guard: an extra screen is forgiven only if it is real

Without a guard, "extra screens don't count against you" means precision is unscored, and
an arm that emits 50 screens per study grades perfectly. Every unmatched extracted screen
is therefore triaged, **deterministically first**:

| verdict | test | effect |
|---|---|---|
| `genuine` | carries effect rows distinct from every matched screen's, and those rows are source-traceable (values appear verbatim in a staged source file) | forgiven |
| `duplicate` | effect rows are a near-copy of another screen's | penalised as a false positive |
| `fabricated` | carries no effect rows, or rows that trace to no source file | penalised as a false positive, **and** counted in the fabrication metric |

Only screens the deterministic test cannot resolve go to a judge, with the manuscript in
context. Note this reuses the source-traceability machinery already specified for the
effect tier — the same check that detects the Dong-2019 failure mode where the legacy
pipeline computed 21,748 effect sizes the paper never published.

---

## 2. Descriptive fields: five verdicts, two levels

The judge grades each value against **the ground truth *and* the source** (the manuscript
Methods, plus the table legend for `effect_*` fields). Grading against the ground truth
alone cannot distinguish a correct elaboration from an invented one, and this experiment
exists to measure exactly that difference.

| verdict | meaning | exact-conf. | info-recovery |
|---|---|---|---|
| `equivalent` | same referent, differs only in surface form — "day 9" vs "approximately day 9 after initial T-cell activation" | 1.0 | 1.0 |
| `underspecified` | strictly less information than truth, not contradicted, and non-vacuous — "anti-CD3/CD28" against "anti-CD3/CD28 Dynabeads, 1:1 bead:cell, 48 h" | **0.5** | **1.0** |
| `overspecified` | more information than truth, **and the source supports it** | 1.0 | 1.0 |
| `contradicted` | any change in referent: gene, cytokine, cell type, modality, timepoint, library, statistic, or direction | 0.0 | 0.0 |
| `unsupported` | not contradicted by the truth, but not supported by any source either — a plausible invention | 0.0 | 0.0 |
| *(empty)* | field left blank | 0.0 | 0.0 |

`underspecified` is the only row that differs, and it is the row the current binary judge
silently rounds **up**. An underspecified value is not reproducible — a reader cannot
rebuild the assay from it — but it is not a fabrication either, and collapsing it into
either neighbour destroys the distinction this experiment is trying to measure.

Empty is not "not wrong". Empty scores 0 at both levels, and MUST-coverage is reported
alongside, so silence is never a winning strategy.

### The vacuity guard

"As long as it is not wrong, it is 100% correct" has a degenerate optimum: write values
that are unfalsifiable. `assay_stimulation: "T cells were stimulated"` is not wrong.
Vagueness is precisely what a general-purpose agent with no schema discipline produces, so
without a guard the information-recovery metric would favour arms B and C for the wrong
reason.

A value earns `underspecified` (rather than `vacuous`) only if it is **discriminative** —
it distinguishes this screen from the study's sibling screens. Checked deterministically
first: if a descriptive field holds an identical value across screens that the ground truth
distinguishes *on that field*, it is `vacuous` by construction. Residual cases go to the
judge with the sibling values shown. `vacuous` scores **0.0 at both levels**.

### Reporting

Even where `underspecified` is not deducted, it is **counted and reported**. A run scoring
1.00 on information-recovery with 40% of its fields underspecified is a visibly different
object from one scoring 1.00 with 5%, and the two must not be presentable as the same
result.

---

## 3. Judges

A single judge: **`gpt-5`**. It is not an arm model.

This is deliberately the conservative choice for the claim being tested. The system under
test (curator) is built on `claude-opus-4-8`, so a `gpt-5` judge is **rival-vendor to
curator and same-vendor to the GPT arm**. Any judge-family bias therefore runs *against*
curator: a curator win under this judge cannot be attributed to a friendly grader, while a
curator loss is ambiguous and would need a second judge to interpret. That asymmetry is
stated here so it is not discovered later.

Judges are batched **one call per (run, screen)** covering all 12 descriptive fields at
once, with the study's Methods section held in a cached prefix. The judge never sees which
arm produced a value, and screen order is shuffled per call.

**BERTScore is not blended into any headline number.** The legacy scorer's
`0.5 x judge + 0.5 x rescaled-BERTScore` cannot be interpreted — nobody can say what 0.72
means — and BERTScore rewards surface semantic similarity, which is the same signal a
plausible fabrication emits. Retained as a separate diagnostic column.

---

## 4. What gets reported

Per arm, per study, per repeat, both levels:

* screen recall / precision / F1 (row-level and tuple-level), with the unmatched-screen triage
* EXACT-class accuracy (judge-free)
* DESCRIPTIVE-class score, plus the verdict histogram (`equivalent` / `underspecified` /
  `overspecified` / `contradicted` / `unsupported` / `vacuous` / empty)
* MAP-class resolution rate
* DERIVED-class rule implementation
* MUST coverage (non-empty rate)
* the **exact-conformance to information-recovery gap**, as a metric in its own right —
  curator's current published numbers are 0.693 strict against 0.860 semantic, so 17 points
  of the headline already rest on judge generosity, and that gap can differ systematically
  between arms
* inter-judge agreement
