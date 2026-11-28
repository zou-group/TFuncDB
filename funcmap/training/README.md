# Training

Training needs the assets folder (the database; see the main README) and one GPU with 80 GB of memory.
Run the commands from the repository folder.

## Train the model

```bash
export FUNCMAP_ASSETS=/path/to/assets
python training/train.py --out runs/
```

This one command trains everything and writes the result to `runs/weights/`. Use the new weights with:

```bash
funcmap predict --weights runs/weights --screen screen.yaml --measured measured.csv --out results/
```

`train.py` runs four stages in order. If it is interrupted, give the same command again: finished stages are
skipped, and an unfinished stage 1 continues from the configurations it had completed.

| Stage | What it does | Time | GPU memory |
|---|---|---|---|
| 1. select | Trains H, the model that predicts effects, with 15% of the studies held back. Sixteen settings are tried for 300 steps each, and the best six are trained for up to 2,000 steps (`--top` changes the number). The held-back studies decide which setting wins and after how many steps to stop. | 2.7 h (A100) | 60 GB |
| 2. refit | Trains H again with the winning setting, now on every study, and stops at the step chosen in stage 1. This is the H that is released. | 3 min for the 250 steps of the released weights (A100); about 12 min per 1,500 steps | 68 GB |
| 3. expert | Trains the E expert, the model that ranks hits that increase the readout: 200 further steps from H on the screens that have hit calls. | 2 min (A100) | 19 GB |
| 4. export | Writes H and the expert as `runs/weights/` (two weight files and `config.json`). | seconds | none |

Times are those of the released weights, on an NVIDIA A100 80GB.

## Test your installation first

```bash
python training/train.py --out test_runs/ --quick
```

`--quick` runs the same four stages with short schedules and takes 25 minutes on an NVIDIA A100 80GB. It tells
you that training works on your machine. It does not reproduce the released model.

## Train with your own screens

You can add screens of your own to the database and train on the extended database. Each screen needs two
files.

**1. The effects file** has one row per gene of your screen, for every gene you measured:

```csv
gene,effect,fdr
AARS2,-0.00058403,1
ABCB6,0.029825,1
CBLB,0.89461,0.000413
CD3E,-0.52885,8.7e-05
...
```

| Column | Meaning |
|---|---|
| `gene` | gene symbol or Ensembl gene ID |
| `effect` | effect of the perturbation on the readout; positive means the perturbation increased it. Any scale (log fold change, z-score); it is standardised within the screen. |
| `fdr` (optional) | adjusted p-value. Genes with `fdr` below 0.1 are labelled hits, as in the rest of the database. |
| `hit` (optional) | 1 or 0, if you prefer to give your own hit calls instead of `fdr` |

The column names of the standardization schema are accepted as well: `target_name` or `target_id` for the gene,
`effect_logfc` and `effect_fdr`.

A hit with a positive effect counts as an enriched hit and one with a negative effect as a depleted hit. Without
`fdr` or `hit` the screen still trains H, but it cannot train the E expert.

**2. The screen description** is a YAML file, the same kind `funcmap predict` takes. It can use the field names
of the immune-screen standardization schema (`SCHEMA.md` of the immune-screen-standardization repository):

```yaml
phenotype_name: proliferation
phenotype_description: Isolated T cells were activated, transduced with a genome-wide sgRNA library, stained
  with CFSE, re-stimulated, and CFSE-high and CFSE-low populations were sorted for sequencing.
organism_ontology_term_id: NCBITaxon:9606          # human
intervention_mode: CRISPRn
cellular_system_ontology_term_id: CL:0000084       # CD3+ T cell
cellular_system_AIRR_class: TCR
assay_selection_pressure_category: proliferation
phenotype_category: proliferation
phenotype_method: proliferation_dye
effect_statistical_test: MAGeCK
assay_stimulation: ImmunoCult
assay_harvest_timepoint: 3d after re-stimulation
cellular_system_replicates_n: 4

study: Example lab 2026                 # your study: screens of one study are never prior data for each other
readout_compartment: whole_cell_fate    # where the readout is measured
```

`study` and `readout_compartment` have no schema counterpart. `funcmap fields` lists every field, its schema
name and the values it accepts. A schema value the database has no level for is described to the model as
`other`, and schema fields the model does not read are accepted and named in the output.
[`examples/new_screen/`](../examples/new_screen) holds a complete pair of files.

**3. Add the screen, then train:**

```bash
funcmap add-screen --screen my_screen.yaml --effects my_effects.csv --out my_assets/
export FUNCMAP_ASSETS=my_assets
python training/train.py --out my_runs/
funcmap predict --weights my_runs/weights --screen screen.yaml --measured measured.csv --out results/
```

`funcmap add-screen` writes `my_assets/`, a copy of the database with your screen added; the original assets
folder is not changed. It prints what it read: how many genes were recognised, how many hits, and how each field
was understood. To add several screens, run it once per screen, each time starting from the folder the previous
run wrote (`--assets my_assets --out my_assets_2`).

Things to know:

- A screen needs at least 70 genes that the database knows. Genes the database does not know are left out and
  counted in the output.
- A screen trains the E expert only if it has at least 260 genes and at least one enriched hit.
- Give all screens of one study the same `study`, so that they are held back together during training.
- The added screen also becomes prior data for `funcmap predict --assets my_assets`, with or without training.
- The files of the original database are linked, not copied, so `my_assets/` stays small; `--copy` copies them.

## The four stages as separate commands

`train.py` only calls these. Run them yourself if you want to change a stage or put the stages in separate jobs.

```bash
python training/train_h.py --out runs/
```
Stage 1, select. Writes `runs/select/all_studies.done.json`, the record of every setting tried, the setting
chosen and the stopping step. The checkpoint it writes next to it has not seen the held-back studies and is
not the final model.

```bash
python training/train_h.py --out runs/ --refit-from runs/select/all_studies.done.json
```
Stage 2, refit. Reads the record of stage 1 and trains H on every study. Writes `runs/refit/all_studies.pt`.

```bash
python training/train_expert.py --h-checkpoint runs/refit/all_studies.pt --out runs/expert
```
Stage 3, expert. Starts from the H of stage 2. Writes `runs/expert/all_studies_expert.pt`.

```bash
python training/export_weights.py --h runs/refit/all_studies.pt --expert runs/expert/all_studies_expert.pt --out runs/weights
```
Stage 4, export. Writes the folder that `funcmap predict --weights` reads.

## Folds of the benchmark

The paper's benchmark predicts each study with a model that never saw it. To train one of those models, name
the study to hold out:

```bash
python training/train_h.py --study "Arce 2025" --out runs/
python training/train_expert.py --study "Arce 2025" --h-checkpoint runs/folds/Arce_2025.pt --out runs/folds_expert
```

There is no refit stage here: the held-out study and the held-back studies stay out of training.

## How the scripts relate to the ones that trained the paper's models

`train_h.py` is the script that trained the published folds with these changes: it imports the vendored modules
of `funcmap/_upstream`; it can train with no study held out and has the refit stage (`--refit-from`); an
interrupted run continues from its finished configurations; and the refit reads its schedule from the select
stage. `train_expert.py` is a self-contained port of the expert training. The released weights were produced by
these scripts, through `training/train.py`. The models of the paper's benchmark were trained with the lab's
copies; how the public scripts were checked against those:

- **Export.** From the same checkpoints, `export_weights.py` writes weight files that are byte for byte those of
  the lab's export tool.
- **Expert.** 45 steps through the lab script twice and through `train_expert.py` once, on the same GPU and from
  the same checkpoint. All three runs drew the same source screens in the same order. Training on GPU is not
  bit-reproducible, so the weights were compared with the rerun of the lab script as the yardstick: the largest
  weight difference between `train_expert.py` and the lab script (head 0.028, H module 0.019, adapters 0.005)
  is the same size as between the two runs of the lab script (0.028, 0.017, 0.007).
- **H.** Both scripts print the same training and inner-validation split and the same step-0 validation
  (Spearman 0.15174, AUROC 0.78186). A training-step comparison of the two needs an 80 GB GPU and was not run.

The released weights were trained on an NVIDIA A100 80GB with these scripts, on the audited database of the
release. The stages were run as the separate commands below, which is what `training/train.py` runs:

```bash
python training/train_h.py --out runs --top 6
python training/train_h.py --out runs --refit-from runs/select/all_studies.done.json
python training/train_expert.py --h-checkpoint runs/refit/all_studies.pt --out runs/expert
python training/export_weights.py --h runs/refit/all_studies.pt --expert runs/expert/all_studies_expert.pt --out runs/weights
```

Training on GPU is not bit-reproducible, and results differ slightly between runs and between GPU models.

An interrupted `train_h.py` run can be started again with the same command. Each configuration trains from its
own seed and a fresh model, so the configurations that had finished are read from `<name>.resume.pt` in the
output folder and only the unfinished ones are trained.
