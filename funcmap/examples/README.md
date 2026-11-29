# Example

`liu_tumor_abundance/` is a genome-wide CRISPR knockout screen in human T cells, read out in vivo as the
abundance of each knockout in tumors (Liu et al., *Nature* 2026, [10.1038/s41586-026-10906-9](https://doi.org/10.1038/s41586-026-10906-9);
the study of the paper's Figure 6), taken from the corpus:

| File | Contents |
|---|---|
| `screen.yaml` | the screen description |
| `measured.csv` | 50 randomly chosen genes with their measured effect |
| `all_measured_effects.csv` | every gene of the screen, to compare predictions with |

```bash
funcmap check   --screen examples/liu_tumor_abundance/screen.yaml --measured examples/liu_tumor_abundance/measured.csv
funcmap predict --screen examples/liu_tumor_abundance/screen.yaml --measured examples/liu_tumor_abundance/measured.csv --out results/
```

Because `study` names a corpus study, that study's screens are not used as prior data for the prediction.

This screen is one FuncMap predicts well. In the paper's benchmark, where a model that never saw the Liu study
predicted it from 50 measured genes (mean of five runs), the predicted effect reached Spearman 0.35 with the
measured effects, and enriched and depleted hits were ranked with AUROC 0.84 and 0.91. The released weights
were trained on every study including this one, so agreement with `all_measured_effects.csv` here is not a test
of the model; those benchmark numbers are. Make your own example from any corpus screen with
`funcmap example --screen-id <0..145> --k 50 --out my_example/`.

## A screen to add to the database

`new_screen/` holds the two files that `funcmap add-screen` takes (see [`training/README.md`](../training/README.md)):

| File | Contents |
|---|---|
| `screen.yaml` | the screen description, written with the field names of the immune-screen standardization schema |
| `effects.csv` | every gene of the screen: `gene`, `effect` and `fdr` |

```bash
funcmap add-screen --screen examples/new_screen/screen.yaml --effects examples/new_screen/effects.csv --out my_assets/
```

It is the proliferation screen above under another study name, so it shows the format and lets you try the
commands. The database already has this screen: do not keep it in a database you train a real model on.
