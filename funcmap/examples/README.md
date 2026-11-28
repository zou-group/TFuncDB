# Example

`carnevale_proliferation/` is a genome-wide CRISPR knockout screen for proliferation of primary human T cells
(Carnevale et al., *Nature* 2022, CC BY 4.0), taken from the corpus:

| File | Contents |
|---|---|
| `screen.yaml` | the screen description |
| `measured.csv` | 50 randomly chosen genes with their measured effect |
| `all_measured_effects.csv` | every gene of the screen, to compare predictions with |

```bash
funcmap check   --screen examples/carnevale_proliferation/screen.yaml --measured examples/carnevale_proliferation/measured.csv
funcmap predict --screen examples/carnevale_proliferation/screen.yaml --measured examples/carnevale_proliferation/measured.csv --out results/
```

Because `study` names a corpus study, that study's screens are not used as prior data for the prediction.
This screen was computed from the same sequencing data as a screen of Shifrut et al. (*Cell* 2018), which
stays in the prior data, so the prediction here has a near-copy of the answer to draw on.
The released weights were nevertheless trained on this screen, so agreement with `all_measured_effects.csv`
here is not a test of the model. Make your own example from any corpus screen with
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
