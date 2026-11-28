"""Turn a corpus screen into the two input files, as a worked example of the input format.

The measured genes are a random sample of the screen's genes. Effects are written in the perturbation
convention (positive = the perturbation increases the readout), which is what `funcmap predict` expects.
The released model was trained on every corpus screen, so predictions for an example made this way are not a
test of the model; the published benchmark is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import spec as S
from .corpus import Corpus


def write_example(assets, screen_id: int, k: int, out_dir, seed: int = 0) -> dict:
    corpus = Corpus(assets)
    if not 0 <= screen_id < corpus.n_screens:
        raise SystemExit(f"screen ids run from 0 to {corpus.n_screens - 1}")
    description = corpus.describe_screen(screen_id)
    sp = S.parse(description, corpus.levels)
    rows = corpus.df[corpus.df.screen_id == screen_id]
    rows = rows[np.isfinite(rows.unified_signed)]
    pick = rows.sample(n=min(k, len(rows)), random_state=seed)
    symbols, _ = corpus.gene_label(pick.gene_id.to_numpy(), sp.organism)
    measured = pd.DataFrame(dict(gene=symbols, effect=pick.unified_signed.to_numpy() * sp.modality_sign))
    truth = pd.DataFrame(dict(gene=corpus.gene_label(rows.gene_id.to_numpy(), sp.organism)[0],
                              effect=rows.unified_signed.to_numpy() * sp.modality_sign))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    import yaml
    (out / "screen.yaml").write_text(yaml.safe_dump(description, sort_keys=False, allow_unicode=True, width=100))
    measured.to_csv(out / "measured.csv", index=False)
    truth.to_csv(out / "all_measured_effects.csv", index=False)
    return dict(screen_id=int(screen_id), study=description["study"], readout=description["readout_name"],
                measured_genes=int(len(measured)), genes_in_screen=int(len(rows)), files=sorted(p.name for p in out.iterdir()))
