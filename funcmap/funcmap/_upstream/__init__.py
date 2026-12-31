"""Research modules of the published model, vendored as they were run.

The files in this folder are copies of the modules that produced the published results; PROVENANCE.json lists the
sha256 of every original and the few edits made (references to lab file-system locations were replaced). They
import each other by their original top-level names, so `activate()` puts this folder on `sys.path` and points
them at the assets folder before importing them. Nothing outside this package should import them directly.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
_ACTIVE: SimpleNamespace | None = None


def activate(assets: str | os.PathLike) -> SimpleNamespace:
    """Import the vendored modules against one assets folder. Returns them as a namespace."""
    global _ACTIVE
    assets = Path(assets).resolve()
    if _ACTIVE is not None:
        if _ACTIVE.assets != assets:
            raise RuntimeError("the model code is already bound to another assets folder in this process")
        return _ACTIVE
    os.environ["FUNCMAP_ASSETS"] = str(assets)
    os.environ["FM_DATA_DIR"] = str(assets / "corpus")
    # Settings that change the table layout must stay at the values the weights were trained with.
    for name in ("KUMO_SIZE", "KUMO_GENE_PC", "KUMO_MAX_CONTEXT", "TABFM_TAUS", "TABFM_BETAS", "TABFM_TOPKS",
                 "TABFM_TOPM", "R1_CONTEXT_K", "FM_DIM"):
        if name in os.environ:
            raise RuntimeError(f"unset {name}: it changes the model inputs and the released weights assume the default")
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import hmodel, fullid, kumo_ft, kumo_arm, train_sgsa_rung1          # noqa: E401
    from anchor_rerouting import AnchorScreenRerouter
    from train_funcmap2 import load
    _ACTIVE = SimpleNamespace(assets=assets, H=hmodel, F=fullid, K=kumo_ft, kumo_arm=kumo_arm, R1=train_sgsa_rung1,
                              AnchorScreenRerouter=AnchorScreenRerouter, load=load)
    return _ACTIVE
