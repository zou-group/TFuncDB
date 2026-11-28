"""B6 exactly as the baseline computes it, as a first-class model input, plus diagnostics.

The earlier "retrieval + residual" experiment was NOT a clean test: the residual was correcting the
LEARNED retrieval, which had collapsed to the gene-mean floor (0.111). Correcting a broken base
answers nothing. This module produces the ACTUAL B6 estimate so the residual has something strong to
correct.

B6 = softmax(metadata-cosine / tau) over eligible source screens, weighted mean of gene g's own
measured value. Reproduced here bit-for-bit from `baselines.screen_meta_vectors` + `softmax_weights`.

LOW-RANK FALLBACK. ~61.5% of otherwise-usable source screens are dropped because they lack the
target gene. Optionally substitute a TRAINING-ONLY low-rank estimate for those, down-weighted by
lambda so imputed and directly-observed values are not trusted equally:

    y = ( sum_direct w_j Y_gj  +  lambda * sum_imputed w_j Ytilde_gj )
        / ( sum_direct w_j     +  lambda * sum_imputed w_j )

lambda = 0 reproduces B6 exactly, which is the control.

Returns per observation:
    b6_pred, n_neighbors, max_sim, mean_sim, weighted_var,
    n_same_study, n_same_readout, w_direct_frac, n_direct, n_imputed
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATS = ["b6_pred", "n_nbr", "max_sim", "mean_sim", "wvar", "n_same_study",
         "n_same_readout", "w_direct_frac", "n_direct", "n_imputed"]
TAU = 0.1


def meta_vectors(scr: pd.DataFrame, pf: dict) -> np.ndarray:
    cats = ["imode", "cell_grp", "airr3", "pressure", "compartment", "harv_bucket",
            "category", "pmethod", "stat"]
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    oh = nrm(pd.get_dummies(scr[cats].astype(str), dummy_na=False).to_numpy(np.float32))
    txt = nrm(pf["text"][scr.pheno_id.to_numpy()])
    return nrm(np.hstack([oh, txt]).astype(np.float32))


def build(df: pd.DataFrame, scr: pd.DataFrame, pf: dict, Y: np.ndarray, O: np.ndarray,
          blocked: dict[int, set], lam: float = 0.0, YLR: np.ndarray | None = None,
          tau: float = TAU) -> np.ndarray:
    """(n_obs, len(FEATS)) float32. Y/O must be TRAINING-ONLY. `blocked[s]` = screens barred for
    target screen s under this rung (its own id, siblings, study or readout)."""
    s_sorted = scr.sort_values("screen_id")
    V = meta_vectors(s_sorted, pf)
    S = V @ V.T
    n_screen = Y.shape[1]
    study = s_sorted.study.to_numpy()
    canon = s_sorted.canon.to_numpy()
    has_data = O.sum(0) > 0

    out = np.zeros((len(df), len(FEATS)), np.float32)
    gid = df.gene_id.to_numpy(); sid = df.screen_id.to_numpy()
    for s in np.unique(sid):
        rows = np.where(sid == s)[0]
        g = gid[rows]
        elig = has_data.copy()
        elig[list(blocked.get(int(s), set()) | {int(s)})] = False
        cand = np.where(elig)[0]
        if len(cand) == 0:
            continue
        sim = S[s, cand]
        w = np.exp((sim - sim.max()) / tau)
        direct = O[np.ix_(g, cand)] > 0                       # (n_rows, n_cand)
        Yd = Y[np.ix_(g, cand)]
        wd = direct * w[None, :]
        num, den = (wd * Yd).sum(1), wd.sum(1)
        n_imp = np.zeros(len(g), np.float32)
        if lam > 0 and YLR is not None:
            imp = (~direct)
            wi = imp * w[None, :] * lam
            num = num + (wi * YLR[np.ix_(g, cand)]).sum(1)
            den = den + wi.sum(1)
            n_imp = imp.sum(1)
        pred = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)
        wtot = (direct * w[None, :]).sum(1)
        out[rows, 0] = pred
        out[rows, 1] = direct.sum(1)
        out[rows, 2] = np.where(direct.any(1), np.max(np.where(direct, sim[None, :], -9), 1), 0)
        out[rows, 3] = np.where(den > 0, (wd * sim[None, :]).sum(1) / np.maximum(den, 1e-9), 0)
        out[rows, 4] = np.where(den > 0, (wd * (Yd - pred[:, None]) ** 2).sum(1)
                                / np.maximum(den, 1e-9), 0)
        ss = (study[cand] == study[s]).astype(np.float32)
        sc_ = (canon[cand] == canon[s]).astype(np.float32)
        out[rows, 5] = (direct * ss[None, :]).sum(1)
        out[rows, 6] = (direct * sc_[None, :]).sum(1)
        out[rows, 7] = np.where(den > 0, wtot / np.maximum(den, 1e-9), 0)
        out[rows, 8] = direct.sum(1)
        out[rows, 9] = n_imp
    return np.nan_to_num(out)
