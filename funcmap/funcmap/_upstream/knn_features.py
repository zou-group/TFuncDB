"""kNN as a FIRST-CLASS model input, computed per fold under the rung's own leakage rules.

The scientific question changes here. Ten structural interventions have tried to make the network
REDISCOVER matrix completion and none beat `B6_knn_meta`. This instead hands the model a strong
local estimate and asks a different question:

    can gene biology + screen metadata tell us WHEN and HOW to correct a local estimate?

Two similarity regimes, chosen by what the rung actually leaves available -- this is not a tuning
choice, it is a definitional one:

  CORRELATION (B5-style)  usable only when the target column retains training cells (rungs 1/1b/1c).
                          Screen-screen Spearman over co-observed TRAINING genes.
  METADATA (B6-style)     the only thing defined when a whole column is held out (rungs 2/3/4),
                          because a held column has no labels to correlate against. One-hot psi_s
                          plus PubMedBERT text, softmax-weighted.

Both are computed from `Y`/`O`, which are built from TRAINING ROWS ONLY, so held entries, held
columns and barred studies are excluded by construction rather than by a special case.

Returns one row per observation:

    knn_pred          softmax-weighted neighbour mean
    knn_pred_xstudy   same, with the target's own study barred  (the control that showed 58% of
                      B5's headline was same-lab replicate copying)
    n_valid           how many neighbours actually had this gene
    w_sum             total neighbour weight
    sim_max, sim_mean similarity to the neighbours used
    nbr_var           weighted variance of the neighbour MEASUREMENTS (disagreement among sources)
    nbr_pred_var      variance of the per-neighbour predictions
    nn_value          the single nearest neighbour's raw measurement

The variance columns are the point: they tell the model when the local estimate is trustworthy, so
it can learn to defer to kNN where neighbours agree and override it where they do not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATS = ["knn_pred", "knn_pred_xstudy", "n_valid", "w_sum", "sim_max", "sim_mean",
         "nbr_var", "nbr_pred_var", "nn_value"]
K = 10


def _meta_sim(scr: pd.DataFrame, pf: dict) -> np.ndarray:
    cats = ["imode", "cell_grp", "airr3", "pressure", "compartment", "harv_bucket", "category",
            "pmethod", "stat"]
    oh = pd.get_dummies(scr[cats].astype(str), dummy_na=False).to_numpy(np.float32)
    txt = pf["text"][scr.pheno_id.to_numpy()]
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    V = nrm(np.hstack([nrm(oh), nrm(txt)]).astype(np.float32))
    return V @ V.T


def _corr_sim(Y: np.ndarray, O: np.ndarray, min_co: int = 50) -> np.ndarray:
    """Screen-screen Spearman over co-observed TRAINING cells. Undefined for an empty column."""
    n = Y.shape[1]
    R = np.zeros((n, n), np.float32)
    Yr = np.where(O > 0, Y, np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            m = (O[:, i] > 0) & (O[:, j] > 0)
            if m.sum() < min_co:
                continue
            a = pd.Series(Yr[m, i]).rank().to_numpy()
            b = pd.Series(Yr[m, j]).rank().to_numpy()
            sd = a.std() * b.std()
            if sd > 0:
                R[i, j] = R[j, i] = float(((a - a.mean()) * (b - b.mean())).mean() / sd)
    return R


def build(df: pd.DataFrame, scr: pd.DataFrame, pf: dict, Y: np.ndarray, O: np.ndarray,
          use_corr: bool, tau: float = 0.1, oof: bool = False) -> np.ndarray:
    """(n_obs, len(FEATS)) float32. Y/O must already be TRAINING-ONLY.

    `oof` -- OUT-OF-FOLD features. Without it this is textbook stacking leakage: for a TRAINING
    screen the neighbour pool includes that screen's own study (same-study neighbours correlate at
    0.233) while at TEST time the rung has removed exactly those (cross-study: 0.055, a 4.3x drop).
    The model then learns to trust a feature that is high quality in training and low quality in
    evaluation. With `oof=True` EVERY row -- training and test alike -- has its own study barred, so
    the feature has the same reliability on both sides and the model learns a transferable rule."""
    n_screen = Y.shape[1]
    S = _corr_sim(Y, O) if use_corr else _meta_sim(scr, pf)
    np.fill_diagonal(S, -np.inf)                       # never use the target screen itself
    study = scr.set_index("screen_id").study.reindex(range(n_screen)).to_numpy()

    out = np.zeros((len(df), len(FEATS)), np.float32)
    gid = df.gene_id.to_numpy()
    sid = df.screen_id.to_numpy()
    for s in np.unique(sid):
        rows = np.where(sid == s)[0]
        g = gid[rows]
        for col, bar_study in ((0, bool(oof)), (1, True)):
            sim = S[s].copy()
            if bar_study:
                sim[study == study[s]] = -np.inf
            order = np.argsort(-sim)
            cand = [j for j in order if np.isfinite(sim[j])][: max(K * 3, K)]
            if not cand:
                continue
            cand = np.array(cand)
            w = np.exp((sim[cand] - sim[cand].max()) / tau)
            avail = O[np.ix_(g, cand)]                 # (n_rows, n_cand)
            vals = Y[np.ix_(g, cand)]
            ww = avail * w[None, :]
            den = ww.sum(1)
            pred = np.where(den > 0, (ww * vals).sum(1) / np.maximum(den, 1e-9), 0.0)
            out[rows, col] = pred
            if col == 0:                                # diagnostics only for the unbarred version
                mu = pred[:, None]
                out[rows, 2] = avail.sum(1)
                out[rows, 3] = den
                out[rows, 4] = np.where(avail.any(1), np.max(np.where(avail > 0, sim[cand], -9), 1), 0)
                out[rows, 5] = np.where(den > 0, (ww * sim[cand][None, :]).sum(1) / np.maximum(den, 1e-9), 0)
                out[rows, 6] = np.where(den > 0, (ww * (vals - mu) ** 2).sum(1) / np.maximum(den, 1e-9), 0)
                out[rows, 7] = np.where(avail.sum(1) > 1,
                                        np.var(np.where(avail > 0, vals, np.nan), axis=1,
                                               where=avail > 0, ddof=0), 0)
                first = np.argmax(avail > 0, axis=1)
                out[rows, 8] = np.where(avail.any(1), vals[np.arange(len(g)), first], 0)
    return np.nan_to_num(out)
