"""Rung-1 (entry-imputation) port of the correlation-rerouted SGSA stack.

Rung 3 holds a whole study, so its source context is built screen-level and every screen of the
held study is blocked.  Rung 1 holds 20% of *entries*, so the boundary is entry-level instead:

* the source matrices ``Y`` / ``O`` are built from training entries only, which makes a held entry
  absent by construction rather than by a blocking rule;
* ``block_matrix(scr, "1_impute")`` is diagonal-only -- a screen cannot retrieve itself, but
  same-study screens are legitimately available, because rung 1 is imputation and not transfer;
* the anchors are the target screen's own *observed* entries (~80% of it), so rung 1 is naturally a
  large-K regime rather than a K sweep.

Cost note: the rerouter is O(n_anchor x n_screen) and so uses every observed anchor, while residual
gene attention is O(n_query x n_support) and would be 58M logits per genome-wide screen, so its
support is subsampled to ``ANCHOR_MAX``.  That asymmetry is deliberate and disclosed.

Arms (all scored on identical query rows):
  ``gene_mean``      screen-invariant floor, from training entries
  ``meta_sgsa``      fixed metadata same-gene retrieval (beta = 0)
  ``corr_sgsa``      anchor-correlation rerouted retrieval
  ``resattn_sgsa``   + gated residual gene attention over the rank-16 factor
Each carries a hit channel from ``sgsa_hit_head`` using its own donor weights.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import sgsa_hit_head as HH
from anchor_rerouting import AnchorScreenRerouter
from axis_attention import AxisAttention
from functional_latent_attention import (FunctionalLatentResidualAttention,
                                         fit_residual_factor)
from train_anchor_hybrid import _seed_from, _support_standardize
from train_axis_attention import block_matrix, make_context, screen_coordinates
from train_funcmap2 import load, split

HERE = Path(__file__).resolve().parent
# FM_DATA_DIR selects an alternate data build (e.g. data_b6); default unchanged.
DATA = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
RESULTS = HERE / "results" / "sgsa_rung1_folds"
AUDIT = HERE / "results" / "sgsa_rung1_audit"
PREDS = HERE / "results" / "sgsa_rung1_preds"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

RUNG = "1_impute"
# Rung 1 reveals a median of ~2,058 anchors per screen against rung 3's K=200, so the reliability
# shrink is saturated (0.995 vs 0.952) and the concordance term is effectively a raw correlation in
# [-1, 1].  The fixed metadata logit is cosine/0.10, i.e. spans roughly 0..10, so beta has to reach
# ~10 before anchors can override metadata at all.  Rung 3's grid topping out at 8 would therefore
# be a boundary here; the grid is extended for rung 1 and the selected value is audited.
BETAS = tuple(float(x) for x in
              os.environ.get("R1_BETAS", "0,0.5,1,2,4,8,16,32,64").split(","))
ANCHOR_MAX = int(os.environ.get("R1_ANCHOR_MAX", 1024))
# Rung-1 screens hold at most 3,912 entries per CV fold and the attention is only
# [n_query x ANCHOR_MAX], so there is no reason to subsample the query set.  Capping it would make
# the model score a subsample while the baselines score every held entry, which is not a comparison.
QUERY_MAX = int(os.environ.get("R1_QUERY_MAX", 1_000_000))
MIN_QUERY = int(os.environ.get("R1_MIN_QUERY", 20))
MIN_ANCHOR = int(os.environ.get("R1_MIN_ANCHOR", 20))
STEPS = int(os.environ.get("R1_STEPS", 800))
EVAL_EVERY = int(os.environ.get("R1_EVAL_EVERY", 100))
FACTOR_RANK = int(os.environ.get("R1_FACTOR_RANK", 16))
FACTOR_STEPS = int(os.environ.get("R1_FACTOR_STEPS", 800))
CONTEXT_K = int(os.environ.get("R1_CONTEXT_K", 64))
INNER_FRAC = float(os.environ.get("R1_INNER_FRAC", 0.2))
TAG = os.environ.get("R1_TAG", "").strip()
ARMS = ("gene_mean", "meta_sgsa", "corr_sgsa", "resattn_sgsa")
# Optional KumoTabular arm (`kumo_arm.py`) on the TabFM donor table. Off by default, so with
# R1_KUMO unset this module is unchanged; set R1_TAG with it.
KUMO = os.environ.get("R1_KUMO", "0") == "1"
if KUMO:
    import kumo_arm
    ARMS = ARMS + kumo_arm.ARMS


def _sha(rows) -> str:
    return hashlib.sha256(np.sort(np.asarray(rows, dtype="<i8")).tobytes()).hexdigest()


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return v.item()
    return v


def entry_rows(df: pd.DataFrame, idx: np.ndarray) -> dict[int, np.ndarray]:
    """Group a row-index set by screen."""
    keep = np.zeros(len(df), bool)
    keep[np.asarray(idx, np.int64)] = True
    screen = df.screen_id.to_numpy(np.int64)
    out = {}
    for s in np.unique(screen[keep]):
        out[int(s)] = np.flatnonzero(keep & (screen == s))
    return out


def inner_split(df: pd.DataFrame, fit: np.ndarray, seed: int):
    """Carve an entry-level inner validation set, stratified by screen, from the outer fit rows."""
    rng = np.random.RandomState(seed)
    screen = df.screen_id.to_numpy(np.int64)
    fit = np.asarray(fit, np.int64)
    val = []
    for s in np.unique(screen[fit]):
        rows = fit[screen[fit] == s]
        n = int(round(INNER_FRAC * len(rows)))
        if n >= 1 and len(rows) - n >= MIN_ANCHOR:
            val.append(rng.permutation(rows)[:n])
    val = np.sort(np.concatenate(val)) if val else np.empty(0, np.int64)
    inner = np.setdiff1d(fit, val, assume_unique=False)
    return inner, val


def build_context(df, sz, scr, phf, external, feat_mask, fit, seed):
    """Epoch-0 AxisAttention/B6 context over training entries only, plus a hit matrix."""
    y, observed, cg, cy, co = make_context(df, fit, sz["gene"], sz["screen"], CONTEXT_K, seed)
    model = AxisAttention(screen_coordinates(scr, phf), external, feat_mask).to(DEV)
    model.set_context(y, observed, cg, cy, co)
    model.set_block(block_matrix(scr, RUNG))
    model.eval()

    n_gene, n_screen = sz["gene"], sz["screen"]
    hit = np.zeros((n_gene, n_screen), np.float32)
    hit_obs = np.zeros((n_gene, n_screen), bool)
    sub = df.iloc[np.asarray(fit, np.int64)]
    g = sub.gene_id.to_numpy(np.int64)
    s = sub.screen_id.to_numpy(np.int64)
    h = sub.hit.to_numpy(np.float32)
    ok = np.isfinite(h)
    hit[g[ok], s[ok]] = h[ok]
    hit_obs[g[ok], s[ok]] = True
    return model, np.asarray(observed, bool), hit, hit_obs


def residual_factor(df, fit, base, n_gene, n_screen, seed):
    """Rank-16 factor over cross-screen residuals of the fixed retrieval base, fit rows only."""
    fit = np.asarray(fit, np.int64)
    g = df.gene_id.to_numpy(np.int64)[fit]
    s = df.screen_id.to_numpy(np.int64)[fit]
    residual = df.sig_rz.to_numpy(np.float32)[fit] - base[fit]
    return fit_residual_factor(g, s, residual, n_gene, n_screen, rank=FACTOR_RANK,
                               steps=FACTOR_STEPS, seed=seed, device=DEV)


def episode(anchor_rows, query_rows, rng):
    """Anchors are the screen's observed entries; queries are its held entries."""
    if len(anchor_rows) < MIN_ANCHOR or len(query_rows) < MIN_QUERY:
        return None
    q = query_rows if len(query_rows) <= QUERY_MAX else rng.permutation(query_rows)[:QUERY_MAX]
    return np.sort(anchor_rows), np.sort(q)


def _retrieve(rerouter, df, screen, anchors, query, beta):
    """Return signed prediction, coverage and the donor weights actually used."""
    genes = df.gene_id.to_numpy(np.int64)
    raw = df.unified_signed.to_numpy(np.float32)
    a_z, _ = _support_standardize(raw, anchors, query)
    ag = torch.as_tensor(genes[anchors], dtype=torch.long, device=DEV)
    av = torch.as_tensor(a_z, dtype=torch.float32, device=DEV)
    qg = torch.as_tensor(genes[query], dtype=torch.long, device=DEV)
    pred, covered, weight, concord, count = rerouter.predict(
        qg, int(screen), ag, av, float(beta), return_attention=True)
    return (pred.cpu().numpy(), covered.cpu().numpy(), weight.cpu().numpy(),
            concord.cpu().numpy(), count.cpu().numpy())


def screen_rho(truth, pred):
    ok = np.isfinite(truth) & np.isfinite(pred)
    if ok.sum() < 3 or np.ptp(truth[ok]) == 0 or np.ptp(pred[ok]) == 0:
        return np.nan
    return float(spearmanr(truth[ok], pred[ok]).statistic)


def hit_metrics(truth, logit):
    truth = np.asarray(truth, float)
    logit = np.asarray(logit, float)
    ok = np.isfinite(truth) & np.isfinite(logit)
    y, l = truth[ok], logit[ok]
    out = dict(n_hit=int(len(y)), n_pos=int(y.sum()) if len(y) else 0,
               prevalence=float(y.mean()) if len(y) else np.nan,
               auroc=np.nan, auprc=np.nan, auprc_lift=np.nan, brier=np.nan, logloss=np.nan)
    if not len(y):
        return out
    p = 1.0 / (1.0 + np.exp(-np.clip(l, -30, 30)))
    out["brier"] = float(brier_score_loss(y, p))
    out["logloss"] = float(log_loss(y, p, labels=[0.0, 1.0]))
    if np.unique(y).size == 2 and y.sum() >= 3:
        out["auroc"] = float(roc_auc_score(y, l))
        out["auprc"] = float(average_precision_score(y, l))
        out["auprc_lift"] = out["auprc"] / out["prevalence"]
    return out


def select_beta(rerouter, df, anchors_by_screen, val_by_screen, fold, seed):
    """Study-equal inner selection with the smallest-beta-within-one-paired-SE rule."""
    study = df.groupby("screen_id").study_id.first().to_dict()
    per = {b: {} for b in BETAS}
    for s, qrows in sorted(val_by_screen.items()):
        arows = anchors_by_screen.get(s)
        if arows is None:
            continue
        ep = episode(arows, qrows, np.random.RandomState(_seed_from(fold, seed, f"r1-val|{s}")))
        if ep is None:
            continue
        a, q = ep
        truth = df.sig_rz.to_numpy(np.float32)[q]
        for b in BETAS:
            pred, cov, _, _, _ = _retrieve(rerouter, df, s, a, q, b)
            pred = np.where(cov, pred, np.nan)
            per[b][s] = screen_rho(truth, pred)
    if not any(per[b] for b in BETAS):
        return 0.0, {}
    scores, by_study = {}, {}
    for b in BETAS:
        t = pd.DataFrame([(study[s], v) for s, v in per[b].items() if np.isfinite(v)],
                         columns=["study", "rho"])
        by_study[b] = t.groupby("study").rho.mean() if len(t) else pd.Series(dtype=float)
        scores[b] = float(by_study[b].mean()) if len(by_study[b]) else np.nan
    best = max((b for b in BETAS if np.isfinite(scores[b])), key=lambda b: scores[b], default=0.0)
    ref = by_study[best]
    ok = [b for b in BETAS if np.isfinite(scores[b])]
    se = 0.0
    for b in ok:
        j = ref.index.intersection(by_study[b].index)
        if len(j) > 1:
            d = (ref[j] - by_study[b][j]).to_numpy()
            se = max(se, float(np.std(d, ddof=1) / np.sqrt(len(d))))
    chosen = min((b for b in ok if scores[b] >= scores[best] - se), default=best)
    return float(chosen), {str(b): scores[b] for b in BETAS}


def train_residual(model, rerouter, df, anchors_by_screen, fit_by_screen, beta,
                   fold, seed, steps, val_by_screen):
    """Fit the gated residual attention on source episodes drawn from training entries."""
    if steps <= 0:
        return 0, []
    genes = df.gene_id.to_numpy(np.int64)
    raw = df.unified_signed.to_numpy(np.float32)
    rng = np.random.RandomState(_seed_from(fold, seed, "r1-resattn-rows"))
    screens = np.asarray(sorted(fit_by_screen))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    from train_axis_attention import pairwise_order_loss
    best = copy.deepcopy(model.state_dict())
    best_step, best_score, history = 0, -np.inf, []

    def validate():
        vals = []
        with torch.no_grad():
            for s, qrows in sorted(val_by_screen.items()):
                arows = anchors_by_screen.get(s)
                if arows is None:
                    continue
                ep = episode(arows, qrows,
                             np.random.RandomState(_seed_from(fold, seed, f"r1-rv|{s}")))
                if ep is None:
                    continue
                a, q = ep
                base, cov, _, _, _ = _retrieve(rerouter, df, s, a, q, beta)
                base = np.where(cov, base, np.nan)
                pred = _apply_residual(model, rerouter, df, s, a, q, base, beta,
                                       _seed_from(fold, seed, f"r1-rv-sub|{s}"))
                vals.append(screen_rho(df.sig_rz.to_numpy(np.float32)[q],
                                       np.where(cov, pred, np.nan)))
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    score = validate()
    history.append({"step": 0, "val_rho": score})
    if np.isfinite(score):
        best_score = score
    model.train()
    for step in range(1, int(steps) + 1):
        s = int(screens[rng.randint(len(screens))])
        rows = fit_by_screen[s]
        if len(rows) < MIN_ANCHOR + MIN_QUERY:
            continue
        perm = rng.permutation(rows)
        cut = max(MIN_ANCHOR, len(rows) // 2)
        a, q = np.sort(perm[:cut]), np.sort(perm[cut:cut + QUERY_MAX])
        if len(q) < MIN_QUERY:
            continue
        base, cov, _, _, _ = _retrieve(rerouter, df, s, a, q, beta)
        if not cov.any():
            continue
        a_sub = a if len(a) <= ANCHOR_MAX else rng.permutation(a)[:ANCHOR_MAX]
        a_z, q_z = _support_standardize(raw, a_sub, q)
        base_t = torch.as_tensor(np.where(cov, base, np.nan), dtype=torch.float32, device=DEV)
        resid = torch.as_tensor(a_z, dtype=torch.float32, device=DEV) - torch.as_tensor(
            _retrieve(rerouter, df, s, a, a_sub, beta)[0], dtype=torch.float32, device=DEV)
        pred = model(torch.as_tensor(genes[q], dtype=torch.long, device=DEV),
                     torch.as_tensor(genes[a_sub], dtype=torch.long, device=DEV),
                     resid, base_t, 0)
        target = torch.as_tensor(q_z, dtype=torch.float32, device=DEV)
        keep = torch.isfinite(pred) & torch.isfinite(target)
        if int(keep.sum()) < MIN_QUERY:
            continue
        loss = pairwise_order_loss(pred[keep], target[keep]) + 0.25 * torch.nn.functional.smooth_l1_loss(
            pred[keep], target[keep])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite residual loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % EVAL_EVERY == 0 or step == steps:
            score = validate()
            history.append({"step": step, "train_loss": float(loss.detach()), "val_rho": score})
            if np.isfinite(score) and score > best_score + 1e-6:
                best_score, best_step, best = score, step, copy.deepcopy(model.state_dict())
            model.train()
    model.load_state_dict(best)
    model.eval()
    return best_step, history


def _apply_residual(model, rerouter, df, screen, anchors, query, base, beta, sub_seed):
    """Add the gated residual correction to a fixed retrieval base.

    The attention *values* are the anchors' own residuals against the same rerouted base.  Those
    residuals are computed with the full anchor set supplying donor concordance, so a given anchor
    contributes ~1/n to the weights that produce its own residual.  With thousands of anchors that
    self-influence is negligible, but it is in-sample and is recorded as such in the audit.
    """
    genes = df.gene_id.to_numpy(np.int64)
    raw = df.unified_signed.to_numpy(np.float32)
    a = np.sort(anchors if len(anchors) <= ANCHOR_MAX
                else np.random.RandomState(sub_seed).permutation(anchors)[:ANCHOR_MAX])
    a_z, _ = _support_standardize(raw, a, query)
    anchor_base = _retrieve(rerouter, df, screen, anchors, a, beta)[0]
    anchor_resid = torch.as_tensor(a_z, dtype=torch.float32, device=DEV) - torch.as_tensor(
        anchor_base, dtype=torch.float32, device=DEV)
    with torch.no_grad():
        out = model(torch.as_tensor(genes[query], dtype=torch.long, device=DEV),
                    torch.as_tensor(genes[a], dtype=torch.long, device=DEV),
                    anchor_resid,
                    torch.as_tensor(base, dtype=torch.float32, device=DEV), 0)
    return out.cpu().numpy()


def fit_hit_head(rerouter, df, anchors_by_screen, val_by_screen, hit_mat, hit_obs,
                 beta, fold, seed):
    """Fit the three hit-head coefficients on inner rows only, using inner donor weights."""
    g_all = df.gene_id.to_numpy(np.int64)
    X_parts, y_parts = [], []
    for s, qrows in sorted(val_by_screen.items()):
        arows = anchors_by_screen.get(s)
        if arows is None:
            continue
        ep = episode(arows, qrows, np.random.RandomState(_seed_from(fold, seed, f"r1-hh|{s}")))
        if ep is None:
            continue
        a, q = ep
        pred, cov, weight, _, _ = _retrieve(rerouter, df, s, a, q, beta)
        pred = np.where(cov, pred, np.nan)
        y = df.hit.to_numpy(np.float32)[q]
        p_ret = HH.retrieved_hit_probability(weight, hit_mat[g_all[q]], hit_obs[g_all[q]])
        thr = HH.screen_threshold(pred, np.full(len(q), s))
        X, ok = HH.design_matrix(p_ret, pred, thr)
        keep = ok & np.isfinite(y)
        if keep.any():
            X_parts.append(X[keep])
            y_parts.append(y[keep])
    if not X_parts:
        # No labelled inner rows: fall back to magnitude-only, which needs no fitting.
        return np.array([0.0, 1.0, 0.0]), {"n_rows": 0, "fallback": "magnitude_only"}
    X = np.concatenate(X_parts)
    y = np.concatenate(y_parts)
    coef = HH.fit(X, y)
    return coef, {"n_rows": int(len(y)), "n_pos": int(y.sum()),
                  "coef_retrieval": float(coef[0]), "coef_magnitude": float(coef[1]),
                  "intercept": float(coef[2])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, help="cv0..cv4")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    df, sz, _, external, phf, _, scr, feat_mask = load()
    if KUMO:
        kumo_arm.GENE_FEAT = (external, feat_mask)
    folds = pd.read_csv(DATA / "folds.csv")
    outer_fit, test, _ = split(df, scr, folds, RUNG, a.fold, a.seed)
    n_gene, n_screen = sz["gene"], sz["screen"]

    inner_fit, inner_val = inner_split(df, outer_fit, _seed_from(a.fold, a.seed, "r1-inner"))
    if np.intersect1d(inner_fit, inner_val).size or np.intersect1d(outer_fit, test).size:
        raise AssertionError("entry partitions overlap")

    inner_model, inner_obs, inner_hit, inner_hit_obs = build_context(
        df, sz, scr, phf, external, feat_mask, inner_fit, _seed_from(a.fold, a.seed, "r1-ctx-in"))
    outer_model, outer_obs, hit_mat, hit_obs = build_context(
        df, sz, scr, phf, external, feat_mask, outer_fit, _seed_from(a.fold, a.seed, "r1-ctx-out"))

    # Entry-level containment: a held cell must be absent from the context it is scored against.
    g_all = df.gene_id.to_numpy(np.int64)
    s_all = df.screen_id.to_numpy(np.int64)
    if outer_obs[g_all[test], s_all[test]].any():
        raise AssertionError("a held entry is present in the outer source context")
    if inner_obs[g_all[inner_val], s_all[inner_val]].any():
        raise AssertionError("an inner-validation entry is present in the inner source context")

    inner_route = AnchorScreenRerouter(inner_model)
    outer_route = AnchorScreenRerouter(outer_model)
    inner_anchor = entry_rows(df, inner_fit)
    outer_anchor = entry_rows(df, outer_fit)
    inner_val_by = entry_rows(df, inner_val)
    test_by = entry_rows(df, test)

    beta, beta_scores = select_beta(inner_route, df, inner_anchor, inner_val_by, a.fold, a.seed)
    print(f"[select] beta={beta}", flush=True)

    base_all = np.full(len(df), np.nan, np.float32)
    for s, rows in sorted(outer_anchor.items()):
        arows = outer_anchor[s]
        if len(arows) < MIN_ANCHOR:
            continue
        p, cov, _, _, _ = _retrieve(outer_route, df, s, arows, rows, beta)
        base_all[rows] = np.where(cov, p, np.nan)
    factor, factor_mask, factor_audit = residual_factor(
        df, outer_fit, np.nan_to_num(base_all), n_gene, n_screen,
        _seed_from(a.fold, a.seed, "r1-factor"))
    resattn = FunctionalLatentResidualAttention(
        external, feat_mask, factor, factor_mask, screen_coordinates(scr, phf),
        n_k=1, use_gene_latent=True, use_screen_latent=False).to(DEV)
    step, history = train_residual(
        resattn, outer_route, df, outer_anchor, entry_rows(df, inner_fit), beta,
        a.fold, a.seed, STEPS, inner_val_by)
    print(f"[select] residual step={step}", flush=True)

    gene_mean = pd.Series(df.sig_rz.to_numpy(np.float32)[outer_fit]).groupby(
        df.gene_id.to_numpy(np.int64)[outer_fit]).mean()
    gm_lookup = gene_mean.reindex(np.arange(n_gene)).to_numpy(np.float32)

    # The hit head is fitted on INNER rows against the INNER context, so no held entry and no
    # outer-context donor weight touches its three coefficients.
    hit_coef, hit_audit = fit_hit_head(
        inner_route, df, inner_anchor, inner_val_by, inner_hit, inner_hit_obs,
        beta, a.fold, a.seed)
    print(f"[select] hit head coef={np.round(hit_coef, 4).tolist()}", flush=True)

    rows_out, support_audit = [], []
    # Per-row predictions are persisted so every arm -- ours and the baselines -- can be rescored
    # later on one common defined-everywhere gene mask, rather than each arm being scored on
    # whatever subset it happens to cover.
    # ``p_retrieved`` is identical across arms within a screen (it uses the rerouted donor weights),
    # but it is persisted per row so a matched hit-head rescoring can supply the same retrieval
    # feature to the baselines and isolate the signed model.
    pred_rows = {k: [] for k in ("row", "screen", "arm", "signed", "hit_logit", "p_retrieved")}
    study_of = scr.set_index("screen_id").study.astype(str).to_dict()
    if KUMO:
        _ss = scr.sort_values("screen_id")
        canon_arr = _ss.canon.astype(str).to_numpy()
        cat_arr = _ss.category.astype(str).to_numpy()
        raw_all = df.unified_signed.to_numpy(np.float32)
    for s, qrows in sorted(test_by.items()):
        arows = outer_anchor.get(s)
        if arows is None:
            continue
        ep = episode(arows, qrows, np.random.RandomState(_seed_from(a.fold, a.seed, f"r1-out|{s}")))
        if ep is None:
            continue
        anchors, query = ep
        support_audit.append({"screen": int(s), "n_anchor": int(len(anchors)),
                              "n_query": int(len(query)),
                              "anchor_sha256": _sha(anchors), "query_sha256": _sha(query)})
        truth = df.sig_rz.to_numpy(np.float32)[query]
        hit_truth = df.hit.to_numpy(np.float32)[query]
        preds = {}
        preds["gene_mean"] = gm_lookup[g_all[query]]
        for name, b in (("meta_sgsa", 0.0), ("corr_sgsa", beta)):
            p, cov, w, _, _ = _retrieve(outer_route, df, s, anchors, query, b)
            preds[name] = np.where(cov, p, np.nan)
            if name == "corr_sgsa":
                weight, covered = w, cov
        preds["resattn_sgsa"] = np.where(
            covered, _apply_residual(resattn, outer_route, df, s, anchors, query,
                                     preds["corr_sgsa"], beta,
                                     _seed_from(a.fold, a.seed, f"r1-out-sub|{s}")), np.nan)
        hit_over = {}
        if KUMO:
            a_z, _ = _support_standardize(raw_all, anchors, query)
            _ko = kumo_arm.predict(
                outer_route, df, s, anchors, query, a_z, canon_arr, cat_arr,
                _seed_from(a.fold, a.seed, f"r1kumo|{s}"), beta=beta)
            hit_over = _ko.pop("_hit", {})
            preds.update(_ko)

        p_ret = HH.retrieved_hit_probability(weight, hit_mat[g_all[query]], hit_obs[g_all[query]])
        for name in ARMS:
            thr = HH.screen_threshold(preds[name], np.full(len(query), s))
            X, _ = HH.design_matrix(p_ret, preds[name], thr)
            logit = HH.predict(X, hit_coef)
            if name in hit_over:          # arm supplies its own hit score (kumo_arm A5)
                logit = hit_over[name]
            pred_rows["row"].append(query.astype(np.int64))
            pred_rows["screen"].append(np.full(len(query), s, np.int32))
            pred_rows["arm"].append(np.full(len(query), ARMS.index(name), np.int8))
            pred_rows["signed"].append(np.asarray(preds[name], np.float32))
            pred_rows["hit_logit"].append(np.asarray(logit, np.float32))
            pred_rows["p_retrieved"].append(np.asarray(p_ret, np.float32))
            rows_out.append(dict(
                rung=RUNG, fold=a.fold, seed=a.seed, fold_screen=int(s),
                study=study_of[int(s)], model=name, n_query=len(query),
                coverage=float(np.isfinite(preds[name]).mean()),
                rho=screen_rho(truth, preds[name]),
                **{f"hit_{k}": v for k, v in hit_metrics(hit_truth, logit).items()}))
    if not rows_out:
        raise AssertionError("no scored rows produced")

    out = pd.DataFrame(rows_out)
    safe = str(a.fold)
    stem = f"{RUNG}__{safe}__s{a.seed}" + (f"__{TAG}" if TAG else "")
    RESULTS.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / f"{stem}.csv", index=False)
    PREDS.mkdir(parents=True, exist_ok=True)
    flat = {k: np.concatenate(v) for k, v in pred_rows.items() if v}
    flat["arm_names"] = np.asarray(list(ARMS), dtype="U32")
    np.savez_compressed(PREDS / f"{stem}.npz", **flat)
    audit = {
        "rung": RUNG, "fold": a.fold, "seed": a.seed, "arms": list(ARMS),
        "held_entry_in_context": False, "inner_val_in_inner_context": False,
        "outer_fit_sha256": _sha(outer_fit), "test_sha256": _sha(test),
        "inner_fit_sha256": _sha(inner_fit), "inner_val_sha256": _sha(inner_val),
        "selected_beta": beta, "beta_scores": beta_scores,
        "residual_step": step, "residual_history": history,
        "factor": factor_audit, "anchor_max": ANCHOR_MAX, "query_max": QUERY_MAX,
        "hit_head": hit_audit, "hit_head_coef": np.asarray(hit_coef).tolist(),
        "support_splits": support_audit, "n_test_screens": len(test_by),
        "minutes": (time.time() - t0) / 60.0,
    }
    (AUDIT / f"{stem}.json").write_text(json.dumps(_jsonable(audit), indent=2))
    print(out.groupby("model")[["rho", "hit_auroc"]].mean().round(4).to_string())
    print(f"[done] {stem}; {audit['minutes']:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
