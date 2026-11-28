"""Rung-3 gene-anchor experiment: zero-shot screen attention + HB + gene attention.

For every held study and every held screen, K target-screen genes are revealed and only
the remaining genes are scored.  The revealed values never enter the source-screen
attention context.  Hyperparameter/step selection uses study-held episodes drawn only
from the outer-training studies, followed by a clean refit on all outer-training screens.

Methods reported on identical support/query splits:
  axis_base       K=0 screen-attention prior (epoch 0, exactly B6)
  hb_anchor       low-rank conjugate adaptation from target-screen anchors
  gene_knn        fixed raw-feature cosine key/value attention
  gene_attn       validation-selected diagonal gene attention (contains gene_knn at step 0)
  hb_gene_knn     fixed 50/50 rank blend, the direct Figure 3e analogue
  hb_gene_attn    fixed 50/50 rank blend with learned gene addressing
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from anchor_adaptation import (GeneAnchorAttention, HBAnchorAdapter,
                               gaussian_posterior, hb_predict)
from axis_attention import AxisAttention
from train_axis_attention import (block_matrix, make_context, pairwise_order_loss,
                                  screen_coordinates)
from train_funcmap2 import load, split

HERE = Path(__file__).resolve().parent
# FM_DATA_DIR selects an alternate data build (e.g. data_b6); default unchanged.
DATA = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
RESULTS = HERE / "results" / "anchor_folds"
AUDIT = HERE / "results" / "anchor_audit"
DEV = "cuda" if torch.cuda.is_available() else "cpu"

KS = tuple(int(x) for x in os.environ.get("ANCHOR_KS", "0,10,50,200,1000").split(","))
ATTN_STEPS = int(os.environ.get("ANCHOR_ATTN_STEPS", 1500))
HB_STEPS = int(os.environ.get("ANCHOR_HB_STEPS", 2000))
EVAL_EVERY = int(os.environ.get("ANCHOR_EVAL_EVERY", 100))
QUERY_MAX = int(os.environ.get("ANCHOR_QUERY_MAX", 1024))
BASE_BATCH = int(os.environ.get("ANCHOR_BASE_BATCH", 8192))
CONTEXT_K = int(os.environ.get("ANCHOR_CONTEXT_K", 128))
MIN_QUERY = int(os.environ.get("ANCHOR_MIN_QUERY", 20))
HB_RANK = int(os.environ.get("ANCHOR_HB_RANK", 12))


def _rho(y, p) -> float:
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < MIN_QUERY or np.ptp(y[ok]) == 0 or np.ptp(p[ok]) == 0:
        return float("nan")
    return float(spearmanr(y[ok], p[ok]).statistic)


def _rank(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).rank(method="average", pct=True).to_numpy(np.float32)


def _blend(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fixed Figure-3e blend; gracefully retains the available arm on uncovered rows."""
    out = np.full(len(a), np.nan, np.float32)
    both = np.isfinite(a) & np.isfinite(b)
    if both.any():
        out[both] = 0.5 * (_rank(a[both]) + _rank(b[both]))
    only_a = np.isfinite(a) & ~np.isfinite(b); out[only_a] = a[only_a]
    only_b = np.isfinite(b) & ~np.isfinite(a); out[only_b] = b[only_b]
    return out


def _seed_from(fold: str, seed: int, salt: str) -> int:
    raw = f"{fold}|{seed}|{salt}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:4], "little") & 0x7fffffff


def _screen_rows(df: pd.DataFrame, idx: np.ndarray) -> dict[int, np.ndarray]:
    keep = np.zeros(len(df), bool); keep[np.asarray(idx, dtype=np.int64)] = True
    out = {}
    for screen in np.unique(df.screen_id.to_numpy()[keep]):
        out[int(screen)] = np.where(keep & (df.screen_id.to_numpy() == screen))[0]
    return out


def _episode(rows: np.ndarray, k: int, rng: np.random.RandomState,
             query_max: int = QUERY_MAX) -> tuple[np.ndarray, np.ndarray] | None:
    if len(rows) < k + MIN_QUERY:
        return None
    order = rng.permutation(len(rows))
    support = rows[order[:k]]
    query = rows[order[k:]]
    if len(query) > query_max:
        query = query[:query_max]
    return support, query


def _support_standardize(raw: np.ndarray, support: np.ndarray,
                         query: np.ndarray | None = None):
    """Estimate target-screen location/scale from revealed genes only.

    The corpus ``sig_rz`` uses the complete screen.  Feeding it for a held screen would
    leak the query-set mean and variance into the anchors, so target episodes must pass
    through this function instead.
    """
    value = raw[support].astype(np.float32)
    mu = float(np.nanmean(value))
    sd = float(np.nanstd(value))
    if not np.isfinite(sd) or sd < 1e-3:
        sd = 1.0
    support_z = (value - mu) / sd
    if query is None:
        return support_z
    return support_z, (raw[query].astype(np.float32) - mu) / sd


def _make_axis_base(df, sz, gene_feat, phf, scr, feat_mask, fit, seed):
    """Compute the frozen K=0 attention prior; target anchors are not in its context."""
    y, observed, cg, cy, co = make_context(
        df, fit, sz["gene"], sz["screen"], CONTEXT_K, seed)
    model = AxisAttention(screen_coordinates(scr, phf), gene_feat, feat_mask).to(DEV)
    model.set_context(y, observed, cg, cy, co)
    model.set_block(block_matrix(scr, "3_study_out"))
    model.eval()
    pred = np.full(len(df), np.nan, np.float32)
    covered = np.zeros(len(df), bool)
    genes, screens = df.gene_id.to_numpy(), df.screen_id.to_numpy()
    with torch.no_grad():
        for start in range(0, len(df), BASE_BATCH):
            ix = np.arange(start, min(start + BASE_BATCH, len(df)))
            g = torch.as_tensor(genes[ix], dtype=torch.long, device=DEV)
            s = torch.as_tensor(screens[ix], dtype=torch.long, device=DEV)
            p, c = model(g, s)
            cc = c.cpu().numpy()
            pred[ix[cc]] = p[c].cpu().numpy()
            covered[ix] = cc
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pred, covered, observed


def _attn_val(model, rows_by_screen, df, seed) -> float:
    model.eval(); scores = []
    genes = df.gene_id.to_numpy(); raw = df.unified_signed.to_numpy(np.float32)
    with torch.no_grad():
        for screen, rows in rows_by_screen.items():
            for k in (50, 200):
                ep = _episode(rows, k, np.random.RandomState(seed + 1009 * screen + k))
                if ep is None:
                    continue
                support, query = ep
                support_z = _support_standardize(raw, support)
                p = model(
                    torch.as_tensor(genes[query], dtype=torch.long, device=DEV),
                    torch.as_tensor(genes[support], dtype=torch.long, device=DEV),
                    torch.as_tensor(support_z, device=DEV)).cpu().numpy()
                scores.append(_rho(raw[query], p))
    return float(np.nanmean(scores)) if scores else float("nan")


def _fit_attention(model, rows_by_screen, df, steps, seed, val_rows=None):
    if steps <= 0 or not rows_by_screen:
        return 0, []
    genes = df.gene_id.to_numpy(); raw = df.unified_signed.to_numpy(np.float32)
    screens = np.asarray(sorted(rows_by_screen))
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    history = []
    best_step, best_score = 0, -np.inf
    best = copy.deepcopy(model.state_dict())
    if val_rows:
        v = _attn_val(model, val_rows, df, seed + 71)
        history.append(dict(step=0, val_rho=v))
        if np.isfinite(v): best_score = v
    model.train()
    for step in range(1, steps + 1):
        screen = int(screens[rng.randint(len(screens))]); rows = rows_by_screen[screen]
        feasible = [k for k in (10, 50, 200) if len(rows) >= k + MIN_QUERY]
        if not feasible:
            continue
        ep = _episode(rows, int(rng.choice(feasible)), rng)
        if ep is None:
            continue
        support, query = ep
        support_z, query_z = _support_standardize(raw, support, query)
        pred = model(
            torch.as_tensor(genes[query], dtype=torch.long, device=DEV),
            torch.as_tensor(genes[support], dtype=torch.long, device=DEV),
            torch.as_tensor(support_z, device=DEV))
        target = torch.as_tensor(query_z, device=DEV)
        loss = pairwise_order_loss(pred, target) + 0.25 * F.smooth_l1_loss(pred, target)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if val_rows and (step % EVAL_EVERY == 0 or step == steps):
            v = _attn_val(model, val_rows, df, seed + 71)
            history.append(dict(step=step, val_rho=v, train_loss=float(loss.detach()),
                                tau=float(model.log_tau.clamp(math.log(.02), math.log(1.)).exp()),
                                feature_scale_sd=float(model.log_feature_scale.detach().std())))
            if np.isfinite(v) and v > best_score + 1e-6:
                best_score, best_step = v, step
                best = copy.deepcopy(model.state_dict())
            model.train()
    if val_rows:
        model.load_state_dict(best)
        return best_step, history
    return steps, history


def _hb_val(model, rows_by_screen, df, base, group_of_screen, seed) -> float:
    model.eval(); scores = []
    genes = df.gene_id.to_numpy(); raw = df.unified_signed.to_numpy(np.float32)
    with torch.no_grad():
        for screen, rows in rows_by_screen.items():
            group = int(group_of_screen[screen])
            mu, var = model.prior(group)
            for k in (50, 200):
                ep = _episode(rows, k, np.random.RandomState(seed + 2017 * screen + k))
                if ep is None:
                    continue
                support, query = ep
                gs = torch.as_tensor(genes[support], dtype=torch.long, device=DEV)
                gq = torch.as_tensor(genes[query], dtype=torch.long, device=DEV)
                bs = torch.as_tensor(np.nan_to_num(base[support]), device=DEV)
                bq = torch.as_tensor(np.nan_to_num(base[query]), device=DEV)
                support_z = _support_standardize(raw, support)
                z, _ = gaussian_posterior(
                    model.loadings(gs), torch.as_tensor(support_z, device=DEV) - bs,
                    mu, var, model.sigma2)
                p = hb_predict(bq, model.loadings(gq), z).cpu().numpy()
                scores.append(_rho(raw[query], p))
    return float(np.nanmean(scores)) if scores else float("nan")


def _fit_hb(model, rows_by_screen, df, base, group_of_screen_np, steps, seed,
            val_rows=None):
    if steps <= 0 or not rows_by_screen:
        return 0, []
    genes = df.gene_id.to_numpy(); truth = df.sig_rz.to_numpy(np.float32)
    screens = np.asarray(sorted(rows_by_screen))
    group_of_screen = torch.as_tensor(group_of_screen_np, dtype=torch.long, device=DEV)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    history = []
    best_step, best_score = 0, -np.inf
    best = copy.deepcopy(model.state_dict())
    if val_rows:
        v = _hb_val(model, val_rows, df, base, group_of_screen_np, seed + 83)
        history.append(dict(step=0, val_rho=v))
        if np.isfinite(v): best_score = v
    model.train()
    all_screen_t = torch.as_tensor(screens, dtype=torch.long, device=DEV)
    for step in range(1, steps + 1):
        screen = int(screens[rng.randint(len(screens))]); rows = rows_by_screen[screen]
        ok = np.isfinite(base[rows]) & np.isfinite(truth[rows])
        rows = rows[ok]
        if len(rows) < MIN_QUERY:
            continue
        if len(rows) > 2048:
            rows = rng.choice(rows, 2048, replace=False)
        g = torch.as_tensor(genes[rows], dtype=torch.long, device=DEV)
        s = torch.full((len(rows),), screen, dtype=torch.long, device=DEV)
        b = torch.as_tensor(base[rows], device=DEV)
        y = torch.as_tensor(truth[rows], device=DEV)
        pred = model(g, s, b)
        sigma2 = model.sigma2
        data_loss = 0.5 * ((pred - y) ** 2).mean() / sigma2 + 0.5 * sigma2.log()
        pool = model.pooling_penalty(all_screen_t, group_of_screen)
        loss = data_loss + 0.01 * pool
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if val_rows and (step % max(EVAL_EVERY, 200) == 0 or step == steps):
            v = _hb_val(model, val_rows, df, base, group_of_screen_np, seed + 83)
            history.append(dict(step=step, val_rho=v, train_loss=float(loss.detach()),
                                sigma=float(model.sigma2.sqrt().detach()),
                                prior_sd=float(model.group_log_sd.weight.detach().exp().mean())))
            if np.isfinite(v) and v > best_score + 1e-6:
                best_score, best_step = v, step
                best = copy.deepcopy(model.state_dict())
            model.train()
    if val_rows:
        model.load_state_dict(best)
        return best_step, history
    return steps, history


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rung", default="3_study_out")
    a = ap.parse_args()
    if not a.rung.startswith("3"):
        raise SystemExit("gene-anchor evaluation is defined only for rung 3 study holdout")
    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    df, sz, _, gene_feat, phf, _, scr, feat_mask = load()
    folds = pd.read_csv(DATA / "folds.csv")
    outer_fit, test, _ = split(df, scr, folds, a.rung, a.fold, a.seed)
    fit_rows = _screen_rows(df, outer_fit); test_rows = _screen_rows(df, test)
    held_studies = set(scr.loc[scr.screen_id.isin(test_rows), "study"].astype(str))
    assert not held_studies & set(scr.loc[scr.screen_id.isin(fit_rows), "study"].astype(str))

    print(f"[split] fold={a.fold} seed={a.seed} fit={len(outer_fit):,} test={len(test):,} "
          f"fit_screens={len(fit_rows)} held_screens={len(test_rows)}", flush=True)
    base, base_covered, source_observed = _make_axis_base(
        df, sz, gene_feat, phf, scr, feat_mask, outer_fit, a.seed)
    # A target anchor is allowed only in the adaptation support set, never in the source context.
    tg, ts = df.gene_id.to_numpy()[test], df.screen_id.to_numpy()[test]
    assert not source_observed[tg, ts].any(), "held-study labels entered zero-shot context"
    print(f"[base] test coverage={base_covered[test].mean():.4f}", flush=True)

    # Inner validation holds complete studies, mirroring rung 3.  It selects training duration only.
    train_studies = sorted(set(scr.loc[scr.screen_id.isin(fit_rows), "study"].astype(str)))
    rng = np.random.RandomState(_seed_from(a.fold, a.seed, "inner-study"))
    n_val = max(3, int(round(0.15 * len(train_studies))))
    val_studies = set(rng.choice(train_studies, n_val, replace=False))
    screen_study = scr.set_index("screen_id").study.astype(str).to_dict()
    meta_val = {s: r for s, r in fit_rows.items() if screen_study[s] in val_studies}
    meta_train = {s: r for s, r in fit_rows.items() if screen_study[s] not in val_studies}
    assert set(meta_train).isdisjoint(meta_val)
    print(f"[inner] train={len(meta_train)} screens; val={len(meta_val)} screens from "
          f"{len(val_studies)} complete studies", flush=True)

    n_group = sz["canon"] * sz["mode"]
    ss = scr.sort_values("screen_id")
    group_of_screen = (ss.canon_id.to_numpy(np.int64) * sz["mode"] +
                       ss.mode_id.to_numpy(np.int64))

    # Select steps without touching the outer test labels, then refit from scratch on all fit screens.
    torch.manual_seed(_seed_from(a.fold, a.seed, "attn-select"))
    attn_select = GeneAnchorAttention(gene_feat, feat_mask).to(DEV)
    attn_step, attn_hist = _fit_attention(
        attn_select, meta_train, df, ATTN_STEPS,
        _seed_from(a.fold, a.seed, "attn-episodes"), meta_val)
    del attn_select
    torch.manual_seed(_seed_from(a.fold, a.seed, "attn-refit"))
    gene_attn = GeneAnchorAttention(gene_feat, feat_mask).to(DEV)
    _fit_attention(gene_attn, fit_rows, df, attn_step,
                   _seed_from(a.fold, a.seed, "attn-refit-episodes"))
    raw_attn = GeneAnchorAttention(gene_feat, feat_mask).to(DEV).eval()

    torch.manual_seed(_seed_from(a.fold, a.seed, "hb-select"))
    hb_select = HBAnchorAdapter(sz["screen"], n_group, gene_feat, feat_mask,
                                rank=HB_RANK).to(DEV)
    hb_step, hb_hist = _fit_hb(
        hb_select, meta_train, df, base, group_of_screen, HB_STEPS,
        _seed_from(a.fold, a.seed, "hb-rows"), meta_val)
    del hb_select
    torch.manual_seed(_seed_from(a.fold, a.seed, "hb-refit"))
    hb = HBAnchorAdapter(sz["screen"], n_group, gene_feat, feat_mask,
                         rank=HB_RANK).to(DEV)
    _fit_hb(hb, fit_rows, df, base, group_of_screen, hb_step,
            _seed_from(a.fold, a.seed, "hb-refit-rows"))
    hb.eval(); gene_attn.eval()
    print(f"[selection] gene-attention step={attn_step}/{ATTN_STEPS}; "
          f"HB step={hb_step}/{HB_STEPS}", flush=True)

    # Architectural containment: the untrained attention is exactly raw-feature soft-kNN.
    sample_rows = next(iter(fit_rows.values()))
    if len(sample_rows) >= 12:
        sg = torch.as_tensor(df.gene_id.to_numpy()[sample_rows[:10]], dtype=torch.long, device=DEV)
        qg = torch.as_tensor(df.gene_id.to_numpy()[sample_rows[10:12]], dtype=torch.long, device=DEV)
        raw_for_check = df.unified_signed.to_numpy(np.float32)
        sy = torch.as_tensor(_support_standardize(raw_for_check, sample_rows[:10]), device=DEV)
        with torch.no_grad():
            got = raw_attn(qg, sg, sy)
            keyq, keys = raw_attn.keys(qg), raw_attn.keys(sg)
            ref = torch.softmax((keyq @ keys.T) / 0.1, 1) @ sy
        if not torch.allclose(got, ref, atol=1e-6, rtol=1e-6):
            raise AssertionError("epoch-0 gene attention does not contain cosine soft-kNN")

    genes = df.gene_id.to_numpy(); raw = df.unified_signed.to_numpy(np.float32)
    sinfo = scr.set_index("screen_id")
    rows_out, support_audit = [], []
    with torch.no_grad():
        for screen, rows in sorted(test_rows.items()):
            group = int(group_of_screen[screen]); mu, var = hb.prior(group)
            for k in KS:
                ep = _episode(rows, k, np.random.RandomState(
                    _seed_from(a.fold, a.seed, f"outer|{screen}|{k}")), query_max=len(rows))
                if ep is None:
                    continue
                support, query = ep
                support_audit.append(dict(screen=screen, k=k, n_support=len(support),
                                          n_query=len(query), support_row_sha256=hashlib.sha256(
                                              np.sort(support).astype("<i8").tobytes()).hexdigest()))
                if len(np.intersect1d(support, query)):
                    raise AssertionError("support/query overlap")
                pred_base = base[query].copy()
                if k == 0:
                    preds = {m: pred_base for m in (
                        "axis_base", "hb_anchor", "gene_knn", "gene_attn",
                        "hb_gene_knn", "hb_gene_attn")}
                else:
                    gs = torch.as_tensor(genes[support], dtype=torch.long, device=DEV)
                    gq = torch.as_tensor(genes[query], dtype=torch.long, device=DEV)
                    support_z = _support_standardize(raw, support)
                    ys = torch.as_tensor(support_z, device=DEV)
                    bs = torch.as_tensor(np.nan_to_num(base[support]), device=DEV)
                    bq = torch.as_tensor(np.nan_to_num(base[query]), device=DEV)
                    z, _ = gaussian_posterior(hb.loadings(gs), ys - bs, mu, var, hb.sigma2)
                    pred_hb = hb_predict(bq, hb.loadings(gq), z).cpu().numpy()
                    pred_knn = raw_attn(gq, gs, ys).cpu().numpy()
                    pred_attn = gene_attn(gq, gs, ys).cpu().numpy()
                    preds = dict(axis_base=pred_base, hb_anchor=pred_hb,
                                 gene_knn=pred_knn, gene_attn=pred_attn,
                                 hb_gene_knn=_blend(pred_hb, pred_knn),
                                 hb_gene_attn=_blend(pred_hb, pred_attn))
                for method, pred in preds.items():
                    rows_out.append(dict(
                        rung=a.rung, fold=a.fold, seed=a.seed, fold_screen=screen,
                        study=sinfo.loc[screen, "study"], readout=sinfo.loc[screen, "canon"],
                        k=k, model=method, n_support=k, n_query=len(query),
                        n_scored=int((np.isfinite(pred) & np.isfinite(raw[query])).sum()),
                        coverage=float(np.isfinite(pred).mean()), rho=_rho(raw[query], pred),
                        attn_step=attn_step, hb_step=hb_step,
                        attn_params=gene_attn.parameter_count(), hb_params=hb.parameter_count()))

    safe = a.fold.replace(":", "_").replace("/", "_")
    RESULTS.mkdir(parents=True, exist_ok=True); AUDIT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows_out)
    out = RESULTS / f"{a.rung}__{safe}__s{a.seed}.csv"
    result.to_csv(out, index=False)
    audit = dict(rung=a.rung, fold=a.fold, seed=a.seed, ks=KS,
                 held_studies=sorted(held_studies), inner_val_studies=sorted(val_studies),
                 outer_fit_rows=len(outer_fit), outer_test_rows=len(test),
                 target_in_source_context=False, base_test_coverage=float(base_covered[test].mean()),
                 selected_attention_step=attn_step, selected_hb_step=hb_step,
                 attention_history=attn_hist, hb_history=hb_hist,
                 support_splits=support_audit, minutes=(time.time() - t0) / 60)
    (AUDIT / f"{a.rung}__{safe}__s{a.seed}.json").write_text(json.dumps(audit, indent=2))
    print(result.groupby(["k", "model"]).rho.mean().unstack().round(4).to_string())
    print(f"[done] wrote {out}; {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
