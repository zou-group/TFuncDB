"""Train the small source-column -> screen-row attention model for one ladder fold.

Development and production are deliberately separate.  Development writes complete validation
curves and never scores the outer test fold.  Production retrains on every outer-training row for
one globally selected epoch and then writes held-screen predictions/results.
"""
from __future__ import annotations

import argparse
import copy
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

from axis_attention import AxisAttention
from b6_base import build as build_b6
from b6_base import meta_vectors
from baselines import score_screen
from train_funcmap2 import carve_validation, load, split

HERE = Path(__file__).resolve().parent
# FM_DATA_DIR selects an alternate data build (e.g. data_b6); default unchanged.
DATA = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOSS = Path(os.environ.get(
    "AX_LOSS_DIR", "exp_loss"))
RESULTS = HERE / "results" / "axis_folds"
PREDS = HERE / "results" / "axis_preds"

EPOCHS = int(os.environ.get("AX_EPOCHS", 40))
VAL_FRAC = float(os.environ.get("AX_VAL_FRAC", 0.10))
LR = float(os.environ.get("AX_LR", 3e-4))
WEIGHT_DECAY = float(os.environ.get("AX_WEIGHT_DECAY", 1e-2))
CONTEXT_K = int(os.environ.get("AX_CONTEXT_K", 128))
GENES_PER_SCREEN = int(os.environ.get("AX_GENES_PER_SCREEN", 4096))
BATCH = int(os.environ.get("AX_BATCH", 8192))
RANK_WEIGHT = float(os.environ.get("AX_RANK_WEIGHT", 1.0))
VALUE_WEIGHT = float(os.environ.get("AX_VALUE_WEIGHT", 0.25))
PAIR_REPEATS = int(os.environ.get("AX_PAIR_REPEATS", 4))
PAIR_EPS = float(os.environ.get("AX_PAIR_EPS", 0.05))
GRAD_CLIP = float(os.environ.get("AX_GRAD_CLIP", 1.0))
TAG = os.environ.get("AX_TAG", "axisrc")


def screen_coordinates(scr: pd.DataFrame, phf: dict) -> np.ndarray:
    """Exact low-dimensional factor of B6's fixed metadata cosine matrix."""
    v = meta_vectors(scr.sort_values("screen_id"), phf).astype(np.float64)
    gram = v @ v.T
    eigval, eigvec = np.linalg.eigh(gram)
    keep = eigval > 1e-9
    x = eigvec[:, keep] * np.sqrt(eigval[keep])[None, :]
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    err = float(np.max(np.abs(x @ x.T - gram)))
    if err > 2e-5:
        raise AssertionError(f"screen-coordinate factor changes metadata cosine: max error {err}")
    print(f"[screen] exact cosine factor: {v.shape[1]} raw fields -> {x.shape[1]} coordinates; "
          f"max Gram error {err:.2e}", flush=True)
    return x.astype(np.float32)


def block_matrix(scr: pd.DataFrame, rung: str) -> np.ndarray:
    """Information boundary used for both fit and held queries."""
    ss = scr.sort_values("screen_id").reset_index(drop=True)
    block = np.eye(len(ss), dtype=bool)
    if rung.startswith("2"):
        keys = list(zip(ss.study.astype(str), ss.pheno_id.astype(int)))
    elif rung.startswith("3") or rung.startswith("1c"):
        keys = ss.study.astype(str).tolist()
    elif rung.startswith("4"):
        keys = ss.canon.astype(str).tolist()
    else:
        keys = None
    if keys is not None:
        group = pd.factorize(pd.Series(keys).astype(str))[0]
        block |= group[:, None] == group[None, :]
    return block


def make_context(df: pd.DataFrame, fit: np.ndarray, n_gene: int, n_screen: int,
                 context_k: int, seed: int):
    """Direct same-gene values plus sampled source-column tokens, all from fit rows only."""
    y = np.zeros((n_gene, n_screen), np.float32)
    o = np.zeros((n_gene, n_screen), bool)
    sub = df.iloc[fit].copy()
    mu = sub.groupby("screen_id").unified_signed.transform("mean")
    sd = sub.groupby("screen_id").unified_signed.transform("std").clip(lower=1e-3)
    sub["source_z"] = ((sub.unified_signed - mu) / sd).fillna(0.0)
    gi, si = sub.gene_id.to_numpy(), sub.screen_id.to_numpy()
    y[gi, si] = sub.source_z.to_numpy(np.float32)
    o[gi, si] = True

    cg = np.zeros((n_screen, context_k), np.int64)
    cy = np.zeros((n_screen, context_k), np.float32)
    co = np.zeros((n_screen, context_k), bool)
    rng = np.random.RandomState(991 + seed)
    for s, rows in sub.groupby("screen_id").groups.items():
        rows = np.asarray(list(rows), dtype=np.int64)
        take = rows if len(rows) <= context_k else rng.choice(rows, context_k, replace=False)
        d = df.loc[take]
        cg[int(s), :len(take)] = d.gene_id.to_numpy()
        cy[int(s), :len(take)] = y[d.gene_id.to_numpy(), int(s)]
        co[int(s), :len(take)] = True
    return y, o, cg, cy, co


def pairwise_order_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Direct ordering objective, averaged over several random pairings."""
    if pred.numel() < 2:
        return pred.new_zeros(())
    losses = []
    for _ in range(PAIR_REPEATS):
        j = torch.randperm(pred.numel(), device=pred.device)
        delta = target - target[j]
        keep = delta.abs() > PAIR_EPS
        if bool(keep.any()):
            sign = delta[keep].sign()
            losses.append(F.softplus(-sign * (pred[keep] - pred[j][keep])).mean())
    return torch.stack(losses).mean() if losses else pred.new_zeros(())


def mean_screen_rho(df: pd.DataFrame, idx: np.ndarray, pred: np.ndarray) -> float:
    d = df.iloc[idx]
    sid = d.screen_id.to_numpy()
    truth = d.unified_signed.to_numpy()
    out = []
    for s in np.unique(sid):
        m = sid == s
        ok = np.isfinite(pred[m]) & np.isfinite(truth[m])
        if ok.sum() >= 20 and np.ptp(pred[m][ok]) > 0 and np.ptp(truth[m][ok]) > 0:
            out.append(float(spearmanr(pred[m][ok], truth[m][ok]).statistic))
    return float(np.mean(out)) if out else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", choices=["dev", "prod"], default="dev")
    ap.add_argument("--prod-epoch", type=int)
    a = ap.parse_args()
    if a.stage == "prod" and a.prod_epoch is None:
        ap.error("--prod-epoch is required in production")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    df, sz, _, gene_feat, phf, _, scr, feat_mask = load()
    folds = pd.read_csv(DATA / "folds.csv")
    outer_fit, test, _ = split(df, scr, folds, a.rung, a.fold, a.seed)
    if a.stage == "dev":
        fit, val, val_desc = carve_validation(
            df, scr, a.rung, outer_fit, VAL_FRAC, a.seed, "group")
        epochs = EPOCHS
    else:
        fit, val, val_desc = outer_fit, np.array([], np.int64), "production:no-validation"
        epochs = int(a.prod_epoch)
    print(f"[split] stage={a.stage} fit={len(fit):,} val={len(val):,} "
          f"test={len(test):,} ({val_desc})", flush=True)

    block = block_matrix(scr, a.rung)
    y, o, cg, cy, co = make_context(
        df, fit, sz["gene"], sz["screen"], CONTEXT_K, a.seed)
    test_g, test_s = df.gene_id.to_numpy()[test], df.screen_id.to_numpy()[test]
    assert not o[test_g, test_s].any(), "outer test values entered attention context"
    if len(val):
        vg, vs = df.gene_id.to_numpy()[val], df.screen_id.to_numpy()[val]
        assert not o[vg, vs].any(), "validation values entered attention context"

    model = AxisAttention(screen_coordinates(scr, phf), gene_feat, feat_mask).to(DEV)
    model.set_context(y, o, cg, cy, co)
    model.set_block(block)
    counts = model.parameter_counts()
    n_param = sum(counts.values())
    print(f"[model] {n_param:,} trainable parameters: {json.dumps(counts, sort_keys=True)}", flush=True)
    print(f"[model] observation/parameter ratio={len(fit) / n_param:.1f}; "
          f"screen/selector-parameter ratio={sz['screen'] / model.log_feature_scale.numel():.2f}",
          flush=True)

    target = torch.as_tensor(df.sig_rz.to_numpy(np.float32), device=DEV)

    def predict(idx: np.ndarray, with_loss: bool = False):
        model.eval()
        pp, cc, ll, nn = [], [], 0.0, 0
        with torch.no_grad():
            for j in range(0, len(idx), BATCH):
                ix = idx[j:j + BATCH]
                g = torch.as_tensor(df.gene_id.to_numpy()[ix], dtype=torch.long, device=DEV)
                s = torch.as_tensor(df.screen_id.to_numpy()[ix], dtype=torch.long, device=DEV)
                p, c = model(g, s)
                pn = p.detach().cpu().numpy(); cn = c.detach().cpu().numpy()
                pp.append(pn); cc.append(cn)
                if with_loss and bool(c.any()):
                    per = F.smooth_l1_loss(p[c], target[ix][c])
                    rank = pairwise_order_loss(p[c], target[ix][c])
                    ll += float(VALUE_WEIGHT * per + RANK_WEIGHT * rank) * int(c.sum())
                    nn += int(c.sum())
        pred = np.concatenate(pp) if pp else np.array([], np.float32)
        cov = np.concatenate(cc) if cc else np.array([], bool)
        pred[~cov] = np.nan
        return pred, cov, ll / max(nn, 1)

    # Required containment assertion: the untrained attention model is exactly B6, including its
    # undefined-coverage contract.  Check all validation and test queries before any optimizer step.
    check_idx = np.concatenate([val, test]) if len(val) else test
    blocked = {s: set(np.where(block[s])[0].tolist()) for s in range(sz["screen"])}
    b6 = build_b6(df.iloc[check_idx].reset_index(drop=True), scr, phf, y, o, blocked)[:, 0]
    p0, c0, _ = predict(check_idx)
    finite = c0 & np.isfinite(p0)
    max_diff = float(np.max(np.abs(p0[finite] - b6[finite]))) if finite.any() else 0.0
    # NumPy builds B6 in float32 after a CPU cosine matmul, while the model factors that Gram
    # matrix on CPU and performs the softmax/value reduction in CUDA float32.  Across 134k--564k
    # held queries the worst reduction-order discrepancy is 2.24e-5.  Keep a tight numerical guard
    # but allow that backend-level rounding; rank/coverage equality is audited separately.
    if max_diff > 5e-5:
        raise AssertionError(f"epoch-0 attention is not B6: max difference {max_diff}")
    print(f"[containment] epoch-0 attention == B6 on {int(finite.sum()):,} covered held queries; "
          f"max |difference|={max_diff:.2e}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []

    def validation(epoch: int, train_loss: float):
        if not len(val):
            return
        pv, cv, vl = predict(val, with_loss=True)
        rho = mean_screen_rho(df, val, pv)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=vl, val_rho=rho,
                            coverage=float(cv.mean()), lr=float(opt.param_groups[0]["lr"]),
                            tau=float(model.log_tau.clamp(math.log(.02), math.log(1.)).exp()),
                            feature_scale_sd=float(model.log_feature_scale.detach().std()),
                            column_key_norm=float(model.column_to_key.weight.detach().norm())))
        print(f"[val] ep={epoch:02d} train={train_loss:.5f} val={vl:.5f} rho={rho:+.4f} "
              f"tau={history[-1]['tau']:.4f} colnorm={history[-1]['column_key_norm']:.4f}",
              flush=True)

    validation(0, float("nan"))
    by_screen = {int(s): rows.to_numpy(np.int64)
                 for s, rows in df.iloc[fit].groupby("screen_id").groups.items()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.RandomState(10007 * a.seed + epoch)
        screens = np.array(list(by_screen)); rng.shuffle(screens)
        total, n_total = 0.0, 0
        for s0 in screens:
            rows = by_screen[int(s0)]
            if len(rows) > GENES_PER_SCREEN:
                rows = rng.choice(rows, GENES_PER_SCREEN, replace=False)
            rng.shuffle(rows)
            for j in range(0, len(rows), BATCH):
                ix = rows[j:j + BATCH]
                g = torch.as_tensor(df.gene_id.to_numpy()[ix], dtype=torch.long, device=DEV)
                s = torch.full((len(ix),), int(s0), dtype=torch.long, device=DEV)
                pred, covered = model(g, s)
                if not bool(covered.any()):
                    continue
                pred, truth = pred[covered], target[ix][covered]
                value_loss = F.smooth_l1_loss(pred, truth)
                rank_loss = pairwise_order_loss(pred, truth)
                loss = VALUE_WEIGHT * value_loss + RANK_WEIGHT * rank_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch}, screen {s0}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP, error_if_nonfinite=True)
                opt.step()
                n = int(covered.sum())
                total += float(loss.detach()) * n; n_total += n
        sched.step()
        validation(epoch, total / max(n_total, 1))

    safe = str(a.fold).replace(":", "_").replace("/", "_")
    if a.stage == "dev":
        out = LOSS / TAG / a.rung
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(out / f"{safe}__s{a.seed}.csv", index=False)
        print(f"[dev] wrote complete validation curve: {out / (safe + f'__s{a.seed}.csv')}")
        print("[dev] outer test was not scored", flush=True)
        return 0

    pred, covered, _ = predict(test)
    d = df.iloc[test].copy()
    d["pred_sig"] = pred
    rows = []
    sinfo = scr.set_index("screen_id")
    for sid, dd in d.groupby("screen_id"):
        info = sinfo.loc[sid]
        metric = score_screen(dd.assign(sig_rz=dd.unified_signed), "pred_sig")
        rows.append(dict(rung=a.rung, fold=a.fold, seed=a.seed, model="axisrc",
                         fold_screen=int(sid), study=info.study, readout=info.canon,
                         organism=info.organism, prod_epoch=epochs, n_params=n_param,
                         minutes=round((time.time() - t0) / 60, 2), **metric))
    result = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    result.to_csv(RESULTS / f"{a.rung}__{safe}__s{a.seed}__ep{epochs}.csv", index=False)
    d[["screen_id", "gene_id", "unified_signed", "hit", "pred_sig"]].to_parquet(
        PREDS / f"{a.rung}__{safe}__s{a.seed}__ep{epochs}.parquet", index=False)
    print(result[["fold_screen", "n_scored", "rho"]].to_string(index=False))
    print(f"[prod] mean screen rho={result.rho.mean():+.4f}; coverage={covered.mean():.3f}; "
          f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
