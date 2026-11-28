"""Train FuncMap for ONE fold of the ladder and score it. Fold-table driven, one process per fold.

Port of tensor/train_funcmap.py to the v2 substrate. `tensor/model_funcmap.py` is reused unchanged.
Four differences, each for a stated reason:

  * reads `data3/` and uses **`sig_rz`** (the winsorized per-screen z computed and audited at build)
    as the regression target, instead of re-deriving a mean/sd z here. Classic z gave |z| up to 63.5
    on this corpus because of one screen's heavy tail.
  * drops `recover_significant_only_hits()` -- the corpus no longer contains the significant-only
    columns it patched, and constant-hit screens are already NULL.
  * splits come from `data3/folds.csv`, so the set of folds is fixed and countable before any run.
  * ZERO-SHOT IS AUTOMATIC: any raw phenotype with no training rows has its latent zeroed, whatever
    the rung. Hand-maintaining a `held_pheno` list per rung is how a phenotype latent quietly stays
    trained on data the fold was supposed to hide.

  python train_funcmap2.py --rung 4_readout_out --fold readout:il2_production --seed 0
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b6_base                                                     # noqa: E402
import knn_features                                                # noqa: E402
from baselines import score_screen                                  # noqa: E402
from model_funcmap import to_dev                                    # noqa: E402
from model_funcmap2 import FuncMapMasked as FuncMap                 # noqa: E402

# FM_DATA_DIR selects an alternate data build (e.g. data_b6); default unchanged.
DATA = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
CKPT = HERE / "ckpt"
RES = HERE / "results" / "folds"
PRED = HERE / "results" / "preds"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = int(os.environ.get("FM_EPOCHS", 120))
# Diagnostic knobs for the rank-collapse investigation. Every default reproduces the behaviour of
# the completed ladder exactly, so setting none of them is a no-op.
PHENO_DROP = float(os.environ.get("FM_PHENO_DROP", 0.5))   # phenotype-latent dropout (model default)
GB_DECAY = float(os.environ.get("FM_GB_DECAY", 0.0))       # weight decay on the global gene biases
W_HIT = float(os.environ.get("FM_W_HIT", 1.0))             # weight on the hit BCE term
W_RANK = float(os.environ.get("FM_W_RANK", 0.0))           # weight on a WITHIN-SCREEN ranking loss
LATENT_DECAY = float(os.environ.get("FM_LATENT_DECAY", 1e-5))
TAG = os.environ.get("FM_TAG", "")            # suffix for sweep outputs; "" = the ladder's own files
BATCH = int(os.environ.get("FM_BATCH", 8192))
LR = float(os.environ.get("FM_LR", 4e-3))
DIM = int(os.environ.get("FM_DIM", 0))               # 0 = leave the model's own D (96)
TRUNK_DROP = float(os.environ.get("FM_TRUNK_DROP", -1))     # <0 = leave the model's own 0.05
GENE_FEAT_DROP = float(os.environ.get("FM_GENE_FEAT_DROP", 0.0))
# Screen-blocked batching. With uniform row sampling, a batch of 8192 gives the MEDIAN screen only
# 17 rows and leaves 54 of 146 screens below the ranking loss's min_n=8 -- the 102-gene arms get
# 0.7 rows and never contribute to it at all. Blocking by screen puts many rows from few screens in
# each batch, which is what a within-screen objective actually needs.
BLOCK_SAMPLE = int(os.environ.get("FM_BLOCK_SAMPLE", 0))
HIT_TRUNK = int(os.environ.get("FM_HIT_TRUNK", 0))      # E2: give the hit head its own trunk
INTERACT = os.environ.get("FM_INTERACT", "")            # E4: "" | dot | dot_in | dot_cal | dot_only | hadamard | both
ATTN_ROW = int(os.environ.get("FM_ATTN_ROW", 0))        # row attention over other screens
ATTN_DIM = int(os.environ.get("FM_ATTN_DIM", 32))
ATTN_KEY = os.environ.get("FM_ATTN_KEY", "pheno")       # "pheno" (w_s only) | "psi" (raw fields too)
SCREEN_BAL = int(os.environ.get("FM_SCREEN_BAL", 1))    # repaired default: metric weights screens equally
LOWRANK = int(os.environ.get("FM_LOWRANK", 0))          # denoise the TRAINING target to rank k (0=off)
RANK_TARGET = os.environ.get("FM_RANK_TARGET", "z")     # "z" (current) | "rank" (Spearman surrogate)
SCREEN_CONTENT = int(os.environ.get("FM_SCREEN_CONTENT", 0))
ZERO_UNSEEN = int(os.environ.get("FM_ZERO_UNSEEN_ID", 0))
ATTN_GENE_COND = int(os.environ.get("FM_ATTN_GENE_COND", 0))
ATTN_VALUE = os.environ.get("FM_ATTN_VALUE", "additive")   # additive|concat|multiply|interaction
ATTN_TGT_MSG = int(os.environ.get("FM_ATTN_TARGET_MESSAGE", 0))
RANK_LOSS = os.environ.get("FM_RANK_LOSS", "pearson")      # pearson | pairwise
PAIR_EPS = float(os.environ.get("FM_PAIR_EPS", 0.1))
ATTN_DUMP = int(os.environ.get("FM_ATTN_DUMP", 0))      # save the attention map for attn_diag.py
KNN_INPUT = int(os.environ.get("FM_KNN_INPUT", 0))      # kNN features as an extra trunk stream
KNN_RESIDUAL = int(os.environ.get("FM_KNN_RESIDUAL", 0))  # signed = gate*knn_pred + delta
KNN_OOF = int(os.environ.get("FM_KNN_OOF", 0))          # bar each row's own study (out-of-fold)
ATTN_COL = int(os.environ.get("FM_ATTN_COL", 0))        # ISAB column attention over the target screen
COL_K = int(os.environ.get("FM_COL_K", 256))            # context genes sampled per screen
COL_INDUCE = int(os.environ.get("FM_COL_INDUCE", 32))   # ISAB inducing points
ATTN_DENSE = int(os.environ.get("FM_ATTN_DENSE", 0))    # densify source screens along the gene axis
STUDY_GENE = int(os.environ.get("FM_STUDY_GENE", 0))    # exp1: <u_g, e_study> in the ranking path
RETRIEVAL = os.environ.get("FM_RETRIEVAL", "")          # exp2/3: "" | pure | residual
RET_LOWRANK = int(os.environ.get("FM_RET_LOWRANK", 0))  # exp4: low-rank fallback for missing cells
RET_DENSE = int(os.environ.get("FM_RET_DENSE", 0))      # exp5: gene-neighbourhood densification
RET_WARM = int(os.environ.get("FM_RET_WARM", 1))        # repaired default: start exactly at B6
RET_SELECTOR_MODE = os.environ.get(
    "FM_RET_SELECTOR_MODE", "qk" if int(os.environ.get("FM_RET_QK", 1)) else "globals")
RET_CONTENT_ONLY = int(os.environ.get("FM_RET_CONTENT_ONLY", 1))
RET_GENE_COND = int(os.environ.get("FM_RET_GENE_COND", 0))
RET_CALIB = int(os.environ.get("FM_RET_CALIB", 0))
POSITIVE_CALIB = int(os.environ.get("FM_POSITIVE_CALIB", 1))
RET_VALUE = os.environ.get("FM_RET_VALUE", "plain_z")   # plain_z is bit-compatible with B6 values
RET_LR = float(os.environ.get("FM_RET_LR", 1e-4))
RET_DECAY = float(os.environ.get("FM_RET_DECAY", 1e-4))
GRAD_CLIP = float(os.environ.get("FM_GRAD_CLIP", 1.0))
SCHED_TMAX = int(os.environ.get("FM_SCHED_TMAX", 120))  # fixed across horizon/checkpoint comparisons
WANDB = int(os.environ.get("FM_WANDB", 0))              # log curves to wandb + exp_loss/
WB_PROJECT = os.environ.get("FM_WANDB_PROJECT", "funcmap-v2")
WB_ENTITY = os.environ.get("FM_WANDB_ENTITY", "") or None
# VALIDATION SPLIT.  The repaired default holds out a complete rung-matched group (screen sibling
# group / study / readout), and it is carved out BEFORE any retrieval context or train statistic is
# built.  `entry` remains available only as an explicitly requested legacy diagnostic.
VAL_FRAC = float(os.environ.get("FM_VAL_FRAC", 0.0))
VAL_MODE = os.environ.get("FM_VAL_MODE", "group")
EARLY_STOP = int(os.environ.get("FM_EARLY_STOP", 1))
PATIENCE = int(os.environ.get("FM_PATIENCE", 10))
MIN_DELTA = float(os.environ.get("FM_MIN_DELTA", 1e-4))
SAVE_EPOCHS = {int(x) for x in os.environ.get("FM_SAVE_EPOCHS", "").split(",") if x.strip()}
LOSS_DIR = Path(os.environ.get(
    "FM_LOSS_DIR", "exp_loss"))
RET_DUMP = int(os.environ.get("FM_RET_DUMP", 0))        # dump retrieval weights for the diagnostic
B6_BASE = int(os.environ.get("FM_B6_BASE", 0))          # signed = y_B6 + delta
B6_LAMBDA = float(os.environ.get("FM_B6_LAMBDA", 0.0))  # low-rank fallback weight (0 = exact B6)
FEWSHOT_K = int(os.environ.get("FM_FEWSHOT_K", 0))      # rung 3: genes REVEALED from the held study


def load():
    df = pd.read_csv(DATA / "obs.csv")
    m = json.loads((DATA / "maps.json").read_text())
    sz, mp = m["sizes"], m["maps"]

    gf = pd.read_csv(DATA / "gene_feats_esm2.csv")
    cols = [c for c in gf.columns if c not in ("gene_u", "esm_source", "organism", "feat_native")]
    inv = {int(v): k for k, v in mp["gene"].items()}
    gi = {g: i for i, g in enumerate(gf.gene_u)}
    F = np.zeros((sz["gene"], len(cols)), np.float32)
    src = gf[cols].to_numpy(np.float32)
    for gid in range(sz["gene"]):
        j = gi.get(inv[gid])
        if j is not None:
            F[gid] = src[j]
    # Standardise using ONLY the genes that have features, then zero the rest and hand the model a
    # mask. Standardising the whole matrix maps every all-zero row to one shared non-zero vector,
    # which the gene tower reads as a real (and species-confounded) signal.
    fmask = (np.abs(F).sum(1) > 0).astype(np.float32)
    have = fmask > 0
    mu, sd = F[have].mean(0), F[have].std(0) + 1e-6
    F = (F - mu) / sd
    F[~have] = 0.0
    print(f"[load] gene features present on {int(have.sum()):,}/{len(F):,} genes "
          f"({100 * have.mean():.1f}%); the rest are masked out of the feature branch", flush=True)

    phf = dict(np.load(DATA / "pheno_feats.npz", allow_pickle=True))
    scr = pd.read_csv(DATA / "screens.csv").sort_values("screen_id").reset_index(drop=True)
    scrd = {k: scr[k].to_numpy() for k in scr.columns
            if scr[k].dtype.kind in "iuf"}
    return df, sz, mp, F, phf, scrd, scr, fmask


def pairwise_rank_loss(pred, targ, screen, eps: float = 0.1, min_n: int = 8):
    """Pairwise logistic ranking, averaged per screen then across screens equally.

    L_rank = 1 - Pearson is scale- and mean-invariant but NOT rank-invariant: it is pulled by a
    handful of extreme genes (per-screen excess kurtosis reaches 16) while the metric, Spearman,
    weights every gene equally. On a noisy predictor the two differ by 0.066 on average.

    This optimises the ordering directly. Within each screen a random permutation pairs the rows,
    pairs with |y_i - y_j| <= eps are dropped as ties, and the loss is
        softplus( -sign(y_i - y_j) * (pred_i - pred_j) )
    which is exactly the log-loss of "did we order this pair correctly". Averaging per screen and
    then over screens matches the study-clustered, screen-equal metric.
    """
    out = pred.new_zeros(())
    n = 0
    for s_id in torch.unique(screen):
        m = screen == s_id
        k = int(m.sum())
        if k < min_n:
            continue
        pi, ti = pred[m], targ[m]
        perm = torch.randperm(k, device=pred.device)
        a, bx = torch.arange(k, device=pred.device), perm
        keep = (ti[a] - ti[bx]).abs() > eps
        if int(keep.sum()) < 2:
            continue
        d = torch.sign(ti[a][keep] - ti[bx][keep])
        out = out + torch.nn.functional.softplus(-d * (pi[a][keep] - pi[bx][keep])).mean()
        n += 1
    return out / max(n, 1)


def within_screen_rank_loss(pred, targ, screen, min_n: int = 8):
    """1 - Pearson(pred, targ), averaged over the screens present in this batch.

    Centering within screen removes the per-screen offset and dividing by the within-screen SD
    removes the per-screen scale -- exactly the two degrees of freedom CalibNet's alpha/beta already
    absorb. What is left is the ordering, which is what the metric measures and what the pointwise
    loss never asks for.

    Vectorised via segment reductions: the original per-screen Python loop made each run 6x slower
    (11:48 vs 1:47), which is prohibitive for a 2,588-fold ladder. Numerically identical.
    """
    uniq, inv = torch.unique(screen, return_inverse=True)
    k = int(uniq.numel())
    z = lambda: torch.zeros(k, device=pred.device, dtype=pred.dtype)
    cnt = z().index_add_(0, inv, torch.ones_like(pred))
    mp = z().index_add_(0, inv, pred) / cnt.clamp(min=1)
    mt = z().index_add_(0, inv, targ) / cnt.clamp(min=1)
    a, t = pred - mp[inv], targ - mt[inv]
    saa = z().index_add_(0, inv, a * a)
    stt = z().index_add_(0, inv, t * t)
    sat = z().index_add_(0, inv, a * t)
    ok = cnt >= min_n
    if not bool(ok.any()):
        return pred.new_zeros(())
    # Epsilon must be INSIDE the square root.  With the old
    #   sqrt(saa) * sqrt(stt) + eps
    # a constant prediction had a finite forward value but d sqrt(0)/dx=inf, producing NaN
    # gradients on the first batch containing such a screen.
    eps = torch.as_tensor(1e-8, dtype=pred.dtype, device=pred.device)
    corr = sat[ok] / torch.sqrt((saa[ok] + eps) * (stt[ok] + eps))
    corr = corr.clamp(-1.0, 1.0)
    return (1.0 - corr).mean()


def split(df, scr, folds, rung, fold, seed):
    """-> (train_idx, test_idx, tag). Every rung reduces to a set of held screens or held entries."""
    r = folds[(folds.rung == rung) & (folds.fold == fold)]
    assert len(r) == 1, f"fold {fold!r} not in the table for rung {rung!r}"
    r = r.iloc[0]

    if rung.startswith("1_"):
        # 5-fold CV over ENTRIES, stratified by screen: every entry is predicted exactly once.
        k = int(str(fold).replace("cv", ""))
        rng = np.random.RandomState(0)
        part = df.groupby("screen_id").cumcount()
        shuf = df.groupby("screen_id").screen_id.transform(
            lambda s: rng.permutation(len(s)))
        assign = shuf % 5
        te = np.where(assign.to_numpy() == k)[0]
        tr = np.where(assign.to_numpy() != k)[0]
        return tr, te, f"impute_cv{k}"

    if rung.startswith("1b") or rung.startswith("1c"):
        # PARTIAL-SCREEN COMPLETION: one screen is masked 5 ways while every OTHER screen stays
        # complete. Distinct from rung 1 (all screens masked at once) and rung 2 (target absent).
        #
        # 1c is the MATCHED CONTROL for the cross-study baselines (B5x/B4x): identical to 1b except
        # every OTHER screen from the target's own study is dropped from training, so the model gets
        # exactly the information set those baselines were restricted to -- the target's own
        # remaining 80% plus every screen from other studies. Comparing 1b vs 1c for FuncMap against
        # B5 vs B5x on the same masks is the only like-for-like version of this question. Without
        # it, a controlled baseline is being compared to an uncontrolled model.
        sid, k = int(r.held), int(r.cv)
        rng = np.random.RandomState(0)
        idx = np.where((df.screen_id == sid).to_numpy())[0]
        assign = rng.permutation(len(idx)) % 5
        te = idx[assign == k]
        tr = np.setdiff1d(np.arange(len(df)), te)
        if rung.startswith("1c"):
            study = scr.loc[scr.screen_id == sid, "study"].iloc[0]
            sibs = set(scr.loc[(scr.study == study) & (scr.screen_id != sid), "screen_id"])
            if sibs:
                keep = ~df.screen_id.isin(sibs).to_numpy()[tr]
                tr = tr[keep]
            assert not set(df.iloc[tr].screen_id) & sibs, "1c left same-study screens in training"
        return tr, te, f"screen{sid}_cv{k}"

    if rung.startswith("2"):
        held = {int(r.held)}
        blocked = {int(x) for x in str(r.blocked).split(";") if x and x != "nan"}
    elif rung.startswith("3"):
        held = set(scr.loc[scr.study == r.held, "screen_id"])
        blocked = set()
    elif rung.startswith("4"):
        held = set(scr.loc[scr.canon == r.held, "screen_id"])
        blocked = set()
    else:
        raise SystemExit(f"unknown rung {rung}")

    te = df.index[df.screen_id.isin(held)].to_numpy()
    tr = df.index[~df.screen_id.isin(held | blocked)].to_numpy()

    if FEWSHOT_K > 0 and rung.startswith("3"):
        # FEW-SHOT: reveal K observations from EACH held screen into training, score on the rest.
        # This is the k-curve the pre-registration enumerates (k in {0,10,50,200,1000}) and that
        # neither v1 nor v2 ever implemented -- `KS` existed only as a stratifier column in
        # make_folds.py. Revealing per SCREEN rather than per STUDY keeps every held screen
        # represented at the same depth, so the curve is not dominated by the largest screen.
        rs = np.random.RandomState(1000 + seed)
        sid_te = df.screen_id.to_numpy()[te]
        reveal = []
        for hs in np.unique(sid_te):
            pos = np.where(sid_te == hs)[0]
            take = min(FEWSHOT_K, len(pos) - 1)              # never reveal an entire screen
            if take > 0:
                reveal.append(te[pos[rs.permutation(len(pos))[:take]]])
        if reveal:
            rev = np.concatenate(reveal)
            tr = np.concatenate([tr, rev])
            te = np.setdiff1d(te, rev)
            assert len(np.intersect1d(tr, te)) == 0, "few-shot revealed rows leaked into test"
        return tr, te, f"{rung}:{fold}:k{FEWSHOT_K}"
    return tr, te, f"{rung}:{fold}"


def carve_validation(df, scr, rung, tr, frac, seed, mode="group"):
    """Return fit rows, validation rows, and a human-readable split description.

    Group mode mirrors the outer information boundary.  All rows from selected groups are removed
    before target normalisation, contexts, biases, or optimizer statistics are constructed.
    """
    tr = np.asarray(tr)
    if frac <= 0:
        return tr, np.array([], dtype=tr.dtype), "disabled"
    if mode not in {"group", "entry"}:
        raise ValueError(f"FM_VAL_MODE must be 'group' or 'entry', got {mode!r}")
    rs = np.random.RandomState(12345 + seed)
    if mode == "entry" or rung.startswith("1"):
        perm = rs.permutation(len(tr))
        n = max(1, int(round(frac * len(tr))))
        va, fit = tr[perm[:n]], tr[perm[n:]]
        return fit, va, f"entry:{len(va)}"

    sinfo = scr.set_index("screen_id")
    train_s = df.screen_id.to_numpy()[tr]
    if rung.startswith("2"):
        skey = {int(s): f"{r.study}|{int(r.pheno_id)}" for s, r in sinfo.iterrows()}
        kind = "screen-sibling"
    elif rung.startswith("3"):
        skey = sinfo.study.astype(str).to_dict(); kind = "study"
    elif rung.startswith("4"):
        skey = sinfo.canon.astype(str).to_dict(); kind = "readout"
    else:
        raise ValueError(f"group validation is undefined for rung {rung!r}")
    row_key = np.asarray([skey[int(s)] for s in train_s], dtype=object)
    keys, counts = np.unique(row_key, return_counts=True)
    order = rs.permutation(len(keys))
    target = max(1, int(round(frac * len(tr))))
    chosen, n = [], 0
    for i in order:
        chosen.append(keys[i]); n += int(counts[i])
        if n >= target:
            break
    hold = np.isin(row_key, chosen)
    fit, va = tr[~hold], tr[hold]
    assert len(fit) and len(va) and len(np.intersect1d(fit, va)) == 0
    return fit, va, f"{kind}:{','.join(map(str, chosen))} ({len(va)} rows)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ablate", default="full",
                    choices=["full", "latent_only", "feat_only", "no_pheno"])
    ap.add_argument("--save-ckpt", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    df, sz, mp, F, phf, scrd, scr, fmask = load()
    folds = pd.read_csv(DATA / "folds.csv")
    if a.ablate == "no_pheno":
        df["pheno_id"] = 0
        scrd["pheno_id"] = np.zeros_like(scrd["pheno_id"])

    tr, te, tag = split(df, scr, folds, a.rung, a.fold, a.seed)
    outer_tr_n = len(tr)
    tr, va, val_desc = carve_validation(df, scr, a.rung, tr, VAL_FRAC, a.seed, VAL_MODE)
    if len(va):
        print(f"[val] mode={VAL_MODE}; held {val_desc}; {len(tr):,}/{outer_tr_n:,} outer-train "
              f"rows remain for fitting", flush=True)
    trdf = df.iloc[tr]

    # ZERO-SHOT, derived rather than declared: a phenotype with no training rows cannot have a
    # meaningful latent, so it must be placed from phi_p alone.
    seen = set(trdf.pheno_id.unique())
    held_pheno = sorted(set(df.pheno_id.unique()) - seen)

    # The regression target. For whole-screen holdouts `sig_rz` from the build is correct (a held
    # screen has no training rows to standardise from). For the WITHIN-SCREEN imputation split it
    # would leak the held entries into their own screen's centre and scale, so recompute on train.
    if a.rung.startswith("1_") or a.rung.startswith("1b") or a.rung.startswith("1c"):
        mu = trdf.groupby("screen_id").unified_signed.mean()
        sd = trdf.groupby("screen_id").unified_signed.std().clip(lower=1e-3)
        lo = trdf.groupby("screen_id").unified_signed.quantile(0.01)
        hi = trdf.groupby("screen_id").unified_signed.quantile(0.99)
        w = df.unified_signed.clip(lower=df.screen_id.map(lo), upper=df.screen_id.map(hi))
        y = (w - df.screen_id.map(mu)) / df.screen_id.map(sd)
        df = df.assign(sig_rz=y)
        assert not df.iloc[te].sig_rz.isna().all(), "train-only standardisation left no test target"

    y_hit = torch.tensor(df.hit.fillna(0).to_numpy(), dtype=torch.float32, device=DEV)
    y_sig = torch.tensor(df.sig_rz.fillna(0).to_numpy(), dtype=torch.float32, device=DEV)
    hit_ok = torch.tensor(df.hit.notna().to_numpy(), device=DEV)
    sig_ok = torch.tensor(df.sig_rz.notna().to_numpy(), device=DEV)
    p = float(np.nanmean(trdf.hit)) if trdf.hit.notna().any() else 0.05
    pos_w = torch.tensor(min((1 - p) / max(p, 1e-3), 12.0), device=DEV)
    gh = trdf.groupby("gene_id").hit.mean().clip(0.01, 0.99).dropna()
    gb = np.zeros(sz["gene"], np.float32)
    gb[gh.index.to_numpy()] = np.log(gh / (1 - gh)).to_numpy()

    # ---- UNSEEN-ID DIAGNOSTIC, printed for every fold -------------------------------------
    seen_g = set(trdf.gene_id.unique())
    te_g = set(df.iloc[te].gene_id.unique())
    seen_s = set(trdf.screen_id.unique()); seen_st = set(trdf.study_id.unique())
    n_pheno_total = df.pheno_id.nunique()
    print(f"[ids] pheno {n_pheno_total} total / {len(seen)} seen / {len(held_pheno)} unseen | "
          f"gene {df.gene_id.nunique():,} total / {len(te_g - seen_g):,} unseen IN TEST | "
          f"screen {df.screen_id.nunique() - len(seen_s)} unseen | "
          f"study {df.study_id.nunique() - len(seen_st)} unseen", flush=True)
    print(f"[fm2] {tag} seed={a.seed} ablate={a.ablate} dev={DEV} "
          f"train={len(tr):,} test={len(te):,} held_pheno={len(held_pheno)}", flush=True)

    torch.manual_seed(a.seed)
    if LOWRANK > 0:
        # DENOISED SUPERVISION. Test-retest reliability of these screens is 0.266, so ~73% of every
        # target value is measurement noise, and the model spends its capacity fitting it. The
        # informative structure is low-rank -- B4_svd_r32 is the strongest imputation baseline for
        # exactly this reason, and tfm-perturbation predicts in a PCA-50 space rather than raw gene
        # space for the same reason.
        #
        # Replace the TRAINING targets with their rank-k reconstruction. TEST targets stay raw, so
        # the evaluation is unchanged and this cannot flatter the score. The factorisation sees
        # training cells only, so held entries/columns/studies never enter it.
        ng_, ns_ = sz["gene"], sz["screen"]
        Mtr = np.full((ng_, ns_), np.nan, np.float32)
        sub_ = df.iloc[tr]
        Mtr[sub_.gene_id.to_numpy(), sub_.screen_id.to_numpy()] = sub_.sig_rz.to_numpy(np.float32)
        obs_m = ~np.isnan(Mtr)
        col_mu = np.nan_to_num(np.nanmean(Mtr, axis=0))
        X = np.where(obs_m, np.nan_to_num(Mtr), col_mu[None, :])
        for _ in range(8):                                  # soft-impute iterations
            U, sv, Vt = np.linalg.svd(X, full_matrices=False)
            Xr = (U[:, :LOWRANK] * sv[:LOWRANK]) @ Vt[:LOWRANK]
            X = np.where(obs_m, np.nan_to_num(Mtr), Xr)
        yv = df.sig_rz.to_numpy(np.float32).copy()
        gi_, si_ = df.gene_id.to_numpy(), df.screen_id.to_numpy()
        yv[tr] = Xr[gi_[tr], si_[tr]]                        # TRAIN rows only
        keep_var = float(np.nanvar(Xr[obs_m]) / max(np.nanvar(Mtr[obs_m]), 1e-9))
        raw = df.sig_rz.to_numpy(np.float32).copy()
        df = df.assign(sig_rz=yv)
        # y_sig was materialised ABOVE, so it must be rebuilt or the denoising is a silent no-op.
        y_sig = torch.tensor(df.sig_rz.fillna(0).to_numpy(), dtype=torch.float32, device=DEV)
        assert np.allclose(np.nan_to_num(yv[te]), np.nan_to_num(raw[te])), "TEST targets were modified"
        chg = float(np.nanmean(np.abs(yv[tr] - raw[tr])))
        print(f"[lowrank] k={LOWRANK}: TRAIN targets -> rank-{LOWRANK} reconstruction "
              f"(mean |change| {chg:.3f}, variance retained {keep_var:.2f}); "
              f"test targets verified untouched", flush=True)

    # OBJECTIVE/METRIC MISMATCH. L_rank is 1 - PEARSON(pred, target) on VALUES, but the metric is
    # SPEARMAN. Pearson is pulled by a few extreme genes (per-screen excess kurtosis reaches 16)
    # while Spearman weights every gene equally; on a noisy predictor the two differ by 0.066 on
    # average. Ranking the TARGET within screen makes the surrogate agree with the metric, and costs
    # no differentiability because the target is fixed. Computed AFTER any low-rank denoising so the
    # two options compose.
    # Rank each information partition independently.  The old all-data groupby let held entry
    # labels determine the rank targets of training entries on rung 1, even though those held values
    # never entered the pointwise loss.  Whole-screen rungs were unaffected, but the implementation
    # should enforce the boundary rather than rely on that special case.
    _rk = pd.Series(np.nan, index=df.index, dtype=float)
    for _part in (np.asarray(tr), np.asarray(va), np.asarray(te)):
        if len(_part):
            _subrank = df.iloc[_part].groupby("screen_id").sig_rz.rank(pct=True)
            _rk.iloc[_part] = (_subrank - 0.5) * 3.464       # approximately unit variance
    y_rank = torch.tensor(_rk.fillna(0).to_numpy(), dtype=torch.float32, device=DEV)

    model = FuncMap(sz, F, phf, scrd, DEV, feat_mask=fmask,
                    hit_trunk=bool(HIT_TRUNK), interact=INTERACT,
                    attn_row=ATTN_ROW, attn_dim=ATTN_DIM, attn_key=ATTN_KEY,
                    screen_content=bool(SCREEN_CONTENT),
                    zero_unseen=bool(ZERO_UNSEEN), attn_gene_cond=bool(ATTN_GENE_COND),
                    attn_value=ATTN_VALUE,
                    attn_target_message=bool(ATTN_TGT_MSG),
                    knn_input=(len(knn_features.FEATS) if KNN_INPUT or KNN_RESIDUAL else 0),
                    knn_residual=bool(KNN_RESIDUAL),
                    attn_col=ATTN_COL, col_induce=COL_INDUCE,
                    attn_dense=(ATTN_DENSE or RET_DENSE),
                    study_gene=STUDY_GENE, retrieval=RETRIEVAL,
                    ret_lowrank=RET_LOWRANK, ret_dense=RET_DENSE,
                    ret_warm=RET_WARM, ret_selector_mode=RET_SELECTOR_MODE,
                    ret_content_only=bool(RET_CONTENT_ONLY),
                    ret_gene_cond=bool(RET_GENE_COND), ret_calib=bool(RET_CALIB),
                    positive_calib=bool(POSITIVE_CALIB),
                    b6_base=B6_BASE,
                    b6_nfeat=len(b6_base.FEATS)).to(DEV)
    if KNN_INPUT or KNN_RESIDUAL:
        # Y/O from TRAINING ROWS ONLY -- identical construction to the attention context, so the
        # rung's leakage rules apply by construction rather than by a special case.
        ngk, nsk = sz["gene"], sz["screen"]
        Yk = np.zeros((ngk, nsk), np.float32); Ok = np.zeros((ngk, nsk), np.float32)
        sk = df.iloc[tr]
        Yk[sk.gene_id.to_numpy(), sk.screen_id.to_numpy()] = np.nan_to_num(sk.sig_rz.to_numpy())
        Ok[sk.gene_id.to_numpy(), sk.screen_id.to_numpy()] = 1.0
        tg = df.gene_id.to_numpy()[te]; ts = df.screen_id.to_numpy()[te]
        assert int(Ok[tg, ts].sum()) == 0, "kNN context contains TEST cells"
        # correlation similarity needs training cells in the target column; only rungs 1/1b/1c have
        # them. For column-holdout rungs the metadata form is the ONLY defined choice, not a pick.
        use_corr = a.rung.startswith("1")
        KF = knn_features.build(df, scr, phf, Yk, Ok, use_corr=use_corr, oof=bool(KNN_OOF))
        knn_t = torch.tensor(KF, dtype=torch.float32, device=DEV)
        print(f"[knn] {'correlation' if use_corr else 'metadata'} similarity; "
              f"{len(knn_features.FEATS)} features; oof={bool(KNN_OOF)}; "
              f"test cells in context: 0 (asserted)", flush=True)
    else:
        knn_t = None

    if ZERO_UNSEEN:
        model.set_seen(sorted(seen_g), sz["gene"])
        with torch.no_grad():
            unseen = sorted(te_g - seen_g)[:64]
            if unseen:
                gg = torch.tensor(unseen, device=DEV)
                assert float((model.latent_gene(gg) * model.SEEN_GENE[gg]).abs().max()) == 0.0, \
                    "unseen gene latents are not exactly zero"
        print(f"[ids] FM_ZERO_UNSEEN_ID=1: {len(te_g - seen_g):,} unseen gene latents forced to 0 "
              f"(assertion passed)", flush=True)

    if ATTN_COL or ATTN_DENSE or RET_DENSE:
        # CONTEXT/QUERY SPLIT. Sample K training cells per screen as the column-attention context
        # and REMOVE them from the training indices, so no gene ever appears in the summary used to
        # predict itself. A shared per-screen summary cannot drop individual genes at query time,
        # which is why the split has to happen here rather than inside the model.
        rs_c = np.random.RandomState(7 + a.seed)
        gi_all = df.gene_id.to_numpy(); si_all = df.screen_id.to_numpy()
        ctx_g = np.zeros((sz["screen"], COL_K), np.int64)
        ctx_y = np.zeros((sz["screen"], COL_K), np.float32)
        ctx_m = np.zeros((sz["screen"], COL_K), np.float32)
        tr_set = np.zeros(len(df), bool); tr_set[tr] = True
        chosen = []
        for s_id in range(sz["screen"]):
            rows_s = np.where(tr_set & (si_all == s_id))[0]
            if len(rows_s) == 0:
                continue                                     # held column -> mask stays 0
            take = rows_s if len(rows_s) <= COL_K else rs_c.choice(rows_s, COL_K, replace=False)
            ctx_g[s_id, :len(take)] = gi_all[take]
            ctx_y[s_id, :len(take)] = np.nan_to_num(df.sig_rz.to_numpy()[take])
            ctx_m[s_id, :len(take)] = 1.0
            chosen.append(take)
        ctx_rows = np.concatenate(chosen) if chosen else np.array([], int)
        tr = np.setdiff1d(tr, ctx_rows)                      # context rows never enter the loss
        te_g2 = set(zip(df.gene_id.to_numpy()[te], df.screen_id.to_numpy()[te]))
        leak = sum(1 for s_id in range(sz["screen"])
                   for k in range(COL_K)
                   if ctx_m[s_id, k] > 0 and (int(ctx_g[s_id, k]), s_id) in te_g2)
        assert leak == 0, f"column context contains {leak} TEST cells"
        n_scr_ctx = int((ctx_m.sum(1) > 0).sum())
        print(f"[col] ISAB context: {n_scr_ctx}/{sz['screen']} screens have a column "
              f"({len(ctx_rows):,} rows moved out of the loss); {sz['screen']-n_scr_ctx} held "
              f"columns masked to zero; 0 test cells (asserted)", flush=True)
        model.set_col_context(ctx_g, ctx_y, ctx_m)

    # ---- SHARED ELIGIBILITY MASK --------------------------------------------------------
    # BLOCK[s, j] = 1 if source screen j is ineligible for target screen s under THIS rung.
    # Built from the rung's own holdout relation, and applied to TRAINING and TEST rows alike so
    # the model cannot learn a retrieval policy over sources the evaluation deletes.
    #   2a/2b : study + pheno_id siblings  (make_folds.py:78 -- NOT study+canon, which differs
    #           for 91 of 146 screens)
    #   3     : same study
    #   4     : same canonical readout
    #   1/1b  : entry holdout, no column is removed -> target screen only
    ss = scr.sort_values("screen_id").reset_index(drop=True)
    nS = len(ss)
    BLOCK = np.eye(nS, dtype=np.float32)
    if a.rung.startswith("2"):
        key = list(zip(ss.study, ss.pheno_id))
    elif a.rung.startswith("3") or a.rung.startswith("1c"):
        key = list(ss.study)
    elif a.rung.startswith("4"):
        key = list(ss.canon)
    else:
        key = None
    if key is not None:
        K = pd.factorize(pd.Series(key).astype(str))[0]      # exact; hash() is salted per process
        BLOCK = np.maximum(BLOCK, (K[:, None] == K[None, :]).astype(np.float32))
    n_bar = float(BLOCK.sum(1).mean())
    print(f"[block] rung {a.rung}: mean {n_bar:.1f}/{nS} sources barred per target "
          f"(identity-only = 1.0)", flush=True)
    if int(os.environ.get("FM_BLOCK", 1)):
        model.set_block(BLOCK)                 # FM_BLOCK=0 -> unmasked arm of the 2x2
    else:
        print("[block] DISABLED (FM_BLOCK=0): training pool keeps the target's rung-mates",
              flush=True)
    # The mask must reproduce what the fold table itself holds out for the TEST screen.
    # `BLOCK[h,h] > 0` is true by np.eye construction and proves nothing. Check the mask against
    # the AUTHORITATIVE definition -- the fold table's own `blocked` column -- which is exactly the
    # comparison that would have caught the study+canon reconstruction being wrong for 91/146.
    _held_te = set(np.unique(df.screen_id.to_numpy()[te]).tolist())
    if a.rung.startswith("2"):
        # `r` is local to fold_indices(); re-read the fold row here rather than reaching for it.
        _fr = folds[(folds.rung == a.rung) & (folds.fold == str(a.fold))]
        if len(_fr) and pd.notna(_fr.iloc[0].blocked):
            _row = _fr.iloc[0]
            _tbl = {int(x) for x in str(_row.blocked).split(";") if x and x != "nan"}
            _mine = set(np.where(BLOCK[int(_row.held)] > 0)[0].tolist()) - {int(_row.held)}
            assert _mine == _tbl, (f"BLOCK sibling set {sorted(_mine)} != fold table "
                                   f"{sorted(_tbl)} for held screen {_row.held}")
    for _h in _held_te:
        assert BLOCK[int(_h), int(_h)] > 0, f"BLOCK fails to bar screen {_h} from itself"

    if B6_BASE:
        ngb, nsb = sz["gene"], sz["screen"]
        Yb = np.zeros((ngb, nsb), np.float32); Ob = np.zeros((ngb, nsb), np.float32)
        sbb = df.iloc[tr]
        # published B6 uses baselines.zscore_by_screen: plain per-screen z of `unified_signed`,
        # computed here on TRAINING rows only so no held value enters a source screen's statistics.
        _mu = sbb.groupby("screen_id").unified_signed.transform("mean")
        _sd = sbb.groupby("screen_id").unified_signed.transform("std").clip(lower=1e-3)
        Yb[sbb.gene_id.to_numpy(), sbb.screen_id.to_numpy()] = np.nan_to_num(
            ((sbb.unified_signed - _mu) / _sd).to_numpy())
        Ob[sbb.gene_id.to_numpy(), sbb.screen_id.to_numpy()] = 1.0
        tgb, tsb = df.gene_id.to_numpy()[te], df.screen_id.to_numpy()[te]
        # ---- HARD LEAKAGE ASSERTIONS (rungs 2b / 3 / 4) ----------------------------------
        assert int(Ob[tgb, tsb].sum()) == 0, "B6 context contains held TARGET ENTRIES"
        held_scr = set(np.unique(tsb).tolist()) - set(np.unique(sbb.screen_id).tolist())
        for hs in held_scr:
            assert Ob[:, hs].sum() == 0, f"held screen {hs} visible to B6"
        if a.rung.startswith("3"):
            hstudy = set(scr.loc[scr.screen_id.isin(held_scr), "study"])
            for s_ in scr[scr.study.isin(hstudy)].screen_id:
                assert Ob[:, int(s_)].sum() == 0, f"barred study screen {s_} visible to B6"
        if a.rung.startswith("4"):
            hcan = set(scr.loc[scr.screen_id.isin(held_scr), "canon"])
            for s_ in scr[scr.canon.isin(hcan)].screen_id:
                assert Ob[:, int(s_)].sum() == 0, f"held readout screen {s_} visible to B6"
        # blocked set per target screen -- read off the SHARED mask, so b6, row attention and
        # retrieval are guaranteed to use one definition instead of three.
        blocked = {int(i): set(np.where(BLOCK[i] > 0)[0].tolist()) for i in range(nS)}
        YLRb = None
        if B6_LAMBDA > 0:
            obm = Ob > 0
            cmu = np.nan_to_num(np.where(obm, Yb, np.nan).mean(0, where=obm))
            X = np.where(obm, Yb, cmu[None, :])
            for _ in range(8):
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                Xr = (U[:, :32] * sv[:32]) @ Vt[:32]
                X = np.where(obm, Yb, Xr)
            YLRb = Xr.astype(np.float32)
        B6F = b6_base.build(df, scr, phf, Yb, Ob, blocked, lam=B6_LAMBDA, YLR=YLRb)
        b6_t = torch.tensor(B6F, dtype=torch.float32, device=DEV)
        tei = np.asarray(te)
        print(f"[b6] lambda={B6_LAMBDA} | eligible src screens {int((Ob.sum(0)>0).sum())} | "
              f"mean direct nbrs {B6F[tei,8].mean():.1f} | mean imputed {B6F[tei,9].mean():.1f} | "
              f"w-frac direct {B6F[tei,7].mean():.3f} | targets w/ >=1 direct "
              f"{(B6F[tei,8]>=1).mean():.3f}", flush=True)
    else:
        b6_t = None

    if RETRIEVAL:
        # Retrieval needs the same training-only Y/O context the row attention uses.
        ngr, nsr = sz["gene"], sz["screen"]
        Yr = np.zeros((ngr, nsr), np.float32); Or_ = np.zeros((ngr, nsr), np.float32)
        sb = df.iloc[tr].copy()
        if RET_VALUE == "plain_z":
            _mu = sb.groupby("screen_id").unified_signed.transform("mean")
            _sd = sb.groupby("screen_id").unified_signed.transform("std").clip(lower=1e-3)
            _rv = ((sb.unified_signed - _mu) / _sd).to_numpy(np.float32)
        elif RET_VALUE == "sig_rz":
            _rv = sb.sig_rz.to_numpy(np.float32)
        else:
            raise ValueError(f"FM_RET_VALUE must be plain_z or sig_rz, got {RET_VALUE!r}")
        Yr[sb.gene_id.to_numpy(), sb.screen_id.to_numpy()] = np.nan_to_num(_rv)
        Or_[sb.gene_id.to_numpy(), sb.screen_id.to_numpy()] = 1.0
        tg2 = df.gene_id.to_numpy()[te]; ts2 = df.screen_id.to_numpy()[te]
        assert int(Or_[tg2, ts2].sum()) == 0, "retrieval context contains TEST cells"
        model.set_context(Yr, Or_)
        # explicit relationship features between every screen pair
        F5 = ["study", "canon", "cell_grp", "imode", "compartment"]
        vals = [scr.sort_values("screen_id")[c].to_numpy() for c in F5]
        REL = np.stack([(v[:, None] == v[None, :]).astype(np.float32) for v in vals], 2)
        YLR = None
        if RET_LOWRANK:
            obsm = Or_ > 0
            colmu = np.nan_to_num(np.where(obsm, Yr, np.nan).mean(0, where=obsm))
            X = np.where(obsm, Yr, colmu[None, :])
            for _ in range(8):
                U, sv, Vt = np.linalg.svd(X, full_matrices=False)
                Xr = (U[:, :32] * sv[:32]) @ Vt[:32]
                X = np.where(obsm, Yr, Xr)
            YLR = Xr.astype(np.float32)
            assert int(np.isnan(YLR).sum()) == 0
        # B6's own key: one-hot psi_s + PubMedBERT text cosine, identical construction
        _nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        _cats = ["imode", "cell_grp", "airr3", "pressure", "compartment", "harv_bucket",
                 "category", "pmethod", "stat"]
        _s = scr.sort_values("screen_id")
        _oh = _nrm(pd.get_dummies(_s[_cats].astype(str), dummy_na=False).to_numpy(np.float32))
        _tx = _nrm(phf["text"][_s.pheno_id.to_numpy()])
        _V = _nrm(np.hstack([_oh, _tx]).astype(np.float32))
        COS = (_V @ _V.T).astype(np.float32)
        model.set_retrieval(REL, REL[:, :, 0], YLR, COS)
        if RET_WARM:
            print(f"[warm] selector={RET_SELECTOR_MODE}; value={RET_VALUE}; "
                  f"content_only={bool(RET_CONTENT_ONLY)} gene_cond={bool(RET_GENE_COND)}; "
                  f"B6 logits + tanh(gate)*qk, gate=0; pure_calib={bool(RET_CALIB)}", flush=True)
        # ---- required diagnostics ------------------------------------------------------------
        te_g3, te_s3 = tg2, ts2
        ndir = Or_[te_g3].sum(1) - Or_[te_g3, te_s3]
        screens_with_data = int((Or_.sum(0) > 0).sum())
        lost = 1.0 - (ndir.mean() / max(screens_with_data - 1, 1))
        print(f"[ret] targets with >=1 direct source: {(ndir >= 1).mean():.3f} | "
              f"mean direct source screens: {ndir.mean():.1f} of {screens_with_data} usable | "
              f"candidate screens lost to missing gene: {lost:.3f}", flush=True)

    if ATTN_ROW:
        # Value/mask matrices for row attention, built from TRAINING ROWS ONLY. Every leakage case
        # then falls out by construction: a held entry is O=0, a held column is all-zero, a barred
        # study is all-zero. Verified rather than assumed, immediately below.
        ng, ns = sz["gene"], sz["screen"]
        Yv = np.zeros((ng, ns), np.float32)
        Om = np.zeros((ng, ns), np.float32)
        sub = df.iloc[tr]
        gi = sub.gene_id.to_numpy(); si = sub.screen_id.to_numpy()
        Yv[gi, si] = np.nan_to_num(sub.sig_rz.to_numpy(), nan=0.0)
        Om[gi, si] = 1.0
        te_g = df.gene_id.to_numpy()[te]; te_s = df.screen_id.to_numpy()[te]
        leaked = int(Om[te_g, te_s].sum())
        assert leaked == 0, f"row-attention context contains {leaked} TEST cells"
        held_screens = set(np.unique(te_s).tolist()) - set(np.unique(si).tolist())
        for hs in held_screens:
            assert Om[:, hs].sum() == 0, f"held screen {hs} is visible to attention"
        print(f"[attn] context {int(Om.sum()):,} cells over {ng:,}x{ns}; "
              f"0 test cells; {len(held_screens)} fully-held screens masked", flush=True)
        model.set_context(Yv, Om)
    model.ablate = a.ablate if a.ablate in ("feat_only", "latent_only") else "full"
    model.pheno_drop = PHENO_DROP
    model.gene_feat_drop = GENE_FEAT_DROP
    if TRUNK_DROP >= 0:
        for mod in model.trunk:
            if isinstance(mod, nn.Dropout):
                mod.p = TRUNK_DROP
    model.gb_hit.weight.data = torch.tensor(gb, device=DEV).unsqueeze(1)
    # Four groups, not two. `study_resid`/`screen_resid` are zero-init CALIBRATION residuals whose
    # effect on the signed output is a per-screen affine -- rank-preserving, so they cannot influence
    # signed Spearman at all and must not be swept as part of the gene-bias hypothesis. Only
    # `gb_sig`/`gb_hit`, the per-gene SCREEN-INVARIANT biases, are what GB_DECAY is testing.
    gene_bias = [model.gb_sig.weight, model.gb_hit.weight]
    calib_resid = [model.study_resid.weight, model.screen_resid.weight]
    selector_names = {"log_tau", "ret_gate"}
    selector = [q for n, q in model.named_parameters()
                if q.requires_grad and (n in selector_names or n.startswith(("tq.", "tk.", "rel.")))]
    special = {id(q) for q in gene_bias + calib_resid + selector}
    other = [q for _, q in model.named_parameters() if q.requires_grad and id(q) not in special]
    groups = [
        {"params": other, "weight_decay": LATENT_DECAY, "lr": LR},
        {"params": [q for q in gene_bias if q.requires_grad], "weight_decay": GB_DECAY, "lr": LR},
        {"params": [q for q in calib_resid if q.requires_grad], "weight_decay": 0.0, "lr": LR},
        # The selector sees only ~146 screens.  It must not share the high learning rate used by
        # millions of row-level observations, or one noisy fold can immediately destroy B6.
        {"params": selector, "weight_decay": RET_DECAY, "lr": RET_LR},
    ]
    opt = torch.optim.Adam([g for g in groups if g["params"]])
    # T_max is deliberately independent of FM_EPOCHS.  The old ep20/ep40/ep120 jobs changed both
    # training horizon AND every learning rate on the path, so they were not checkpoint comparisons.
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(SCHED_TMAX, 1))

    # per-screen inverse-size weights, computed on TRAINING rows only
    cnt = df.iloc[tr].screen_id.value_counts().reindex(range(sz["screen"])).fillna(1.0)
    sw = torch.tensor((1.0 / cnt.to_numpy()), dtype=torch.float32, device=DEV)
    sw = sw / sw.mean()

    model._held = None
    assert len(np.intersect1d(va, tr)) == 0, "validation rows leaked into training"
    assert len(np.intersect1d(va, te)) == 0, "validation overlaps TEST"

    def _batch_loss(idx, train_mode):
        b = to_dev(df, idx, DEV)
        if knn_t is not None:
            b["knn"] = knn_t[idx]
        if b6_t is not None:
            b["b6"] = b6_t[idx]
        sh, hl = model(b)
        ho, so = hit_ok[idx], sig_ok[idx]
        L = torch.tensor(0.0, device=DEV)
        if ho.any() and W_HIT > 0:
            L = L + W_HIT * nn.functional.binary_cross_entropy_with_logits(
                hl[ho], y_hit[idx][ho], pos_weight=pos_w)
        if so.any():
            if SCREEN_BAL:
                per = nn.functional.smooth_l1_loss(sh[so], y_sig[idx][so], reduction="none")
                w = sw[b["screen"][so]]
                L = L + (per * w).sum() / w.sum().clamp(min=1e-8)
            else:
                L = L + nn.functional.smooth_l1_loss(sh[so], y_sig[idx][so])
            if W_RANK > 0:
                yr = (y_rank if RANK_TARGET == "rank" else y_sig)[idx][so]
                fn = (pairwise_rank_loss if RANK_LOSS == "pairwise" else within_screen_rank_loss)
                kw = {"eps": PAIR_EPS} if RANK_LOSS == "pairwise" else {}
                L = L + W_RANK * fn(sh[so], yr, b["screen"][so], **kw)
        return L

    run = None
    if WANDB:
        import wandb
        run = wandb.init(project=WB_PROJECT, entity=WB_ENTITY,
                         name=f"{a.rung}|{a.fold}|s{a.seed}|{a.ablate}{TAG}",
                         group=f"{a.rung}{TAG}", job_type=a.rung, reinit=True,
                         tags=[a.rung, a.ablate, TAG.lstrip('_') or 'base'],
                         config={k: v for k, v in os.environ.items() if k.startswith("FM_")}
                         | dict(rung=a.rung, fold=str(a.fold), seed=a.seed, ablate=a.ablate,
                                n_train=len(tr), n_val=len(va), n_test=len(te), epochs=EPOCHS))
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_rho": [],
            "lr": [], "selector_lr": [], "ret_gate": [], "ret_tau": []}
    safe = str(a.fold).replace(":", "_").replace("/", "_")
    best_state, best_score, best_epoch, stale = None, -np.inf, -1, 0
    trainable = [q for q in model.parameters() if q.requires_grad]

    def _validation_metrics(epoch):
        """Loss plus the actual selection metric, under the same zero-shot rule as outer test."""
        if not len(va):
            return float("nan"), float("nan")
        was_held = model._held
        model._held = held_pheno or None
        model.eval()
        total, n_total, preds, covered = 0.0, 0, [], []
        with torch.no_grad():
            for j in range(0, len(va), BATCH):
                idx = va[j:j + BATCH]
                lv = _batch_loss(idx, False)
                if not torch.isfinite(lv):
                    raise FloatingPointError(f"non-finite validation loss at epoch {epoch}")
                total += float(lv) * len(idx); n_total += len(idx)
                b = to_dev(df, idx, DEV)
                if knn_t is not None: b["knn"] = knn_t[idx]
                if b6_t is not None: b["b6"] = b6_t[idx]
                preds.append(model(b)[0].detach().cpu().numpy())
                if RETRIEVAL == "pure":
                    covered.append(model._last_ret_mask.detach().cpu().numpy().astype(bool))
        pred = np.concatenate(preds)
        if covered:
            pred[~np.concatenate(covered)] = np.nan
        vd = df.iloc[va]
        rhos = []
        for sid in np.unique(vd.screen_id.to_numpy()):
            m = vd.screen_id.to_numpy() == sid
            yv = vd.unified_signed.to_numpy()[m]
            pv = pred[m]
            ok = np.isfinite(yv) & np.isfinite(pv)
            if ok.sum() >= 20 and np.ptp(yv[ok]) > 0 and np.ptp(pv[ok]) > 0:
                rhos.append(float(spearmanr(yv[ok], pv[ok]).statistic))
        model._held = was_held
        model.train()
        return total / max(n_total, 1), float(np.mean(rhos)) if rhos else float("nan")

    # Epoch zero is the exact B6 warm start and is a legitimate candidate.  Omitting it meant
    # "early stopping" could choose no earlier than one destructive optimizer pass, so the learned
    # superset was not actually allowed to fall back to its baseline member.
    if len(va):
        vl0, vr0 = _validation_metrics(0)
        score0 = vr0 if np.isfinite(vr0) else (-vl0 if np.isfinite(vl0) else -np.inf)
        best_state, best_score, best_epoch = copy.deepcopy(model.state_dict()), score0, 0
        gate0 = float(torch.tanh(model.ret_gate).detach()) if hasattr(model, "ret_gate") else 0.0
        tau0 = float(torch.exp(model.log_tau).detach()) if hasattr(model, "log_tau") else float("nan")
        hist["epoch"].append(0); hist["train_loss"].append(float("nan"))
        hist["val_loss"].append(vl0); hist["val_rho"].append(vr0)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["selector_lr"].append(RET_LR if selector else float("nan"))
        hist["ret_gate"].append(gate0); hist["ret_tau"].append(tau0)
        print(f"[val] epoch 0 B6 warm start: loss={vl0:.5f}, screen-rho={vr0:.4f}", flush=True)

    for ep in range(EPOCHS):
        model.train()
        _ep_loss, _ep_n = 0.0, 0
        rs = np.random.RandomState(ep + a.seed * 999)
        if BLOCK_SAMPLE:
            sid = df.screen_id.to_numpy()[tr]
            order = rs.permutation(np.unique(sid))
            rank = {s_: i for i, s_ in enumerate(order)}
            key = np.array([rank[x] for x in sid], dtype=np.int64)
            tr = tr[np.lexsort((rs.rand(len(tr)), key))]
        else:
            rs.shuffle(tr)
        for i in range(0, len(tr), BATCH):
            idx = tr[i:i + BATCH]
            b = to_dev(df, idx, DEV)
            if knn_t is not None:
                b["knn"] = knn_t[idx]
            if b6_t is not None:
                b["b6"] = b6_t[idx]
            sh, hl = model(b)
            ho, so = hit_ok[idx], sig_ok[idx]
            loss = torch.tensor(0.0, device=DEV)
            if ho.any() and W_HIT > 0:
                loss = loss + W_HIT * nn.functional.binary_cross_entropy_with_logits(
                    hl[ho], y_hit[idx][ho], pos_weight=pos_w)
            if so.any():
                if SCREEN_BAL:
                    # TRAIN/EVAL WEIGHTING MISMATCH. Screen sizes span 102..19,559 genes (192x).
                    # A row-summed loss therefore lets the largest screen supply 192x the gradient
                    # of the smallest, while the METRIC averages screens equally: the bottom 50
                    # screens are 0.7% of training rows but 34% of the unweighted score. Weighting
                    # each row by 1/n_screen makes the objective match the thing being measured.
                    per = nn.functional.smooth_l1_loss(sh[so], y_sig[idx][so], reduction="none")
                    w = sw[b["screen"][so]]
                    loss = loss + (per * w).sum() / w.sum().clamp(min=1e-8)
                else:
                    loss = loss + nn.functional.smooth_l1_loss(sh[so], y_sig[idx][so])
                if W_RANK > 0:
                    yr = (y_rank if RANK_TARGET == "rank" else y_sig)[idx][so]
                    fn = (pairwise_rank_loss if RANK_LOSS == "pairwise"
                          else within_screen_rank_loss)
                    kw = {"eps": PAIR_EPS} if RANK_LOSS == "pairwise" else {}
                    loss = loss + W_RANK * fn(sh[so], yr, b["screen"][so], **kw)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {ep + 1}, batch {i // BATCH}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if GRAD_CLIP > 0:
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP, error_if_nonfinite=True)
            elif any(q.grad is not None and not torch.isfinite(q.grad).all() for q in trainable):
                raise FloatingPointError(f"non-finite gradient at epoch {ep + 1}, batch {i // BATCH}")
            opt.step()
            _ep_loss += float(loss.detach()) * len(idx); _ep_n += len(idx)
        sched.step()
        if any(not torch.isfinite(q).all() for q in trainable):
            raise FloatingPointError(f"non-finite parameter after epoch {ep + 1}")
        if WANDB or VAL_FRAC > 0 or SAVE_EPOCHS:
            tl = _ep_loss / max(_ep_n, 1)
            vl, vr = _validation_metrics(ep + 1)
            gate = float(torch.tanh(model.ret_gate).detach()) if hasattr(model, "ret_gate") else 0.0
            tau = float(torch.exp(model.log_tau).detach()) if hasattr(model, "log_tau") else float("nan")
            lrs = sched.get_last_lr()
            slr = lrs[-1] if selector else float("nan")
            hist["epoch"].append(ep + 1); hist["train_loss"].append(tl)
            hist["val_loss"].append(vl); hist["val_rho"].append(vr)
            hist["lr"].append(lrs[0]); hist["selector_lr"].append(slr)
            hist["ret_gate"].append(gate); hist["ret_tau"].append(tau)
            if run is not None:
                run.log({"train/loss": tl, "val/loss": vl, "val/screen_rho": vr,
                         "lr": lrs[0], "selector/lr": slr,
                         "selector/gate": gate, "selector/tau": tau}, step=ep + 1)

            # Pick checkpoints by the metric actually reported by the ladder.  Loss is only the
            # fallback for a pathological validation set with no scoreable screen.
            score = vr if np.isfinite(vr) else (-vl if np.isfinite(vl) else -np.inf)
            if len(va) and score > best_score + MIN_DELTA:
                best_state = copy.deepcopy(model.state_dict())
                best_score, best_epoch, stale = score, ep + 1, 0
            elif len(va):
                stale += 1

        if ep + 1 in SAVE_EPOCHS:
            CKPT.mkdir(exist_ok=True)
            torch.save({"state": model.state_dict(), "held_pheno": held_pheno,
                        "rung": a.rung, "fold": a.fold, "seed": a.seed, "epoch": ep + 1,
                        "scheduler_tmax": SCHED_TMAX},
                       CKPT / f"{a.rung}__{safe}__s{a.seed}__ep{ep + 1}.pt")
        if len(va) and EARLY_STOP and stale >= PATIENCE:
            print(f"[early-stop] epoch {ep + 1}; best validation screen-rho checkpoint "
                  f"was epoch {best_epoch} ({best_score:.4f})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[val] restored epoch {best_epoch} with validation screen-rho score "
              f"{best_score:.4f}", flush=True)

    model.eval()
    model._held = held_pheno or None
    with torch.no_grad():
        b = to_dev(df, te, DEV)
        if knn_t is not None:
            b["knn"] = knn_t[te]
        if b6_t is not None:
            b["b6"] = b6_t[te]
        model.ret_dump = bool(RET_DUMP)
        sh, hl = model(b)
        if not torch.isfinite(sh).all() or not torch.isfinite(hl).all():
            raise FloatingPointError(
                f"non-finite TEST prediction: signed={int((~torch.isfinite(sh)).sum())}, "
                f"hit={int((~torch.isfinite(hl)).sum())}; refusing to write a partial result")
        if RET_DUMP and getattr(model, "_last_ret_w", None) is not None:
            aw, el, od, s_t = model._last_ret_w
            dpath = HERE / "results" / "ret_dump"
            dpath.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dpath / f"{a.rung}__{safe}__s{a.seed}.npz",
                a=aw.cpu().numpy().astype(np.float32), elig=el.cpu().numpy().astype(np.float32),
                odir=od.cpu().numpy().astype(np.float32), s=s_t.cpu().numpy().astype(np.int32),
                cos=model.COS.cpu().numpy().astype(np.float32))
    d = df.iloc[te].copy()
    pred_sig = sh.cpu().numpy()
    if RETRIEVAL == "pure":
        # Match B6's declared coverage: a gene with no eligible measured source is undefined, not
        # a zero-effect prediction.  Scoring zeros here was the last source of the apparent
        # epoch-0/B6 mismatch (up to 0.024 rho on sparse folds).
        pred_sig = pred_sig.copy()
        pred_sig[~model._last_ret_mask.cpu().numpy().astype(bool)] = np.nan
    d["pred_sig"] = pred_sig
    d["pred_hit"] = torch.sigmoid(hl).cpu().numpy()
    # Score against `unified_signed`, the actual measurement, exactly as v1 did. `sig_rz` is the
    # TRAINING target only. Within a screen the two rank identically (per-screen
    # Spearman(unified_signed, sig_rz) = 1.0000), so this is for comparability, not for effect.
    d["sig_rz"] = d["unified_signed"]

    # pairwise accuracy: the fraction of gene pairs ordered correctly. Reported beside rho and
    # AUROC because it is the quantity the pairwise objective actually optimises.
    def pair_acc(dd, col, rng=np.random.RandomState(0)):
        v, q = dd[col].to_numpy(), dd["sig_rz"].to_numpy()
        ok = ~(np.isnan(v) | np.isnan(q))
        v, q = v[ok], q[ok]
        if len(v) < 20:
            return np.nan
        i = rng.randint(0, len(v), 20000); j = rng.randint(0, len(v), 20000)
        m = np.abs(q[i] - q[j]) > 1e-9
        if m.sum() < 20:
            return np.nan
        return float((np.sign(q[i][m] - q[j][m]) == np.sign(v[i][m] - v[j][m])).mean())

    rows = []
    sinfo = scr.set_index("screen_id")
    for hs, dd in d.groupby("screen_id"):
        info = sinfo.loc[hs]
        for ch, col in (("signed", "pred_sig"), ("hit", "pred_hit")):
            m = score_screen(dd, col)
            rows.append(dict(rung=a.rung, fold=a.fold, seed=a.seed, ablate=a.ablate,
                             channel=ch, fold_screen=int(hs), study=info.study,
                             readout=info.canon, organism=info.organism,
                             n_held_pheno=len(held_pheno), minutes=round((time.time() - t0) / 60, 1),
                             pair_acc=pair_acc(dd, col), **m))
    res = pd.DataFrame(rows)
    RES.mkdir(parents=True, exist_ok=True)
    res["tag"] = TAG
    res.to_csv(RES / f"{a.rung}__{safe}__s{a.seed}__{a.ablate}{TAG}.csv", index=False)

    if ATTN_DUMP and ATTN_ROW and hasattr(model, "_last_attn"):
        ad = HERE / "results" / "attn"
        ad.mkdir(parents=True, exist_ok=True)
        A = model._last_attn.cpu().numpy()
        np.savez_compressed(ad / f"{a.rung}__{safe}__s{a.seed}__{a.ablate}{TAG}.npz",
                            attn=A, gene_id=d.gene_id.to_numpy()[:len(A)],
                            screen_id=d.screen_id.to_numpy()[:len(A)])
        print(f"[attn] dumped {A.shape} attention map", flush=True)

    PRED.mkdir(parents=True, exist_ok=True)
    # ---- loss curves: one PNG per run, plus the raw series as CSV --------------------------
    if hist["epoch"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sub = LOSS_DIR / (TAG.lstrip("_") or "base") / a.rung
        sub.mkdir(parents=True, exist_ok=True)
        stem = f"{safe}__s{a.seed}__{a.ablate}"
        pd.DataFrame(hist).to_csv(sub / f"{stem}.csv", index=False)
        fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=150)
        ax.plot(hist["epoch"], hist["train_loss"], lw=1.4, label="train")
        if np.isfinite(hist["val_loss"]).any():
            ax.plot(hist["epoch"], hist["val_loss"], lw=1.4, label=f"val ({VAL_FRAC:.0%} held out)")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss")
        ax.set_title(f"{a.rung} | {a.fold} | s{a.seed} {TAG.lstrip('_')}", fontsize=8)
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(sub / f"{stem}.png"); plt.close(fig)
        print(f"[curve] {sub / (stem + '.png')}", flush=True)
        if run is not None:
            import wandb
            run.log({"loss_curve": wandb.Image(str(sub / f"{stem}.png"))})

    d[["screen_id", "gene_id", "unified_signed", "hit", "pred_sig", "pred_hit"]].to_parquet(
        PRED / f"{a.rung}__{safe}__s{a.seed}__{a.ablate}{TAG}.parquet", index=False)
    print(res[["fold_screen", "channel", "n_scored", "rho", "auroc"]].to_string(index=False))

    if a.save_ckpt:
        CKPT.mkdir(exist_ok=True)
        torch.save({"state": model.state_dict(), "held_pheno": held_pheno,
                    "rung": a.rung, "fold": a.fold, "seed": a.seed},
                   CKPT / f"{a.rung}__{safe}__s{a.seed}.pt")
    if run is not None:
        _sg = res[res.channel == "signed"].rho.mean() if len(res) else float("nan")
        _ht = res[res.channel == "hit"].auroc.mean() if len(res) else float("nan")
        run.summary.update({"test/signed_rho": float(_sg), "test/hit_auroc": float(_ht),
                            "final/train_loss": hist["train_loss"][-1] if hist["epoch"] else None,
                            "final/val_loss": hist["val_loss"][-1] if hist["epoch"] else None,
                            "best/epoch": best_epoch if best_epoch >= 0 else None,
                            "best/val_screen_rho": best_score if best_epoch >= 0 else None})
        run.finish()
    print(f"[fm2] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
