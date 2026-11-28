"""KumoTabular arm for the SGSA ladder -- in-context tabular prediction of signed effect.

A drop-in sibling of `tabfm_arm.py`: the feature table is built by
`tabfm_arm._cols` itself, so the information boundary is identical to the TabFM
arm and therefore to `corr_sgsa` (training-only donor values `Y`, observation
mask `O`, the rung's `BLOCK`, the `screen_x` metadata cosine, and the revealed
anchors). Only the in-context learner differs: NVIDIA's KumoTabular from
`structured-data-models` (repos/structured-data-models, imported via
PYTHONPATH; runs on the cd4func torch 2.6 despite the declared >=2.7).

Settings follow NVIDIA's own TabArena adapter (`benchmark/tabular/model.py`):
16 estimators, float16 autocast on CUDA, default recipe; the regression output
is 999 quantiles and the point prediction is their mean.

Used by `train_sgsa_rung1.py` (R1_KUMO=1) and `train_sgsa_rung3.py` (R3_KUMO=1,
rungs 3_study_out and 2b_screen_out_blocked).
"""
from __future__ import annotations

import os

import numpy as np
import torch

import tabfm_arm

SIZE = os.environ.get("KUMO_SIZE", "large")
N_ESTIMATORS = int(os.environ.get("KUMO_N_EST", 16))
MAX_CONTEXT = int(os.environ.get("KUMO_MAX_CONTEXT", 8192))
QUERY_CHUNK = int(os.environ.get("KUMO_QUERY_CHUNK", 4096))
_MODEL = {}


def _disable_unsupported_triton() -> None:
    """Route RMSNorm to sdm's own PyTorch fallback when Triton is too old.

    cd4func pins torch 2.6 / triton 3.2 (glibc 2.17 ceiling); sdm's fused RMSNorm kernel uses
    `tl.gather` (triton >= 3.3), which imports fine but fails at JIT compile on GPU. sdm already
    falls back to plain PyTorch when its Triton kernel is unavailable, so select that path.
    """
    import importlib
    import triton.language as tl
    # `sdm._kernels` rebinds the name `rmsnorm_cast` to the function, so fetch the module itself.
    rc = importlib.import_module("sdm._kernels.rmsnorm_cast")
    if not hasattr(tl, "gather") and rc._triton_rmsnorm_cast is not None:
        rc._triton_rmsnorm_cast = None
        print("[kumo] triton lacks tl.gather -> sdm PyTorch RMSNorm fallback", flush=True)


def load_model(device: str):
    """Process-wide cached regression model."""
    if "m" not in _MODEL:
        import sdm
        if device.startswith("cuda"):
            _disable_unsupported_triton()
        _MODEL["m"] = sdm.models.KumoTabular(task="regression", size=SIZE, device=device)
    return _MODEL["m"]


def _table(X, names, device):
    import pandas as pd
    import sdm
    d = pd.DataFrame(X, columns=names)
    return sdm.TableTensor.from_pandas(d, stypes={c: "numerical" for c in names}, device=device)


# v2 arms (checklist A1-A3) are gated so the original `kumo` tag stays reproducible.
V2 = os.environ.get("KUMO_V2", "0") == "1"
ARMS = ("kumo_sgsa", "ridge_tab") + (
    ("kumo_full", "kumo_full_res", "ridge_full", "ridge_full_res") if V2 else ())
# v3 arms (checklist A3 on the original table, A4 gene features, A5 distribution hit score).
V3 = os.environ.get("KUMO_V3", "0") == "1"
if V3:
    ARMS = ARMS + ("kumo_res", "ridge_res", "kumo_res_gene", "ridge_res_gene", "kumo_res_dist")
# v4 (checklist B7 onward): only the arms named here are computed -- the reference best
# configuration (`kumo_rg`: original table + gene PCs + residual on the corr_sgsa prior) next to
# each new variant, every Kumo arm with an A5 `_dist` hit-score twin and a ridge control.
V4 = os.environ.get("KUMO_V4", "0") == "1"
if V4:
    ARMS = ("kumo_rg", "kumo_rg_dist", "ridge_rg", "kumo_b7", "kumo_b7_dist", "ridge_b7")
# checklist C9/C8: fine-tuned arms from kumo_ft.py (one checkpoint per held rung-3 study),
# scored next to the v4 reference; B7 is not recomputed in that run.
FT = os.environ.get("KUMO_FT", "0") == "1"
if V4 and FT:
    _ftm = [m for m in os.environ.get("KUMO_FT_MODES", "c9,c8").split(",") if m]
    ARMS = ("kumo_rg", "kumo_rg_dist", "ridge_rg") + tuple(
        a for m in _ftm for a in (f"kumo_{m}", f"kumo_{m}_dist"))
_RG = {}
N_GENE_PC = int(os.environ.get("KUMO_GENE_PC", 32))
GENE_FEAT = None      # (F, mask) set by the runner: the same gene features resattn_sgsa uses
_GENE_PC = {}
CONC_TAUS = (0.05, 0.10, 0.25)
CONC_TOPKS = (3, 5, 10, 25)


def _ridge(Xa, ya, Xq):
    """Control: RidgeCV on the identical table and anchors.

    Separates "KumoTabular" from "any per-screen supervised fit on this table": rung 1 gives
    thousands of anchors per screen, where a fitted donor combination can beat SGSA's single
    selected beta regardless of the learner. NaN -> anchor column mean; columns standardised on
    anchors only; alpha by efficient leave-one-out (GCV).
    """
    from sklearn.linear_model import RidgeCV
    mu = np.nanmean(Xa, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    A = np.where(np.isfinite(Xa), Xa, mu)
    Q = np.where(np.isfinite(Xq), Xq, mu)
    sd = A.std(0)
    keep = sd > 1e-8
    if not keep.any():
        return np.full(len(Xq), float(np.mean(ya)), np.float32)
    center = A[:, keep].mean(0)
    A = (A[:, keep] - center) / sd[keep]
    Q = (Q[:, keep] - center) / sd[keep]
    r = RidgeCV(alphas=np.logspace(-3, 4, 15)).fit(A, ya)
    return r.predict(Q).astype(np.float32)


def _wmean(Yg, Mg, w):
    wd = Mg * w[None, :]
    den = wd.sum(1)
    return np.where(den > 0, (wd * Yg).sum(1) / np.maximum(den, 1e-9), np.nan)


def _cols_v2(Y, O, sim, conc, has, genes, meta_cols, meta_names):
    """A1 + A2 table for `genes`.

    A1: the gene's value in EVERY donor that has training data (`has`), NaN where unmeasured,
        in fixed screen order -- donors with no data (the held study's own screens) are dropped.
    A2: data-ranked summaries from the anchor concordance (shrunk Pearson per donor), next to
        the metadata-ranked summaries already in `meta_cols` (tabfm_arm._cols minus raw/obs).
    """
    Yg, Mg = Y[genes][:, has], O[genes][:, has].astype(np.float32)
    c = conc[has]
    names = list(meta_names)
    extra = []
    for t in CONC_TAUS:                                   # concordance-softmax means
        extra.append(_wmean(Yg, Mg, np.exp((c - c.max()) / t))); names.append(f"conc_tau{t}")
    order = np.argsort(-c)
    for k in CONC_TOPKS:                                  # top-k donors by data agreement
        idx = order[:k]
        den = Mg[:, idx].sum(1)
        extra.append(np.where(den > 0, (Mg[:, idx] * Yg[:, idx]).sum(1) / np.maximum(den, 1e-9), np.nan))
        extra.append(den)
        names += [f"conctop{k}_mean", f"conctop{k}_n"]
    den = (Mg * np.abs(c)[None, :]).sum(1)                # signed: anti-correlated donors count, flipped
    extra.append(np.where(den > 0, (Mg * c[None, :] * Yg).sum(1) / np.maximum(den, 1e-9), np.nan))
    names.append("conc_signed")
    raw = np.where(Mg > 0, Yg, np.nan)
    names += [f"d{j}" for j in np.where(has)[0]]
    return np.column_stack([meta_cols] + [np.asarray(e, np.float32) for e in extra] + [raw]).astype(np.float32), names


def _kumo(Xa, ya, Xq, names, dev, seed, keep_raw=False, offset=None):
    """Fit KumoTabular on (Xa, ya), return mean-of-quantiles for Xq (+ first 20 raw quantile rows).

    With `offset` (per-query prior added back to a residual fit), also return E|offset + q| over
    the 999 predictive quantiles -- the distribution-based hit score (checklist A5).
    """
    import pandas as pd
    import sdm
    model = load_model(dev)
    yc = sdm.TableTensor.from_pandas(pd.DataFrame({"y": np.asarray(ya, np.float32)}),
                                     stypes={"y": "numerical"}, device=dev)
    gen = torch.Generator(dev).manual_seed(int(seed) % (2 ** 63 - 1))
    out, q_raw, absm = [], None, []
    try:
        with torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
            model.fit(x=_table(Xa, names, dev), y=yc, num_estimators=N_ESTIMATORS, generator=gen)
            for i in range(0, len(Xq), QUERY_CHUNK):
                q = model.predict(_table(Xq[i:i + QUERY_CHUNK], names, dev))
                if i == 0 and keep_raw:
                    q_raw = q.numerical.float()[:20].cpu().numpy()   # first 20 queries, 999 quantiles
                out.append(q.numerical.float().mean(-1).cpu().numpy().astype(np.float32))
                if offset is not None:
                    off = torch.as_tensor(offset[i:i + QUERY_CHUNK], dtype=torch.float32,
                                          device=q.numerical.device)
                    absm.append((q.numerical.float() + off[:, None]).abs().mean(-1)
                                .cpu().numpy().astype(np.float32))
    finally:
        model.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    mean = np.concatenate(out) if out else np.zeros(0, np.float32)
    if offset is not None:
        return mean, q_raw, (np.concatenate(absm) if absm else np.zeros(0, np.float32))
    return mean, q_raw


def _gene_pcs():
    """Gene-feature PCs (A4): PCA of the standardized FEAT rows that have features; NaN otherwise.

    Unsupervised on gene features only (no screen data), computed once per process.
    """
    if "pc" not in _GENE_PC:
        F, mask = GENE_FEAT
        F = np.asarray(F, np.float64); have = np.asarray(mask) > 0
        Fc = F[have] - F[have].mean(0)
        _, _, vt = np.linalg.svd(Fc, full_matrices=False)
        pc = np.full((len(F), N_GENE_PC), np.nan, np.float32)
        pc[have] = (Fc @ vt[:N_GENE_PC].T).astype(np.float32)
        _GENE_PC["pc"] = pc
    return _GENE_PC["pc"]


def predict(rerouter, df, screen, anchors, query, anchor_z, canon, category, seed, beta=None):
    """Per-arm predictions for `query`, every arm fit on the same `anchors`.

    `kumo_sgsa` / `ridge_tab`: the original TabFM-feature table (unchanged).
    With KUMO_V2=1 also `kumo_full` / `ridge_full` (A1+A2 table) and `*_full_res` (A3: fit
    `y - prior`, add the prior back; prior = the corr_sgsa formula at the harness-selected `beta`).
    NaN wherever `corr_sgsa` would be uncovered, so every arm enters the common mask equally.
    """
    if V4:
        return _predict_v4(rerouter, df, screen, anchors, query, anchor_z, canon, category, seed, beta)
    nan = {a: np.full(len(query), np.nan, np.float32) for a in ARMS}
    m = rerouter.model
    s = int(screen)
    elig = (~m.BLOCK[s]).detach().cpu().numpy().astype(bool)
    if not elig.any():
        return nan

    Y = m.Y.detach().cpu().numpy()[:, elig].astype(np.float32)
    O = m.O.detach().cpu().numpy()[:, elig].astype(bool)
    Y = np.where(O, Y, 0.0).astype(np.float32)
    x = m.screen_x.detach().cpu().numpy()
    sim = (x[s] @ x[elig].T).astype(np.float32)

    genes = df.gene_id.to_numpy(np.int64)
    ag, qg = genes[anchors], genes[query]

    conc, _ = rerouter.donor_concordance(
        s, torch.as_tensor(ag, dtype=torch.long, device=m.Y.device),
        torch.as_tensor(np.asarray(anchor_z, np.float32), dtype=torch.float32,
                        device=m.Y.device))
    conc = conc.detach().cpu().numpy()[elig].astype(np.float32)

    canon_eq = (canon[elig] == canon[s])
    cat_eq = (category[elig] == category[s])

    Xa, names = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, ag)
    Xq, _ = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, qg)

    ya = np.asarray(anchor_z, np.float64)
    ok = np.isfinite(ya)
    if ok.sum() < 8 or np.unique(ya[ok]).size < 3:      # too little context to fit
        return nan
    Xa, ya, ag_ok = Xa[ok], ya[ok], ag[ok]

    sel = None
    if len(ya) > MAX_CONTEXT:
        sel = np.random.RandomState(seed).choice(len(ya), MAX_CONTEXT, replace=False)
        Xa, ya, ag_ok = Xa[sel], ya[sel], ag_ok[sel]

    dev = str(m.Y.device)
    dump = bool(os.environ.get("KUMO_DUMP"))
    pred, q_raw = _kumo(Xa, ya, Xq, names, dev, seed, keep_raw=dump)
    covered = O[qg].any(1)
    ridge = _ridge(Xa, ya, Xq)
    res = {"kumo_sgsa": pred, "ridge_tab": ridge}

    if V2:
        has = O.any(0)                                    # donors with any training data
        keep = [i for i, n in enumerate(names) if not (n.startswith("raw") or n.startswith("obs"))]
        mnames = [names[i] for i in keep]
        Xa2, names2 = _cols_v2(Y, O, sim, conc, has, ag_ok, Xa[:, keep], mnames)
        Xq2, _ = _cols_v2(Y, O, sim, conc, has, qg, Xq[:, keep], mnames)
        b = 0.0 if beta is None else float(beta)
        w = np.exp((sim / rerouter.tau + b * conc) - (sim / rerouter.tau + b * conc).max())
        pa = np.nan_to_num(_wmean(Y[ag_ok], O[ag_ok].astype(np.float32), w))
        pq = np.nan_to_num(_wmean(Y[qg], O[qg].astype(np.float32), w))
        s2 = int(seed) ^ 0x5EED
        res["kumo_full"], _ = _kumo(Xa2, ya, Xq2, names2, dev, s2)
        res["ridge_full"] = _ridge(Xa2, ya, Xq2)
        r_k, _ = _kumo(Xa2, ya - pa, Xq2, names2, dev, s2 + 1)
        res["kumo_full_res"] = pq + r_k
        res["ridge_full_res"] = pq + _ridge(Xa2, ya - pa, Xq2)
        res["_prior_q"] = pq                              # dump-only diagnostic, popped below

    if V3:
        b = 0.0 if beta is None else float(beta)
        logit = sim / rerouter.tau + b * conc
        w = np.exp(logit - logit.max())                   # == corr_sgsa donor weights (verified)
        pa = np.nan_to_num(_wmean(Y[ag_ok], O[ag_ok].astype(np.float32), w))
        pq = np.nan_to_num(_wmean(Y[qg], O[qg].astype(np.float32), w))
        s3 = int(seed) ^ 0x3EED
        r_k, _, absm = _kumo(Xa, ya - pa, Xq, names, dev, s3, offset=pq)
        res["kumo_res"] = pq + r_k
        res["ridge_res"] = pq + _ridge(Xa, ya - pa, Xq)
        pc = _gene_pcs()
        gnames = [f"gpc{i}" for i in range(pc.shape[1])]
        Xag, Xqg = np.hstack([Xa, pc[ag_ok]]), np.hstack([Xq, pc[qg]])
        r_g, _ = _kumo(Xag, ya - pa, Xqg, names + gnames, dev, s3 + 1)
        res["kumo_res_gene"] = pq + r_g
        res["ridge_res_gene"] = pq + _ridge(Xag, ya - pa, Xqg)
        res["kumo_res_dist"] = res["kumo_res"]
        res["_hit"] = {"kumo_res_dist": absm}            # A5: hit score from the distribution

    if dump:   # off by default: save the exact table for inspection
        from pathlib import Path
        d = Path(os.environ["KUMO_DUMP"]); d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"screen{s}_n{len(ya)}.npz", names=np.asarray(names), Xa=Xa, ya=ya,
                            Xq=Xq, anchor_gene=ag_ok, query_gene=qg,
                            query_truth=df.sig_rz.to_numpy(np.float32)[query],
                            kumo=pred, ridge=ridge, covered=covered, q_raw=q_raw,
                            sim=sim, conc=conc, canon_eq=canon_eq, cat_eq=cat_eq,
                            donor_ids=np.where(elig)[0], prior_q=res.get("_prior_q", np.zeros(0)))
    res.pop("_prior_q", None)
    hit = res.pop("_hit", None)
    out = {a: np.where(covered, np.asarray(v, np.float32), np.nan).astype(np.float32)
           for a, v in res.items()}
    if hit is not None:
        out["_hit"] = {a: np.where(covered, np.asarray(v, np.float32), np.nan).astype(np.float32)
                       for a, v in hit.items()}
    return out


def _screen_stat():
    """Per-screen reported statistic type (screens.csv `stat`), indexed by screen_id."""
    if "stat" not in _RG:
        import pandas as pd
        from pathlib import Path
        data = Path(os.environ.get("FM_DATA_DIR", Path(__file__).resolve().parent / "data3"))
        scr = pd.read_csv(data / "screens.csv").sort_values("screen_id")
        _RG["stat"] = scr["stat"].astype(str).to_numpy()
    return _RG["stat"]


def _rank_gauss(Yfull, Ofull):
    """B7: per-screen rank-Gaussian of the TRAINING-ONLY donor matrix (cached per matrix)."""
    key = (id(Yfull), Yfull.shape)
    if _RG.get("key") != key:
        from scipy.special import ndtri
        from scipy.stats import rankdata
        Yr = np.zeros_like(Yfull, dtype=np.float32)
        for j in range(Yfull.shape[1]):
            o = Ofull[:, j]
            n = int(o.sum())
            if n:
                Yr[o, j] = ndtri((rankdata(Yfull[o, j]) - 0.5) / n).astype(np.float32)
        _RG["key"], _RG["Yr"] = key, Yr
    return _RG["Yr"]


def _stat_cols(Y, O, sim, stat_elig, stat_target, genes):
    """B7: metadata-weighted donor means within each statistic type, plus same-stat-as-target."""
    Yg, Mg = Y[genes], O[genes].astype(np.float32)
    w = np.exp((sim - sim.max()) / 0.10)
    cols, names = [], []
    for c in ("other", "ttest", "zscore", "mageck_rra", "mageck_mle", "__same__"):
        sel = (stat_elig == stat_target) if c == "__same__" else (stat_elig == c)
        if sel.any():
            cols.append(_wmean(Yg[:, sel], Mg[:, sel], w[sel])); cols.append(Mg[:, sel].sum(1))
        else:
            cols.append(np.full(len(genes), np.nan, np.float32)); cols.append(np.zeros(len(genes), np.float32))
        names += [f"stat_{c}_mean", f"stat_{c}_n"]
    return np.column_stack(cols).astype(np.float32), names


def _predict_v4(rerouter, df, screen, anchors, query, anchor_z, canon, category, seed, beta):
    nan = {a: np.full(len(query), np.nan, np.float32) for a in ARMS}
    m = rerouter.model
    s = int(screen)
    elig = (~m.BLOCK[s]).detach().cpu().numpy().astype(bool)
    if not elig.any():
        return nan
    Yfull = m.Y.detach().cpu().numpy()
    Ofull = m.O.detach().cpu().numpy().astype(bool)
    Y = np.where(Ofull[:, elig], Yfull[:, elig], 0.0).astype(np.float32)
    O = Ofull[:, elig]
    x = m.screen_x.detach().cpu().numpy()
    sim = (x[s] @ x[elig].T).astype(np.float32)
    genes = df.gene_id.to_numpy(np.int64)
    ag, qg = genes[anchors], genes[query]
    conc, _ = rerouter.donor_concordance(
        s, torch.as_tensor(ag, dtype=torch.long, device=m.Y.device),
        torch.as_tensor(np.asarray(anchor_z, np.float32), dtype=torch.float32, device=m.Y.device))
    conc = conc.detach().cpu().numpy()[elig].astype(np.float32)
    canon_eq, cat_eq = (canon[elig] == canon[s]), (category[elig] == category[s])

    ya = np.asarray(anchor_z, np.float64)
    ok = np.isfinite(ya)
    if ok.sum() < 8 or np.unique(ya[ok]).size < 3:
        return nan
    ya, ag_ok = ya[ok], ag[ok]
    if len(ya) > MAX_CONTEXT:
        sel = np.random.RandomState(seed).choice(len(ya), MAX_CONTEXT, replace=False)
        ya, ag_ok = ya[sel], ag_ok[sel]

    b = 0.0 if beta is None else float(beta)
    logit = sim / rerouter.tau + b * conc
    w = np.exp(logit - logit.max())                       # == corr_sgsa donor weights (verified)
    pa = np.nan_to_num(_wmean(Y[ag_ok], O[ag_ok].astype(np.float32), w))
    pq = np.nan_to_num(_wmean(Y[qg], O[qg].astype(np.float32), w))
    pc = _gene_pcs()
    gnames = [f"gpc{i}" for i in range(pc.shape[1])]
    dev = str(m.Y.device)
    s3 = int(seed) ^ 0x3EED
    res, hit = {}, {}

    # reference: original-scale table + gene PCs, residual target (== v3 kumo_res_gene)
    Xa, names = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, ag_ok)
    Xq, _ = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, qg)
    Xa, Xq, nm = np.hstack([Xa, pc[ag_ok]]), np.hstack([Xq, pc[qg]]), names + gnames
    r, _, absm = _kumo(Xa, ya - pa, Xq, nm, dev, s3 + 1, offset=pq)
    res["kumo_rg"] = res["kumo_rg_dist"] = pq + r
    hit["kumo_rg_dist"] = absm
    res["ridge_rg"] = pq + _ridge(Xa, ya - pa, Xq)

    if FT:   # C9/C8 fine-tuned arms, same table, checkpoint of the screen's held study
        import kumo_ft
        r_ft, h_ft = kumo_ft.predict_arms(rerouter, df, s, anchors, query, anchor_z, canon, category,
                                          seed, b, kumo_ft.study_of_screen(s))
        res.update(r_ft)
        hit.update(h_ft)

    if "kumo_b7" in ARMS:   # B7: rank-Gaussian donors + statistic-type features
        Yr_full = _rank_gauss(Yfull, Ofull)
        Yr = np.where(O, Yr_full[:, elig], 0.0).astype(np.float32)
        stat = _screen_stat()
        Xa7, n7 = tabfm_arm._cols(Yr, O, sim, conc, canon_eq, cat_eq, ag_ok)
        Xq7, _ = tabfm_arm._cols(Yr, O, sim, conc, canon_eq, cat_eq, qg)
        Sa, sn = _stat_cols(Yr, O, sim, stat[elig], stat[s], ag_ok)
        Sq, _ = _stat_cols(Yr, O, sim, stat[elig], stat[s], qg)
        Xa7, Xq7 = np.hstack([Xa7, Sa, pc[ag_ok]]), np.hstack([Xq7, Sq, pc[qg]])
        nm7 = n7 + sn + gnames
        # Everything on the harmonized scale: prior from the rank-Gaussian donors, and the
        # anchors' labels rank-Gaussian too, so `y - prior` is not a mixed-scale target.
        from scipy.special import ndtri
        from scipy.stats import rankdata
        ya7 = ndtri((rankdata(ya) - 0.5) / len(ya))
        pa7 = np.nan_to_num(_wmean(Yr[ag_ok], O[ag_ok].astype(np.float32), w))
        pq7 = np.nan_to_num(_wmean(Yr[qg], O[qg].astype(np.float32), w))
        r7, _, absm7 = _kumo(Xa7, ya7 - pa7, Xq7, nm7, dev, s3 + 7, offset=pq7)
        res["kumo_b7"] = res["kumo_b7_dist"] = pq7 + r7
        hit["kumo_b7_dist"] = absm7
        res["ridge_b7"] = pq7 + _ridge(Xa7, ya7 - pa7, Xq7)

    covered = O[qg].any(1)
    out = {a: np.where(covered, np.asarray(v, np.float32), np.nan).astype(np.float32)
           for a, v in res.items() if a in ARMS}
    out["_hit"] = {a: np.where(covered, np.asarray(v, np.float32), np.nan).astype(np.float32)
                   for a, v in hit.items() if a in ARMS}
    return out
