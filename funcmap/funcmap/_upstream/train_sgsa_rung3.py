"""Rung-3 (leave-one-study-out) camera-ready runner, sharing the rung-1 implementation.

The finalized rung-3 result (0.1962 at K=200) came from ``train_functional_latent_attention.py``,
which persists only per-screen summaries and has no hit channel.  The camera-ready table needs
per-row predictions, a hit channel, and baselines scored on identical rows, so this runner mirrors
``train_sgsa_rung1.py`` and reuses its functions wherever the rung boundary allows.

What differs from rung 1, and only this:

* the held unit is a whole study, so ``block_matrix(scr, "3_study_out")`` bars every screen of the
  target's study rather than only self-retrieval;
* anchors are K genes revealed from the held screen, swept over K, rather than the screen's own
  observed ~80%;
* inner selection holds complete studies out of the outer training pool, not entries.

``meta_sgsa`` at K=0 is the fixed-metadata estimator and is asserted identical across K=0 for every
arm, which is the containment control.  A separate check reproduces the finalized ``corr_sgsa``
numbers so this runner is verified against the already-published result rather than replacing it
silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sgsa_hit_head as HH
import train_sgsa_rung1 as R1
from anchor_rerouting import AnchorScreenRerouter
from functional_latent_attention import FunctionalLatentResidualAttention
from train_anchor_hybrid import (_episode, _screen_rows, _seed_from,
                                 _support_standardize)
from train_axis_attention import screen_coordinates
from train_funcmap2 import load, split

HERE = Path(__file__).resolve().parent
# FM_DATA_DIR selects an alternate data build (e.g. data_b6); default unchanged.
DATA = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
RESULTS = HERE / "results" / "sgsa_rung3_folds"
AUDIT = HERE / "results" / "sgsa_rung3_audit"
PREDS = HERE / "results" / "sgsa_rung3_preds"
DEV = R1.DEV

RUNG = os.environ.get("R3_RUNG", "3_study_out")   # also supports 2b_screen_out_blocked
KS = tuple(int(x) for x in os.environ.get("R3_KS", "0,10,50,200,1000").split(","))
BETAS = tuple(float(x) for x in os.environ.get("R3_BETAS", "0,0.25,0.5,1,2,4,8").split(","))
MIN_QUERY = int(os.environ.get("R3_MIN_QUERY", 20))
STEPS = int(os.environ.get("R3_STEPS", 1200))
EVAL_EVERY = int(os.environ.get("R3_EVAL_EVERY", 100))
QUERY_MAX = int(os.environ.get("R3_QUERY_MAX", 1_000_000))
TAG = os.environ.get("R3_TAG", "").strip()
# Donor-softmax temperature. 0.10 is the published default; 0.20 was selected on inner-validation
# folds only (results/hparam_sweep2), never on outer test.
TAU = float(os.environ.get("R3_TAU", "0.10"))
ARMS = ("gene_mean", "meta_sgsa", "corr_sgsa", "resattn_sgsa")
# Optional fifth arm: TabFM in-context aggregation of the SAME donor evidence
# (`tabfm_arm.py`). Off by default, so with R3_TABFM unset this module is
# bit-identical to the camera-ready run. Set R3_TAG as well, or the tagged
# outputs will collide with the camera-ready ones.
TABFM = os.environ.get("R3_TABFM", "0") == "1"
if TABFM:
    import tabfm_arm
    ARMS = ARMS + ("tabfm_sgsa",)
# Optional KumoTabular arm on the same donor table (`kumo_arm.py`). Same gating as TabFM:
# off by default, set R3_TAG with it.
KUMO = os.environ.get("R3_KUMO", "0") == "1"
if KUMO:
    import kumo_arm
    ARMS = ARMS + kumo_arm.ARMS


def _sha(rows) -> str:
    return hashlib.sha256(np.sort(np.asarray(rows, dtype="<i8")).tobytes()).hexdigest()


def inner_studies(scr, fit_rows, fold, seed):
    """Hold complete studies out of the outer training pool for inner selection."""
    screen_study = scr.set_index("screen_id").study.astype(str).to_dict()
    studies = sorted({screen_study[s] for s in fit_rows})
    rng = np.random.RandomState(_seed_from(fold, seed, "reroute-inner-study"))
    n_val = max(3, int(round(0.15 * len(studies))))
    val = set(rng.choice(studies, n_val, replace=False))
    train = {s: r for s, r in fit_rows.items() if screen_study[s] not in val}
    held = {s: r for s, r in fit_rows.items() if screen_study[s] in val}
    return train, held


def select_beta_k(rerouter, df, rows_by_screen, fold, seed, k):
    """Study-equal inner beta selection at one K, with the smallest-within-one-SE rule."""
    study = df.groupby("screen_id").study_id.first().to_dict()
    per = {b: {} for b in BETAS}
    for s, rows in sorted(rows_by_screen.items()):
        ep = _episode(rows, k, np.random.RandomState(_seed_from(fold, seed, f"r3v|{s}|{k}")),
                      QUERY_MAX)
        if ep is None:
            continue
        a, q = ep
        truth = df.sig_rz.to_numpy(np.float32)[q]
        for b in BETAS:
            p, cov, _, _, _ = R1._retrieve(rerouter, df, s, a, q, b)
            per[b][s] = R1.screen_rho(truth, np.where(cov, p, np.nan))
    scores, by_study = {}, {}
    for b in BETAS:
        t = pd.DataFrame([(study[s], v) for s, v in per[b].items() if np.isfinite(v)],
                         columns=["study", "rho"])
        by_study[b] = t.groupby("study").rho.mean() if len(t) else pd.Series(dtype=float)
        scores[b] = float(by_study[b].mean()) if len(by_study[b]) else np.nan
    ok = [b for b in BETAS if np.isfinite(scores[b])]
    if not ok:
        return 0.0, {}
    best = max(ok, key=lambda b: scores[b])
    se = 0.0
    for b in ok:
        j = by_study[best].index.intersection(by_study[b].index)
        if len(j) > 1:
            d = (by_study[best][j] - by_study[b][j]).to_numpy()
            se = max(se, float(np.std(d, ddof=1) / np.sqrt(len(d))))
    return float(min(b for b in ok if scores[b] >= scores[best] - se)), \
        {str(b): scores[b] for b in BETAS}


def train_residual_r3(model, rerouter, df, train_by_screen, val_by_screen, betas,
                      fold, seed, steps):
    """Train the gated residual correction on K-sized episodes drawn from training screens.

    Episodes mirror evaluation: a training screen supplies K anchors and the rest are queries, with
    K drawn from the positive evaluation grid so the gate sees the anchor regimes it is scored in.
    Validation is study-equal rho over inner-held studies at the largest feasible K, and step 0
    (exact ``corr_sgsa``) is eligible, so an unhelpful correction falls back rather than being
    forced.
    """
    import copy

    from train_axis_attention import pairwise_order_loss

    if steps <= 0:
        return 0, []
    train_ks = [k for k in KS if k > 0]
    rng = np.random.RandomState(_seed_from(fold, seed, "r3-res-rows"))
    screens = np.asarray(sorted(train_by_screen))
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    study = df.groupby("screen_id").study_id.first().to_dict()

    def validate():
        rows = []
        with torch.no_grad():
            for s, r in sorted(val_by_screen.items()):
                k = max((x for x in train_ks if len(r) >= x + MIN_QUERY), default=None)
                if k is None:
                    continue
                ep = _episode(r, k, np.random.RandomState(
                    _seed_from(fold, seed, f"r3rv|{s}|{k}")), QUERY_MAX)
                if ep is None:
                    continue
                anc, q = ep
                base, cov, _, _, _ = R1._retrieve(rerouter, df, s, anc, q, betas[k])
                base = np.where(cov, base, np.nan)
                pred = R1._apply_residual(model, rerouter, df, s, anc, q, base, betas[k],
                                          _seed_from(fold, seed, f"r3rvs|{s}"))
                rows.append((study[s], R1.screen_rho(df.sig_rz.to_numpy(np.float32)[q],
                                                     np.where(cov, pred, np.nan))))
        t = pd.DataFrame(rows, columns=["study", "rho"]).dropna()
        return float(t.groupby("study").rho.mean().mean()) if len(t) else np.nan

    best = copy.deepcopy(model.state_dict())
    best_step, best_score, history = 0, -np.inf, []
    score = validate()
    history.append({"step": 0, "val_rho": score})
    if np.isfinite(score):
        best_score = score
    model.train()
    genes = df.gene_id.to_numpy(np.int64)
    raw = df.unified_signed.to_numpy(np.float32)
    for step in range(1, int(steps) + 1):
        s = int(screens[rng.randint(len(screens))])
        r = train_by_screen[s]
        feasible = [k for k in train_ks if len(r) >= k + MIN_QUERY]
        if not feasible:
            continue
        k = int(rng.choice(feasible))
        ep = _episode(r, k, rng, R1.ANCHOR_MAX * 2)
        if ep is None:
            continue
        anc, q = ep
        base, cov, _, _, _ = R1._retrieve(rerouter, df, s, anc, q, betas[k])
        if not cov.any():
            continue
        a_z, q_z = R1._support_standardize(raw, anc, q)
        anchor_base = R1._retrieve(rerouter, df, s, anc, anc, betas[k])[0]
        resid = torch.as_tensor(a_z, dtype=torch.float32, device=DEV) - torch.as_tensor(
            anchor_base, dtype=torch.float32, device=DEV)
        pred = model(torch.as_tensor(genes[q], dtype=torch.long, device=DEV),
                     torch.as_tensor(genes[anc], dtype=torch.long, device=DEV), resid,
                     torch.as_tensor(np.where(cov, base, np.nan), dtype=torch.float32,
                                     device=DEV), 0)
        target = torch.as_tensor(q_z, dtype=torch.float32, device=DEV)
        keep = torch.isfinite(pred) & torch.isfinite(target)
        if int(keep.sum()) < MIN_QUERY:
            continue
        loss = pairwise_order_loss(pred[keep], target[keep]) + 0.25 * \
            torch.nn.functional.smooth_l1_loss(pred[keep], target[keep])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite residual loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % EVAL_EVERY == 0 or step == steps:
            score = validate()
            history.append({"step": step, "train_loss": float(loss.detach()),
                            "val_rho": score})
            if np.isfinite(score) and score > best_score + 1e-6:
                best_score, best_step, best = score, step, copy.deepcopy(model.state_dict())
            model.train()
    model.load_state_dict(best)
    model.eval()
    return best_step, history


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rung", default=None, help="3_study_out (default) or 2b_screen_out_blocked")
    a = ap.parse_args()
    global RUNG, RESULTS, AUDIT, PREDS
    if a.rung: RUNG = a.rung
    tagd = "sgsa_rung2" if RUNG.startswith("2") else "sgsa_rung3"
    RESULTS = HERE / "results" / f"{tagd}_folds"
    AUDIT = HERE / "results" / f"{tagd}_audit"
    PREDS = HERE / "results" / f"{tagd}_preds"
    t0 = time.time()
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    df, sz, _, external, phf, _, scr, feat_mask = load()
    if KUMO:
        kumo_arm.GENE_FEAT = (external, feat_mask)
    folds = pd.read_csv(DATA / "folds.csv")
    outer_fit, test, _ = split(df, scr, folds, RUNG, a.fold, a.seed)
    n_gene, n_screen = sz["gene"], sz["screen"]
    fit_by = _screen_rows(df, outer_fit)
    test_by = _screen_rows(df, test)
    meta_train, meta_val = inner_studies(scr, fit_by, a.fold, a.seed)
    inner_fit = np.sort(np.concatenate(list(meta_train.values())))

    # Rung-3 contexts block the held study by construction; assert it rather than trust it.
    inner_model, inner_obs, inner_hit, inner_hit_obs = R1.build_context(
        df, sz, scr, phf, external, feat_mask, inner_fit,
        _seed_from(a.fold, a.seed, "r3-ctx-in"))
    outer_model, outer_obs, hit_mat, hit_obs = R1.build_context(
        df, sz, scr, phf, external, feat_mask, outer_fit,
        _seed_from(a.fold, a.seed, "r3-ctx-out"))
    if outer_obs[:, list(test_by)].any():
        raise AssertionError("a held-study screen is present in the outer source context")
    if inner_obs[:, list(meta_val)].any():
        raise AssertionError("an inner-held study is present in the inner source context")
    inner_route = AnchorScreenRerouter(inner_model, tau=TAU)
    outer_route = AnchorScreenRerouter(outer_model, tau=TAU)

    # Beta is selected per K, because the anchor evidence available differs by an order of
    # magnitude between K=10 and K=1000.
    betas, beta_scores = {}, {}
    for k in KS:
        if k == 0:
            betas[k], beta_scores[k] = 0.0, {}
            continue
        betas[k], beta_scores[k] = select_beta_k(inner_route, df, meta_val, a.fold, a.seed, k)
    print(f"[select] betas={betas}", flush=True)

    base_all = np.full(len(df), np.nan, np.float32)
    for s, rows in sorted(fit_by.items()):
        p, cov, _, _, _ = R1._retrieve(outer_route, df, s, rows[:0], rows, 0.0)
        base_all[rows] = np.where(cov, p, np.nan)
    factor, factor_mask, factor_audit = R1.residual_factor(
        df, outer_fit, np.nan_to_num(base_all), n_gene, n_screen,
        _seed_from(a.fold, a.seed, "r3-factor"))
    resattn = FunctionalLatentResidualAttention(
        external, feat_mask, factor, factor_mask, screen_coordinates(scr, phf),
        n_k=1, use_gene_latent=True, use_screen_latent=False).to(DEV)
    res_step, res_history = train_residual_r3(
        resattn, outer_route, df, meta_train, meta_val, betas, a.fold, a.seed, STEPS)
    print(f"[select] residual step={res_step}", flush=True)

    gm = pd.Series(df.sig_rz.to_numpy(np.float32)[outer_fit]).groupby(
        df.gene_id.to_numpy(np.int64)[outer_fit]).mean().reindex(
        np.arange(n_gene)).to_numpy(np.float32)
    g_all = df.gene_id.to_numpy(np.int64)
    study_of = scr.set_index("screen_id").study.astype(str).to_dict()
    _ss = scr.sort_values("screen_id")
    canon_arr = _ss.canon.astype(str).to_numpy()
    cat_arr = _ss.category.astype(str).to_numpy()
    raw_all = df.unified_signed.to_numpy(np.float32)

    rows_out, support_audit = [], []
    pred_rows = {k: [] for k in ("row", "screen", "k", "arm", "signed", "hit_logit",
                                 "p_retrieved")}
    for s, rows in sorted(test_by.items()):
        for k in KS:
            ep = _episode(rows, k, np.random.RandomState(
                _seed_from(a.fold, a.seed, f"r3o|{s}|{k}")), QUERY_MAX)
            if ep is None:
                continue
            anchors, query = ep
            support_audit.append({"screen": int(s), "k": int(k), "n_anchor": int(len(anchors)),
                                  "n_query": int(len(query)), "anchor_sha256": _sha(anchors),
                                  "query_sha256": _sha(query)})
            truth = df.sig_rz.to_numpy(np.float32)[query]
            hit_truth = df.hit.to_numpy(np.float32)[query]
            preds = {"gene_mean": gm[g_all[query]]}
            for name, b in (("meta_sgsa", 0.0), ("corr_sgsa", betas[k])):
                p, cov, w, _, _ = R1._retrieve(outer_route, df, s, anchors, query, b)
                preds[name] = np.where(cov, p, np.nan)
                if name == "corr_sgsa":
                    weight, covered = w, cov
            if k == 0:
                preds["resattn_sgsa"] = preds["corr_sgsa"]
            else:
                preds["resattn_sgsa"] = np.where(covered, R1._apply_residual(
                    resattn, outer_route, df, s, anchors, query, preds["corr_sgsa"],
                    betas[k], _seed_from(a.fold, a.seed, f"r3sub|{s}|{k}")), np.nan)
            if TABFM:
                # K=0 has no anchors, so there is no context to learn in; fall back
                # to the zero-shot prior exactly, as resattn_sgsa does.
                if k == 0:
                    preds["tabfm_sgsa"] = preds["meta_sgsa"]
                else:
                    a_z, _ = _support_standardize(raw_all, anchors, query)
                    preds["tabfm_sgsa"] = tabfm_arm.predict(
                        outer_route, df, s, anchors, query, a_z, canon_arr, cat_arr,
                        _seed_from(a.fold, a.seed, f"r3tab|{s}|{k}"))
            hit_over = {}
            if KUMO:
                # K=0: no anchors, no context -- fall back to the zero-shot prior exactly.
                if k == 0:
                    for name in kumo_arm.ARMS:
                        preds[name] = preds["meta_sgsa"]
                else:
                    a_z, _ = _support_standardize(raw_all, anchors, query)
                    _ko = kumo_arm.predict(
                        outer_route, df, s, anchors, query, a_z, canon_arr, cat_arr,
                        _seed_from(a.fold, a.seed, f"r3kumo|{s}|{k}"), beta=betas[k])
                    hit_over = _ko.pop("_hit", {})
                    preds.update(_ko)
            p_ret = HH.retrieved_hit_probability(weight, hit_mat[g_all[query]],
                                                 hit_obs[g_all[query]])
            for name in ARMS:
                thr = HH.screen_threshold(preds[name], np.full(len(query), s))
                X, _ = HH.design_matrix(p_ret, preds[name], thr)
                logit = HH.predict(X, np.array([0.0, 1.0, 0.0]))
                if name in hit_over:      # arm supplies its own hit score (kumo_arm A5)
                    logit = hit_over[name]
                pred_rows["row"].append(query.astype(np.int64))
                pred_rows["screen"].append(np.full(len(query), s, np.int32))
                pred_rows["k"].append(np.full(len(query), k, np.int16))
                pred_rows["arm"].append(np.full(len(query), ARMS.index(name), np.int8))
                pred_rows["signed"].append(np.asarray(preds[name], np.float32))
                pred_rows["hit_logit"].append(np.asarray(logit, np.float32))
                pred_rows["p_retrieved"].append(np.asarray(p_ret, np.float32))
                rows_out.append(dict(
                    rung=RUNG, fold=a.fold, seed=a.seed, fold_screen=int(s),
                    study=study_of[int(s)], k=int(k), model=name, n_query=len(query),
                    coverage=float(np.isfinite(preds[name]).mean()),
                    rho=R1.screen_rho(truth, preds[name]),
                    **{f"hit_{m}": v for m, v in R1.hit_metrics(hit_truth, logit).items()}))
    if not rows_out:
        raise AssertionError("no scored rows produced")

    out = pd.DataFrame(rows_out)
    # Containment control: at K=0 no anchor exists, so corr_sgsa must equal meta_sgsa exactly.
    z = out[out.k == 0].pivot_table(index="fold_screen", columns="model", values="rho")
    if "corr_sgsa" in z and "meta_sgsa" in z:
        bad = (z.corr_sgsa - z.meta_sgsa).abs().max()
        if np.isfinite(bad) and bad > 1e-9:
            raise AssertionError(f"K=0 identity violated by {bad:.2e}")

    safe = a.fold.replace(":", "_").replace("/", "_")
    stem = f"{RUNG}__{safe}__s{a.seed}" + (f"__{TAG}" if TAG else "")
    for p in (RESULTS, AUDIT, PREDS):
        p.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / f"{stem}.csv", index=False)
    flat = {k: np.concatenate(v) for k, v in pred_rows.items() if v}
    flat["arm_names"] = np.asarray(list(ARMS), dtype="U32")
    np.savez_compressed(PREDS / f"{stem}.npz", **flat)
    audit = {
        "rung": RUNG, "fold": a.fold, "seed": a.seed, "ks": list(KS), "arms": list(ARMS),
        "held_study_in_context": False, "inner_held_study_in_inner_context": False,
        "k0_identity_checked": True,
        "outer_fit_sha256": _sha(outer_fit), "test_sha256": _sha(test),
        "inner_fit_sha256": _sha(inner_fit),
        "tau": TAU, "selected_betas": {str(k): v for k, v in betas.items()},
        "beta_scores": {str(k): v for k, v in beta_scores.items()},
        "factor": factor_audit, "support_splits": support_audit,
        "residual_step": res_step, "residual_history": res_history,
        "n_test_screens": len(test_by), "minutes": (time.time() - t0) / 60.0,
    }
    (AUDIT / f"{stem}.json").write_text(json.dumps(R1._jsonable(audit), indent=2))
    print(out.groupby(["k", "model"]).rho.mean().unstack().round(4).to_string())
    print(f"[done] {stem}; {audit['minutes']:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
