"""The baseline ladder, scored on exactly the held entries the model will be scored on.

Two rules that come from real bugs in the v1 analysis and are enforced here rather than remembered:

  SAME GENE SET.  A baseline is only defined where its inputs cover the gene. Scoring the model on
                  all genes and the baseline on the covered subset is not a comparison -- v1's
                  persistence baseline existed for 6% of genes. Every method is scored on the
                  intersection, and the intersection size is recorded per fold.
  Z-SCORE FIRST.  `unified_signed` differs in scale by 21x across screens, so a raw row-mean over
                  sibling screens encodes WHICH LIBRARY covered the gene, not its effect. That alone
                  manufactured v1's +0.430 persistence baseline. Every cross-screen average is over
                  per-screen z-scores.

Which kNN applies is a property of the rung, not a choice. Rungs 2 and 4 hold out a whole column, so
there are no labels in it and correlation similarity is undefined; only metadata/text retrieval (B6)
is admissible there. The FuncMap-minus-B6 gap is what the learned readout tower is worth.

  python baselines.py --rung 2b_screen_out_blocked [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DATA = HERE / "data3"
OUT_DIR = HERE / "results"
TAU_GRID = [0.02, 0.05, 0.1, 0.2, 0.5]      # kNN temperature, tuned on TRAIN folds only
TOPK, NDCG_K = 20, 100


# --------------------------------------------------------------------------- metrics
def ndcg_at_k(y: np.ndarray, s: np.ndarray, k: int = NDCG_K) -> float:
    if len(y) < 2 or np.all(np.isnan(s)):
        return np.nan
    order = np.argsort(-s)
    gains = y[order][:k]
    disc = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    ideal = np.sort(y)[::-1][:k]
    idcg = float((ideal * disc[:len(ideal)]).sum())
    return float((gains * disc).sum() / idcg) if idcg > 0 else np.nan


def score_screen(d: pd.DataFrame, pred: str) -> dict:
    """Within-screen metrics for one prediction column. NaN where undefined, never silently 0."""
    out = {}
    ok = d[pred].notna()
    ds = d[ok & d.sig_rz.notna()]
    out["n_scored"] = int(ok.sum())
    out["rho"] = (float(spearmanr(ds.sig_rz, ds[pred]).statistic)
                  if len(ds) >= 20 and ds[pred].nunique() > 1 else np.nan)
    dh = d[ok & d.hit.notna()]
    y = dh.hit.to_numpy()
    if len(dh) >= 20 and len(np.unique(y)) == 2 and y.sum() >= 3:
        s = dh[pred].to_numpy()
        out["auroc"] = float(roc_auc_score(y, s))
        base = float(y.mean())
        top = y[np.argsort(-s)][:TOPK]
        out["prec20"] = float(top.mean())
        out["prec20_enrich"] = float(top.mean() / base) if base > 0 else np.nan
        out["ndcg100"] = ndcg_at_k(y, s)
    else:
        out.update(auroc=np.nan, prec20=np.nan, prec20_enrich=np.nan, ndcg100=np.nan)
    return out


# --------------------------------------------------------------------------- helpers
def zscore_by_screen(df: pd.DataFrame) -> pd.Series:
    mu = df.groupby("screen_id").unified_signed.transform("mean")
    sd = df.groupby("screen_id").unified_signed.transform("std").clip(lower=1e-3)
    return (df.unified_signed - mu) / sd


def screen_meta_vectors(scr: pd.DataFrame, pf: dict) -> tuple[np.ndarray, list[int]]:
    """Screen embedding for B6: one-hot of the psi_s categoricals + the readout's PubMedBERT text.

    This is the ONLY similarity available when a whole column is held out -- no labels exist in it,
    so correlation similarity does not exist either.
    """
    cats = ["imode", "cell_grp", "airr3", "pressure", "compartment", "harv_bucket", "category",
            "pmethod", "stat"]
    oh = pd.get_dummies(scr[cats].astype(str), dummy_na=False).to_numpy(np.float32)
    txt = pf["text"][scr.pheno_id.to_numpy()]
    txt = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-9)
    oh = oh / (np.linalg.norm(oh, axis=1, keepdims=True) + 1e-9)
    V = np.hstack([oh, txt]).astype(np.float32)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    return V, list(scr.screen_id)


def softmax_weights(sim: np.ndarray, tau: float) -> np.ndarray:
    w = np.exp((sim - sim.max()) / tau)
    return w / (w.sum() + 1e-9)


# --------------------------------------------------------------------------- the ladder
def run_fold(obs, scr, gfeat, ess, V, vidx, held_screens, blocked, rung, tau) -> pd.DataFrame:
    """Predict the held screens' entries with every baseline admissible for this rung."""
    held_screens = set(held_screens)
    train = obs[~obs.screen_id.isin(held_screens | set(blocked))]
    test = obs[obs.screen_id.isin(held_screens)].copy()
    if test.empty or train.empty:
        return pd.DataFrame(), pd.DataFrame()

    tr = train.assign(z=zscore_by_screen(train))
    held_studies = set(scr.loc[scr.screen_id.isin(held_screens), "study"])
    held_canons = set(scr.loc[scr.screen_id.isin(held_screens), "canon"])
    sinfo = scr.set_index("screen_id")

    # B0 naive gene mean -- raw, same-study siblings included. The version the corrections replaced.
    test["B0_gene_mean_raw"] = test.gene_id.map(train.groupby("gene_id").unified_signed.mean())

    # B1 gene mean -- per-screen z-scored AND strictly cross-study
    xs = tr[~tr.screen_id.map(sinfo.study).isin(held_studies)]
    test["B1_gene_mean_z"] = test.gene_id.map(xs.groupby("gene_id").z.mean())

    # B2 readout consensus -- same canonical readout, other studies only
    cons = xs[xs.screen_id.map(sinfo.canon).isin(held_canons)]
    test["B2_readout_consensus"] = (test.gene_id.map(cons.groupby("gene_id").z.mean())
                                    if len(cons) else np.nan)

    # B3 two-way additive: gene effect + screen offset, on z (the screen term is constant within a
    # held screen, so within-screen ranking reduces to the gene term -- reported for completeness)
    test["B3_two_way"] = test.gene_id.map(tr.groupby("gene_id").z.mean())

    # B6 kNN over screen metadata/text
    pos = {s: i for i, s in enumerate(vidx)}
    tr_screens = [s for s in tr.screen_id.unique() if s in pos]
    if tr_screens:
        wide = tr[tr.screen_id.isin(tr_screens)].pivot_table(index="gene_id", columns="screen_id",
                                                             values="z")
        for hs in held_screens:
            if hs not in pos:
                continue
            sim = V[[pos[s] for s in wide.columns]] @ V[pos[hs]]
            w = softmax_weights(sim, tau)
            pred = pd.Series(np.nansum(np.nan_to_num(wide.to_numpy()) * w, axis=1)
                             / np.maximum(((~np.isnan(wide.to_numpy())) * w).sum(1), 1e-9),
                             index=wide.index)
            m = test.screen_id == hs
            test.loc[m, "B6_knn_meta"] = test.loc[m, "gene_id"].map(pred)

    # B7 kNN over external gene features -- needs labels IN the held column, so imputation only
    if rung.startswith("1_") and gfeat is not None:
        pass  # handled by the imputation driver, which holds entries rather than columns

    # B8 essentiality / expression prior
    test["B8_prior"] = test.gene_id.map(ess)

    methods = [c for c in test.columns if c.startswith("B")]
    rows = []
    for hs, d in test.groupby("screen_id"):
        info = sinfo.loc[hs]
        # SAME GENE SET: the intersection over the methods that are APPLICABLE to this fold. A
        # method that is undefined here (B2 has no consensus for a single-study readout, and 21 of
        # 31 readouts are single-study) must not empty the intersection for the others -- that would
        # silently drop the whole fold, which is the reporting failure this design exists to avoid.
        applicable = [m for m in methods if d[m].notna().any()]
        common = d[applicable].notna().all(axis=1) if applicable else pd.Series(False, index=d.index)
        for m in methods:
            for gs, dd in (("all", d), ("common", d[common])):
                if gs == "common" and common.sum() < 20:
                    continue
                rows.append(dict(rung=rung, fold_screen=int(hs), method=m, gene_set=gs,
                                 study=info.study, readout=info.canon, organism=info.organism,
                                 n_common=int(common.sum()), n_applicable=len(applicable),
                                 applicable=int(m in applicable), **score_screen(dd, m)))
    return pd.DataFrame(rows), test[["screen_id", "gene_id", "unified_signed", "hit"] + methods]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--save-preds", action="store_true",
                    help="persist per-cell baseline predictions so they can be re-scored on the "
                         "same train-defined gene set as the model (otherwise the model/baseline "
                         "comparison cannot be made on a matched gene set at all)")
    a = ap.parse_args()

    obs = pd.read_csv(DATA / "obs.csv",
                      usecols=["screen_id", "gene_id", "unified_signed", "sig_rz", "hit"])
    scr = pd.read_csv(DATA / "screens.csv")
    folds = pd.read_csv(DATA / "folds.csv")
    pf = dict(np.load(DATA / "pheno_feats.npz", allow_pickle=True))
    gf = pd.read_csv(DATA / "gene_feats_esm2.csv")
    sizes = json.loads((DATA / "maps.json").read_text())["sizes"]

    # essentiality prior: a gene's mean z across TRAINING screens is circular, so B8 uses the
    # external annotation columns already in the gene feature table (expression / degree), never
    # anything derived from the screens being predicted.
    prior_cols = [c for c in gf.columns if c.startswith("base_expr") or c.startswith("deg_")]
    ess_vec = gf[prior_cols].mean(axis=1).to_numpy(np.float32) if prior_cols else np.zeros(len(gf))
    ess = pd.Series(ess_vec, index=range(len(gf)))

    V, vidx = screen_meta_vectors(scr, pf)
    f = folds[folds.rung == a.rung]
    if a.limit:
        f = f.head(a.limit)
    print(f"[baselines] rung={a.rung}  {len(f)} folds")

    out = []
    for i, r in enumerate(f.itertuples(), 1):
        if a.rung.startswith("2"):
            held = [int(r.held)]
            blocked = [int(x) for x in str(r.blocked).split(";") if x and x != "nan"]
        elif a.rung.startswith("3"):
            held = scr.loc[scr.study == r.held, "screen_id"].tolist()
            blocked = []
        elif a.rung.startswith("4"):
            held = scr.loc[scr.canon == r.held, "screen_id"].tolist()
            blocked = []
        else:
            continue
        res_i, pred_i = run_fold(obs, scr, gf, ess, V, vidx, held, blocked, a.rung, a.tau)
        out.append(res_i)
        if a.save_preds and len(pred_i):
            pd_dir = OUT_DIR / "preds_base"
            pd_dir.mkdir(parents=True, exist_ok=True)
            safe = str(r.fold).replace(":", "_").replace("/", "_")
            pred_i.to_parquet(pd_dir / f"{a.rung}__{safe}.parquet", index=False)
        if i % 20 == 0 or i == len(f):
            print(f"  {i}/{len(f)} folds", flush=True)

    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    OUT_DIR.mkdir(exist_ok=True)
    p = OUT_DIR / f"baselines_{a.rung}.csv"
    res.to_csv(p, index=False)
    print(f"\n[write] {p}  ({len(res):,} rows)")
    if len(res):
        piv = (res[res.gene_set == "common"].groupby("method")
               .agg(screens=("fold_screen", "nunique"), rho=("rho", "mean"),
                    auroc=("auroc", "mean")).round(3))
        print(piv.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
