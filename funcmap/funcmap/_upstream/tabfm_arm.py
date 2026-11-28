"""TabFM arm for the SGSA ladder — in-context tabular prediction of signed effect.

The arm answers a query cell (g, s) exactly like the rest of the stack: from the
SAME gene's measured values in other screens. What differs is the aggregator.
`corr_sgsa` combines donors with a fixed rule — softmax(cos(screen_x)/tau +
beta * shrunk_corr), one selected scalar. This arm hands the same evidence to a
pretrained tabular foundation model as a table and lets in-context learning do
the combining.

INFORMATION BOUNDARY. Every feature is computed from the rerouter's own tensors
-- `model.Y` (training-only donor values), `model.O` (observation mask),
`model.BLOCK` (the rung's blocking rule) and `model.screen_x` (the exact eigen-
factor of the B6 metadata cosine) -- and from the revealed anchors. The arm can
therefore see neither more nor less than `corr_sgsa`, by construction rather
than by convention. Anchor values pass through `_support_standardize` upstream,
so the query set's mean and variance never reach the table.

WHY THE FEATURES LOOK LIKE THIS. In a per-target-screen table (one row per gene)
the target screen's own metadata is CONSTANT down every row, so feeding
`screen_x[s]` as 127 columns cannot change within-screen ranking at all.
Phenotype metadata can only act by deciding which DONORS to trust, so it enters
as donor-weighting features: the metadata prior at five sharpnesses, the
concordance reroute over a beta grid, similarity-stratified means, and hard
readout/category strata.

A probe on 16 screens (`repos/tabfm-env/funcmap_probe/FINDINGS.md`) found the
gain concentrates where the metadata prior is weak -- Spearman(prior strength,
gain) = -0.485 -- so this is expected to behave as a complement to the retrieval
arms rather than as a uniform improvement over them.
"""
from __future__ import annotations

import os

import numpy as np
import torch

TAUS = tuple(float(x) for x in os.environ.get("TABFM_TAUS", "0.05,0.10,0.25,0.50,1.0").split(","))
BETAS = tuple(float(x) for x in os.environ.get("TABFM_BETAS", "0,1,4,8").split(","))
TOPKS = tuple(int(x) for x in os.environ.get("TABFM_TOPKS", "3,5,10,25,50").split(","))
TOPM_RAW = int(os.environ.get("TABFM_TOPM", 24))
N_ESTIMATORS = int(os.environ.get("TABFM_N_EST", 32))
MAX_CONTEXT = int(os.environ.get("TABFM_MAX_CONTEXT", 4096))
# TabFM forwards context+query as ONE in-context sequence, so peak attention is
# quadratic in (n_context + n_query). A genome-wide screen has ~19k query rows
# and OOMs an L40S outright. `cache_context=True` (PyTorch-only prefill/decode)
# encodes the context once and streams queries against the cached K/V, and
# chunking bounds what is resident per call. Both are exact, not approximations.
QUERY_CHUNK = int(os.environ.get("TABFM_QUERY_CHUNK", 2048))
_MODEL = {}


def load_model(device: str):
  """Process-wide cached regression model (TabFM's own loader also caches)."""
  if "m" not in _MODEL:
    from tabfm import tabfm_v1_0_0_pytorch as v1
    _MODEL["m"] = v1.load(model_type="regression", device=device)
  return _MODEL["m"]


def _cols(Y, O, sim, conc, canon_eq, cat_eq, genes):
  """Donor-combination features for `genes`. Y/O restricted to eligible donors."""
  Yg = Y[genes]                                     # (n, n_elig) float32, NaN-free
  Mg = O[genes].astype(np.float32)
  cols, names = [], []

  def wmean(w):
    wd = Mg * w[None, :]
    den = wd.sum(1)
    return np.where(den > 0, (wd * Yg).sum(1) / np.maximum(den, 1e-9), np.nan), den

  for tau in TAUS:                                  # the metadata prior, 5 sharpnesses
    p, _ = wmean(np.exp((sim - sim.max()) / tau))
    cols.append(p); names.append(f"b6_tau{tau}")
  b6 = cols[1] if len(TAUS) > 1 else cols[0]

  for beta in BETAS:                                # the corr_sgsa channel
    logit = sim / 0.10 + beta * conc
    p, _ = wmean(np.exp(logit - logit.max()))
    cols.append(p); names.append(f"corr_b{beta}")

  order = np.argsort(-sim)
  for k in TOPKS:
    idx = order[:k]
    den = Mg[:, idx].sum(1)
    cols.append(np.where(den > 0, (Mg[:, idx] * Yg[:, idx]).sum(1) / np.maximum(den, 1e-9), np.nan))
    cols.append(den)
    names += [f"top{k}_mean", f"top{k}_n"]

  for nm, sel in (("canon", canon_eq), ("cat", cat_eq)):
    if sel.any():
      den = Mg[:, sel].sum(1)
      cols.append(np.where(den > 0,
                           (Mg[:, sel] * Yg[:, sel]).sum(1) / np.maximum(den, 1e-9), np.nan))
      cols.append(den)
    else:
      cols.append(np.full(len(genes), np.nan, np.float32))
      cols.append(np.zeros(len(genes), np.float32))
    names += [f"{nm}_mean", f"{nm}_n"]

  w = np.exp((sim - sim.max()) / 0.10)
  wd = Mg * w[None, :]
  den = wd.sum(1)
  cols.append(Mg.sum(1)); names.append("n_nbr")
  cols.append(np.where(Mg.any(1), np.max(np.where(Mg > 0, sim[None, :], -9.0), 1), np.nan))
  names.append("max_sim")
  cols.append(np.where(den > 0, (wd * sim[None, :]).sum(1) / np.maximum(den, 1e-9), np.nan))
  names.append("mean_sim")
  cols.append(np.where(den > 0,
                       (wd * (Yg - np.nan_to_num(b6)[:, None]) ** 2).sum(1)
                       / np.maximum(den, 1e-9), np.nan))
  names.append("wvar")
  cols.append(np.where(Mg.sum(1) > 0,
                       (Mg * Yg).sum(1) / np.maximum(Mg.sum(1), 1e-9), np.nan))
  names.append("gene_mean")

  for r, j in enumerate(order[:TOPM_RAW]):          # raw evidence, most similar donors first
    cols.append(np.where(Mg[:, j] > 0, Yg[:, j], np.nan)); names.append(f"raw{r}")
    cols.append(Mg[:, j]); names.append(f"obs{r}")

  return np.column_stack([np.asarray(c, np.float32) for c in cols]), names


def predict(rerouter, df, screen, anchors, query, anchor_z, canon, category, seed):
  """Signed prediction for `query` from a TabFM fit on `anchors`.

  Returns NaN wherever `corr_sgsa` would be uncovered, so the arm enters the
  common mask on the same footing as the other retrieval arms.
  """
  import pandas as pd
  from tabfm import TabFMRegressor

  m = rerouter.model
  s = int(screen)
  elig = (~m.BLOCK[s]).detach().cpu().numpy().astype(bool)
  if not elig.any():
    return np.full(len(query), np.nan, np.float32)

  Y = m.Y.detach().cpu().numpy()[:, elig].astype(np.float32)
  O = m.O.detach().cpu().numpy()[:, elig].astype(bool)
  Y = np.where(O, Y, 0.0).astype(np.float32)
  x = m.screen_x.detach().cpu().numpy()
  sim = (x[s] @ x[elig].T).astype(np.float32)

  genes = df.gene_id.to_numpy(np.int64)
  ag, qg = genes[anchors], genes[query]

  # Donor concordance from the rerouter itself -- same shrink, same eligibility.
  conc, _ = rerouter.donor_concordance(
      s, torch.as_tensor(ag, dtype=torch.long, device=m.Y.device),
      torch.as_tensor(np.asarray(anchor_z, np.float32), dtype=torch.float32,
                      device=m.Y.device))
  conc = conc.detach().cpu().numpy()[elig].astype(np.float32)

  canon_eq = (canon[elig] == canon[s])
  cat_eq = (category[elig] == category[s])

  Xa, names = _cols(Y, O, sim, conc, canon_eq, cat_eq, ag)
  Xq, _ = _cols(Y, O, sim, conc, canon_eq, cat_eq, qg)

  ya = np.asarray(anchor_z, np.float64)
  ok = np.isfinite(ya)
  if ok.sum() < 8 or np.unique(ya[ok]).size < 3:      # too little context to fit
    return np.full(len(query), np.nan, np.float32)
  Xa, ya = Xa[ok], ya[ok]

  # O(n_ctx^2) ICL attention: cap the context, keeping a uniform random subset.
  if len(ya) > MAX_CONTEXT:
    sel = np.random.RandomState(seed).choice(len(ya), MAX_CONTEXT, replace=False)
    Xa, ya = Xa[sel], ya[sel]

  reg = TabFMRegressor(model=load_model(str(m.Y.device)), n_estimators=N_ESTIMATORS,
                       random_state=int(seed) % (2 ** 31 - 1),
                       cache_context=True, maybe_quantize_kv_cache=False)
  reg.fit(pd.DataFrame(Xa, columns=names), ya)
  out = []
  try:
    for i in range(0, len(Xq), QUERY_CHUNK):
      chunk = pd.DataFrame(Xq[i:i + QUERY_CHUNK], columns=names)
      out.append(np.asarray(reg.predict(chunk), np.float32))
    pred = np.concatenate(out) if out else np.zeros(0, np.float32)
  finally:
    # One regressor is built per (screen, K); each holds 32 members' context
    # caches on device. Without an explicit release the caching allocator keeps
    # them and a whole fold's worth accumulates, which OOMs the 11 GB cards.
    del reg
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  covered = O[qg].any(1)
  return np.where(covered, pred, np.nan).astype(np.float32)
