"""Full-database Kumo table with per-column identity that survives Kumo's column shuffle.

Pieces (all reuse the original funcmap_v2 code; nothing there is modified):
  * table: kumo_ft.table with organism-aware donor similarity (candidate.make_table_organism) and a
    configurable number of raw donor slots: WIDTH_FULL keeps every eligible donor screen
    (raw{r}/obs{r} for all of them), WIDTH_COMPACT keeps the original 24.
  * gene priors appended as named columns: DepMap mean/frac-dependent, donor hit rate/count (other
    studies' screens only), DepMap PCs-8 -- identical definitions to the session-2 candidate.
  * identity: kumo_ft.ColumnIdentity + kumo_ft.descriptors, but the descriptor rows are looked up BY
    COLUMN NAME for each estimator member after preprocessing (IdentityCallback), so the recipe can
    keep ShuffleColumns(latin) and DropConstantColumns. Feature FlipSign stays off (a descriptor
    names a column with a fixed orientation).
  * inference: chunked single-call forward (prepare + forward run per member), not fit/predict
    (fit prepares all members before any forward, which would desynchronise per-member descriptors).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(os.environ["FUNCMAP_ASSETS"])

import kumo_arm  # noqa: E402
import kumo_ft as K  # noqa: E402
import tabfm_arm  # noqa: E402
import candidate as CAND  # noqa: E402

WIDTH_FULL = 400        # > any eligible-donor count (max ~145): every eligible donor becomes a raw slot
WIDTH_COMPACT = 24
DEPMAP = R / "features/depmap_columns.npz"
GENE_PRIORS = R / "features/gene_prior_columns.npz"
PRIOR_NAMES = ["depmap_mean", "depmap_fracdep", "donor_hit_rate", "donor_hit_n"] + [f"depmap_pc{k}" for k in range(8)]


# ----------------------------------------------------------------------------- table
class TableBuilder:
    """Organism-aware kumo_ft.table at a given raw-donor width, plus named gene-prior columns."""

    def __init__(self, scr, phf, width: int):
        self.width = int(width)
        prev = K.N_RAW
        K.N_RAW = self.width                       # descriptor slot map; must equal _cols' TOPM_RAW
        try:
            self.fn = CAND.make_table_organism(K, CAND.organism_gram(scr, phf))   # copies K globals now
        finally:
            K.N_RAW = prev                         # leave the shared module untouched for other callers
        assert self.fn.__globals__["N_RAW"] == self.width
        self.depmap = np.load(DEPMAP)["depmap_cols"].astype(np.float32)
        self.pcs8 = np.load(GENE_PRIORS)["depmap_pcs8"].astype(np.float32)

    def __call__(self, route, df, s, anchors, query, anchor_z, canon, cat, beta, elig, seed,
                 max_context, hit, hitobs):
        prev = tabfm_arm.TOPM_RAW                      # _cols reads this module global at call time
        tabfm_arm.TOPM_RAW = self.width
        try:
            tab = self.fn(route, df, s, anchors, query, anchor_z, canon, cat, beta, elig=elig, seed=seed,
                          max_context=max_context)
        finally:
            tabfm_arm.TOPM_RAW = prev
        if tab is None:
            return None
        genes = df.gene_id.to_numpy(np.int64)
        # rows of Xa are the anchors that survived the finiteness/cap filter inside table(); recover them
        ag_all = genes[anchors]
        ya_ok = np.isfinite(np.asarray(anchor_z, np.float64))
        ag = ag_all[ya_ok]
        if len(ag) != len(tab["Xa"]):                       # MAX_CONTEXT subsample happened
            sel = np.random.RandomState(seed).choice(len(ag), len(tab["Xa"]), replace=False)
            ag = ag[sel]
        qg = genes[query]
        pa_, pq_ = self.priors(ag, elig, hit, hitobs), self.priors(qg, elig, hit, hitobs)
        tab["Xa"] = np.hstack([tab["Xa"], pa_]); tab["Xq"] = np.hstack([tab["Xq"], pq_])
        tab["names"] = list(tab["names"]) + PRIOR_NAMES
        tab["anchor_genes"], tab["query_genes"] = ag, qg
        return tab

    def priors(self, g, elig, hit, hitobs):
        h = np.asarray(hit[g][:, elig], np.float64); o = np.asarray(hitobs[g][:, elig], bool) & np.isfinite(h)
        n = o.sum(1)
        rate = np.where(n > 0, np.where(o, h, 0).sum(1) / np.maximum(n, 1), np.nan)
        return np.column_stack([self.depmap[g], rate, np.log1p(n), self.pcs8[g]]).astype(np.float32)


def check_width(tab, n_elig_with_data):
    """Every eligible donor screen with data must be a raw slot; column cap respected."""
    n_raw = sum(1 for n in tab["names"] if n.startswith("raw") and n[3:].isdigit())
    return n_raw, len(tab["names"])


# ----------------------------------------------------------------------------- recipe
def recipe_shuffle(train: bool):
    """Default Kumo feature recipe minus feature FlipSign (ShuffleColumns + DropConstantColumns kept);
    target Standardize only; train output = raw quantiles (as kumo_ft.recipe)."""
    import sdm.processing as sp
    from sdm.models.kumo.tabular.recipe import default_recipe
    r = default_recipe()
    num = sp.Sequential(
        sp.Cast(torch.float64), sp.DropConstantColumns(), sp.Standardize(eps=1e-6), sp.Clip(-100.0, 100.0),
        sp.Choice(sp.Identity(), sp.PowerTransform(), [sp.RobustScale(), sp.ClipSoft(3.0)],
                  sp.RankGaussian(max_knots=8192), method="round_robin"),
        sp.ClipSigma(threshold=4.0))
    r.features = [sp.StypeDispatch(numerical=num), sp.ShuffleColumns(method="latin"),
                  sp.SelectColumns(500, method="first"), sp.Cast(torch.float32)]
    r.target = sp.StypeDispatch(numerical=sp.Standardize())
    if train:
        r.output = sp.Identity()
    return r


# ----------------------------------------------------------------------------- identity by name
def make_callback_cls():
    from sdm import Stype
    from sdm.models.callback import Callback

    class IdentityCallback(Callback):
        """Sets ColumnIdentity.desc to the rows of a by-name descriptor table, in the member's
        post-preprocessing column order (runs immediately before that member's forward)."""

        def __init__(self, colid, desc: np.ndarray, names: list[str], dev):
            self.colid = colid
            self.D = torch.as_tensor(desc, dtype=torch.float32, device=dev)
            self.index = {n: i for i, n in enumerate(names)}
            self.seen: list[tuple[str, ...]] = []      # per-member column orders (tests/audit)

        def on_context_preprocessing_end(self, model, x, y, related_tables):
            cols = tuple(x.columns[Stype.numerical])
            self.seen.append(cols)
            self.colid.desc = self.D[[self.index[c] for c in cols]]
            return x, y, related_tables

    return IdentityCallback


def descriptor_table(tab, vocab):
    return K.descriptors(tab["names"], vocab, tab["donor_of_slot"], tab["x"], tab["s"],
                         tab["conc_g"], tab["sim_g"], tab["nobs_g"])


# ----------------------------------------------------------------------------- forward / inference
def forward_train(model, colid, cb_cls, tab, vocab, dev, rec):
    """One training forward (1 estimator); returns [Q, 999] quantiles (graph attached)."""
    cbs = []
    if colid is not None:
        cbs = [cb_cls(colid, descriptor_table(tab, vocab), tab["names"], dev)]
    out = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(tab["ya"], dev),
                x_query=K._tables(tab["Xq"], tab["names"], dev), recipe=rec, callbacks=cbs)
    q = out.numerical.float()
    if colid is not None:
        colid.desc = None
    return q[0] if q.dim() == 3 else q


@torch.no_grad()
def infer(model, colid, cb_cls, tab, vocab, dev, seed, rec, n_est=4, chunk=2048):
    """Chunked inference with per-member identity; returns (mean residual, |q+p| hit score)."""
    out, absm = [], []
    D = descriptor_table(tab, vocab) if colid is not None else None
    for i in range(0, len(tab["Xq"]), chunk):
        gen = torch.Generator(dev).manual_seed(int(seed) % (2 ** 63 - 1))      # same draws every chunk
        cbs = [cb_cls(colid, D, tab["names"], dev)] if colid is not None else []
        with torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
            q = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(tab["ya"], dev),
                      x_query=K._tables(tab["Xq"][i:i + chunk], tab["names"], dev), recipe=rec,
                      num_estimators=n_est, generator=gen, callbacks=cbs).numerical.float()
        if q.dim() == 3:
            q = q.mean(0)
        off = torch.as_tensor(tab["pq"][i:i + chunk], dtype=torch.float32, device=q.device)
        out.append(q.mean(-1).cpu().numpy()); absm.append((q + off[:, None]).abs().mean(-1).cpu().numpy())
    if colid is not None:
        colid.desc = None
    return np.concatenate(out).astype(np.float32), np.concatenate(absm).astype(np.float32)


def new_model(dev, arm: str, lora_r: int = 8):
    """Pretrained Kumo-large; returns (model, list of LoRA modules)."""
    import sdm
    if dev.startswith("cuda"):
        kumo_arm._disable_unsupported_triton()
    model = sdm.models.KumoTabular(task="regression", size="large", device=dev)
    for p in model.parameters():
        p.requires_grad_(arm == "sft")
    lmods = K.add_lora(model, lora_r) if arm == "lora" else []
    return model, lmods


def new_identity(model, d_desc, dev):
    re_ = model.models["regression"].row_embedding
    colid = K.ColumnIdentity(d_desc, re_.channels, len(re_.row_blocks), int(re_.readout_token.size(-2))).to(dev)
    colid.attach(model)
    return colid


def load_trained(path, dev):
    """Rebuild a trained arm from its checkpoint: (model, colid, vocab, meta)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, lmods = new_model(dev, ck["arm"], ck.get("lora_r", 8))
    if ck["arm"] == "sft":
        model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    if ck["arm"] == "lora":
        missing, unexpected = model.load_state_dict(ck["lora"], strict=False)
        want = [k for k in model.state_dict() if ".parametrizations.weight.0." in k]
        assert not unexpected and not any(k in missing for k in want), "LoRA load mismatch"
    colid = new_identity(model, ck["d_desc"], dev)
    colid.load_state_dict(ck["colid"])
    for p in list(model.parameters()) + list(colid.parameters()):
        p.requires_grad_(False)
    model.eval()
    return model, colid, ck["vocab"], ck
