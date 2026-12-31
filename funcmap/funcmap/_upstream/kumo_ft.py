"""Fine-tuned KumoTabular arms for the SGSA ladder (checklist C9 and C8).

Both start from the v4 reference configuration (`kumo_rg`: the TabFM donor table + 32 gene PCs,
fit on the residual from the corr_sgsa prior) and are trained on the corpus's own held-out-screen
episodes, one model per held rung-3 study:

  C9 (`kumo_c9`): column identity. Kumo treats columns as anonymous and shuffles them. Here each
      column carries a descriptor -- for a raw donor slot the donor screen's metadata vector, its
      product with the target screen's, and the donor's anchor concordance / similarity; for
      every other column a one-hot type -- and a zero-initialised Linear projects it into the
      cell-embedding space, added to every cell of that column (forward hook on
      `row_embedding.cell_embedding`). Backbone frozen; only the projection trains. Column order
      must survive preprocessing, so C9 uses a recipe without ShuffleColumns / FlipSign /
      DropConstantColumns, and drops constant columns itself (sdm's own rule) together with
      their descriptors.
  C8 (`kumo_c8`): full fine-tune of every Kumo parameter, default feature recipe.

Episodes mimic rung 3: a training screen t, K anchors (K in {10, 50, 200, 1000}), a query set,
donors restricted to OTHER studies. A model trained without study S never saw S, so it is
leak-free for scoring S's screens at rungs 1, 2b and 3 alike (strictly less information than the
harness allows there).

Training:   python kumo_ft.py --mode c9 --study "Arce 2025"
Inference:  imported by kumo_arm (KUMO_FT=1), which calls `predict_arms`.
"""
from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

import kumo_arm
import tabfm_arm

HERE = Path(__file__).resolve().parent
CKPT = Path(os.environ.get("KUMO_FT_CKPT", HERE / "ckpt" / "kumo_ft"))
KS = (10, 50, 200, 1000)
BETA_TRAIN = {10: 0.0, 50: 2.0, 200: 2.0, 1000: 2.0}   # typical harness selections
N_RAW = 24                                               # tabfm_arm raw donor slots
_CACHE: dict = {}


def safe(study: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(study)).strip("_")


# ----------------------------------------------------------------------------- modes
# identity: None | "input" (cell-embedding injection only) | "deep" (input + every row-wise
# attention layer); finetune: train every Kumo parameter; mask: descriptor block zeroed
# (retrained ablation).
MODES = {
    "c9": dict(identity="input", finetune=False, mask=None),
    "c8": dict(identity=None, finetune=True, mask=None),
    "c9d": dict(identity="deep", finetune=False, mask=None),
    "c9d8": dict(identity="deep", finetune=True, mask=None),
    "c9d_nometa": dict(identity="deep", finetune=False, mask="meta"),
    "c9d_notarget": dict(identity="deep", finetune=False, mask="target"),
    "c9d_nostats": dict(identity="deep", finetune=False, mask="stats"),
    # controls: descriptor content (type one-hot only) and capacity (input-only, parameter-matched)
    "c9d_typeonly": dict(identity="deep", finetune=False, mask="all"),
    "c9m": dict(identity="input", finetune=False, mask=None, mlp_hidden=994),
    # LoRA (rank 8) on every attention qkv/out projection; backbone otherwise frozen.
    "lora": dict(identity=None, finetune=False, mask=None, lora=8),
    "c9dl": dict(identity="deep", finetune=False, mask=None, lora=8),
    # Paired overnight ablation; trained by kumo_pretraining.py, same architecture/C9d.
    "scratch_c9d8": dict(identity="deep", finetune=True, mask=None, pretrained=False),
    "pretrain_c9d8": dict(identity="deep", finetune=True, mask=None, pretrained=True),
    "scratch_c9d": dict(identity="deep", finetune=False, mask=None, pretrained=False),
    "pretrain_c9d": dict(identity="deep", finetune=False, mask=None, pretrained=True),
}
LORA_ALPHA = 16.0
EVAL_MODES = [m for m in os.environ.get("KUMO_FT_MODES", "c9,c8").split(",") if m]


# ----------------------------------------------------------------------------- recipes
def recipe(mode: str, train: bool):
    """Identity modes: column-order-preserving features. C8: default features. All: target
    Standardize only (no FlipSign, so training and inference share one orientation); train
    output = raw quantiles."""
    import sdm.processing as sp
    from sdm.models.kumo.tabular.recipe import default_recipe
    r = default_recipe()
    if MODES[mode]["identity"]:
        num = sp.Sequential(
            sp.Cast(torch.float64),
            sp.Standardize(eps=1e-6),
            sp.Clip(-100.0, 100.0),
            sp.Choice(sp.Identity(), sp.PowerTransform(), [sp.RobustScale(), sp.ClipSoft(3.0)],
                      sp.RankGaussian(max_knots=8192), method="round_robin"),
            sp.ClipSigma(threshold=4.0),
        )
        r.features = [sp.StypeDispatch(numerical=num), sp.SelectColumns(500, method="first"),
                      sp.Cast(torch.float32)]
    r.target = sp.StypeDispatch(numerical=sp.Standardize())
    if train:
        r.output = sp.Identity()
    return r


# ----------------------------------------------------------------------------- column identity
class ColumnIdentity(torch.nn.Module):
    """Per-column descriptor -> cell-embedding space (`proj`, added after the cell embedding) and,
    for deep identity, one more zero-initialised projection per row-wise attention layer, added
    to the column tokens (not the readout tokens) of that layer's input. Row-wise layers are the
    ones that attend ACROSS columns within a gene's row, so this is where column identity can
    change which columns attend to which."""

    def __init__(self, d_desc: int, d_cell: int, n_layers: int = 0, n_readout: int = 0,
                 mlp_hidden: int = 0):
        super().__init__()
        if mlp_hidden:      # capacity control: 2-layer input projection, last layer zero-init
            self.proj = torch.nn.Sequential(torch.nn.Linear(d_desc, mlp_hidden), torch.nn.GELU(),
                                            torch.nn.Linear(mlp_hidden, d_cell, bias=False))
            torch.nn.init.zeros_(self.proj[2].weight)
        else:
            self.proj = torch.nn.Linear(d_desc, d_cell, bias=False)
            torch.nn.init.zeros_(self.proj.weight)      # starts as the pretrained model exactly
        self.layer_proj = torch.nn.ModuleList(
            torch.nn.Linear(d_desc, d_cell, bias=False) for _ in range(n_layers))
        for lin in self.layer_proj:
            torch.nn.init.zeros_(lin.weight)
        self.n_readout = n_readout
        self.desc: torch.Tensor | None = None

    def hook(self, module, args, output):               # output [..., R, C, D]
        if self.desc is not None:
            e = self.proj(self.desc.to(next(self.proj.parameters()).dtype))   # [C, D]
            output.add_(e.to(output.dtype))
        return None

    def _layer_hook(self, i: int):
        def pre(module, args, kwargs):                  # key_value [..., R, K + C, D]
            if self.desc is not None:
                kv = kwargs["key_value"]
                e = self.layer_proj[i](self.desc.to(self.layer_proj[i].weight.dtype))
                kv[..., self.n_readout:, :].add_(e.to(kv.dtype))
            return None
        return pre

    def attach(self, model) -> None:
        re_ = model.models["regression"].row_embedding
        re_.cell_embedding.register_forward_hook(self.hook)
        for i, blk in enumerate(list(re_.row_blocks)[:len(self.layer_proj)]):
            blk.register_forward_pre_hook(self._layer_hook(i), with_kwargs=True)


class LoRAParam(torch.nn.Module):
    """Parametrization W -> W + (alpha/r) * B @ A, with B zero-initialised (starts at W exactly).

    Registered as a parametrization of the Linear's `weight`, so every read of the weight sees the
    update -- Kumo's attention slices `qkv_lin.weight` directly (KV-cache / cross-attention paths),
    which a module wrapper would miss."""

    def __init__(self, out_f: int, in_f: int, r: int, alpha: float, device):
        super().__init__()
        self.A = torch.nn.Parameter(torch.randn(r, in_f, device=device) / np.sqrt(in_f))
        self.B = torch.nn.Parameter(torch.zeros(out_f, r, device=device))
        self.scale = alpha / r

    def forward(self, W):
        return W + (self.B @ self.A).to(W.dtype) * self.scale


def add_lora(model, r: int, alpha: float = LORA_ALPHA) -> list:
    """Attach LoRA to every attention projection (qkv_lin, out_lin) of the Kumo model."""
    from torch.nn.utils import parametrize
    from sdm.nn.attention import Attention
    mods = []
    for _, m in model.models["regression"].named_modules():
        if isinstance(m, Attention):
            for lin in (m.qkv_lin, m.out_lin):
                W = lin.weight
                lp = LoRAParam(W.shape[0], W.shape[1], r, alpha, W.device)
                parametrize.register_parametrization(lin, "weight", lp)
                mods.append(lp)
    return mods


def lora_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".parametrizations.weight.0." in k}


def mask_desc(D: np.ndarray, mask: str | None, T: int, Dx: int) -> np.ndarray:
    """Zero one descriptor block (retrained ablations)."""
    if mask == "meta":
        D[:, T:T + Dx] = 0.0
    elif mask == "target":
        D[:, T + Dx:T + 2 * Dx] = 0.0
    elif mask == "stats":
        D[:, T + 2 * Dx:] = 0.0
    elif mask == "all":
        D[:, T:] = 0.0
    return D


def type_vocab(names: list[str]) -> list[str]:
    base = [n for n in names if not re.fullmatch(r"(raw|obs)\d+", n)]
    return base + ["raw", "obs"]


def descriptors(names, vocab, donor_of_slot, x, s, conc_g, sim_g, nobs_g):
    """[C, T + 2*Dx + 3] descriptor per column. donor_of_slot[r] = global screen id of raw slot r."""
    T, Dx = len(vocab), x.shape[1]
    out = np.zeros((len(names), T + 2 * Dx + 3), np.float32)
    for c, n in enumerate(names):
        m = re.fullmatch(r"(raw|obs)(\d+)", n)
        t = m.group(1) if m else n
        if t in vocab:
            out[c, vocab.index(t)] = 1.0
        if m:
            r = int(m.group(2))
            if r < len(donor_of_slot):
                j = donor_of_slot[r]
                out[c, T:T + Dx] = x[j]
                out[c, T + Dx:T + 2 * Dx] = x[j] * x[s]
                out[c, T + 2 * Dx:] = (conc_g[j], sim_g[j], np.log1p(nobs_g[j]) / 10.0)
    return out


def keep_nonconstant(Xa):
    """sdm DropConstantColumns(threshold=1) rule on context rows: >1 distinct value, NaN counted once."""
    keep = []
    for c in range(Xa.shape[1]):
        v = Xa[:, c]
        n = np.unique(v[np.isfinite(v)]).size + int(np.isnan(v).any())
        keep.append(n > 1)
    return np.asarray(keep, bool)


# ----------------------------------------------------------------------------- the table
def table(rerouter, df, s, anchors, query, anchor_z, canon, category, beta, elig=None, seed=0,
          max_context=None):
    """The v4 reference table for target screen `s` (+ residual target, prior, descriptors).

    `elig` overrides the donor set (training episodes block the target's own study)."""
    m = rerouter.model
    if elig is None:
        elig = (~m.BLOCK[s]).detach().cpu().numpy().astype(bool)
    if not elig.any():
        return None
    Yfull, Ofull = _np(m.Y), _np(m.O).astype(bool)
    Y = np.where(Ofull[:, elig], Yfull[:, elig], 0.0).astype(np.float32)
    O = Ofull[:, elig]
    x = _np(m.screen_x)
    sim = (x[s] @ x[elig].T).astype(np.float32)
    genes = df.gene_id.to_numpy(np.int64)
    ag, qg = genes[anchors], genes[query]
    conc_all, _ = rerouter.donor_concordance(
        s, torch.as_tensor(ag, dtype=torch.long, device=m.Y.device),
        torch.as_tensor(np.asarray(anchor_z, np.float32), dtype=torch.float32, device=m.Y.device))
    conc_all = _np(conc_all).astype(np.float32)
    conc = conc_all[elig]
    canon_eq, cat_eq = (canon[elig] == canon[s]), (category[elig] == category[s])
    ya = np.asarray(anchor_z, np.float64)
    ok = np.isfinite(ya)
    if ok.sum() < 8 or np.unique(ya[ok]).size < 3:
        return None
    ya, ag_ok = ya[ok], ag[ok]
    cap = kumo_arm.MAX_CONTEXT if max_context is None else max_context
    if len(ya) > cap:
        sel = np.random.RandomState(seed).choice(len(ya), cap, replace=False)
        ya, ag_ok = ya[sel], ag_ok[sel]
    logit = sim / rerouter.tau + float(beta) * conc
    w = np.exp(logit - logit.max())
    pa = np.nan_to_num(kumo_arm._wmean(Y[ag_ok], O[ag_ok].astype(np.float32), w))
    pq = np.nan_to_num(kumo_arm._wmean(Y[qg], O[qg].astype(np.float32), w))
    pc = kumo_arm._gene_pcs()
    Xa, names = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, ag_ok)
    Xq, _ = tabfm_arm._cols(Y, O, sim, conc, canon_eq, cat_eq, qg)
    Xa, Xq = np.hstack([Xa, pc[ag_ok]]), np.hstack([Xq, pc[qg]])
    names = names + [f"gpc{i}" for i in range(pc.shape[1])]
    eidx = np.where(elig)[0]
    donor_of_slot = eidx[np.argsort(-sim)[:N_RAW]]       # == tabfm_arm._cols raw-slot order
    sim_g = np.zeros(len(x), np.float32); sim_g[eidx] = sim
    nobs_g = Ofull.sum(0).astype(np.float32)
    return dict(Xa=Xa, Xq=Xq, names=names, ya=ya - pa, pa=pa, pq=pq, covered=O[qg].any(1),
                donor_of_slot=donor_of_slot, x=x, s=s, conc_g=conc_all, sim_g=sim_g, nobs_g=nobs_g)


def study_of_screen(s: int) -> str:
    if "study_of" not in _CACHE:
        import pandas as pd
        data = Path(os.environ.get("FM_DATA_DIR", HERE / "data3"))
        scr = pd.read_csv(data / "screens.csv")
        _CACHE["study_of"] = dict(zip(scr.screen_id.astype(int), scr.study.astype(str)))
    return _CACHE["study_of"][int(s)]


def _np(t):
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


def _tables(T, names, dev):
    return kumo_arm._table(T, names, dev)


def _ytab(y, dev):
    import pandas as pd
    import sdm
    return sdm.TableTensor.from_pandas(pd.DataFrame({"y": np.asarray(y, np.float32)}),
                                       stypes={"y": "numerical"}, device=dev)


# ----------------------------------------------------------------------------- inference
def _load(mode: str, study: str, dev: str):
    key = (mode, study)
    if key in _CACHE:
        return _CACHE[key]
    path = CKPT / mode / f"{safe(study)}.pt"
    if not path.exists():
        _CACHE[key] = None
        return None
    import sdm
    if dev.startswith("cuda"):
        kumo_arm._disable_unsupported_triton()
    for k in [k for k in _CACHE if isinstance(k, tuple) and k[0] == mode]:   # one model per mode
        del _CACHE[k]
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    spec = MODES[mode]
    model = sdm.models.KumoTabular(task="regression", size=ck.get("size", kumo_arm.SIZE),
                                  pretrained=spec.get("pretrained", True), device=dev)
    colid = None
    if "state" in ck:
        model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    if spec.get("lora"):
        add_lora(model, spec["lora"])
        missing, unexpected = model.load_state_dict(ck["lora"], strict=False)
        want = [k for k in model.state_dict() if ".parametrizations.weight.0." in k]
        if unexpected or any(k in missing for k in want):
            raise RuntimeError(f"LoRA load mismatch for {path}")
    if spec["identity"]:
        colid = ColumnIdentity(ck["d_desc"], ck["d_cell"], ck.get("n_layers", 0),
                               ck.get("n_readout", 0), ck.get("mlp_hidden", 0)).to(dev)
        colid.load_state_dict(ck["colid"])
        colid.attach(model)
    model.eval()
    _CACHE[key] = (model, colid, ck.get("vocab"))
    return _CACHE[key]


def predict_arms(rerouter, df, s, anchors, query, anchor_z, canon, category, seed, beta, study):
    """kumo_<mode> predictions (+ `_hit` distribution scores) for every mode in KUMO_FT_MODES."""
    res, hit = {}, {}
    dev = str(rerouter.model.Y.device)
    tab = None
    for mode in EVAL_MODES:
        loaded = _load(mode, study, dev)
        if loaded is None:
            continue
        if tab is None:
            tab = table(rerouter, df, s, anchors, query, anchor_z, canon, category, beta, seed=seed)
            if tab is None:
                return {}, {}
        model, colid, vocab = loaded
        Xa, Xq, names = tab["Xa"], tab["Xq"], tab["names"]
        if colid is not None:
            keep = keep_nonconstant(Xa)
            Xa, Xq = Xa[:, keep], Xq[:, keep]
            names = [n for n, k in zip(names, keep) if k]
            D = descriptors(names, vocab, tab["donor_of_slot"], tab["x"], tab["s"],
                            tab["conc_g"], tab["sim_g"], tab["nobs_g"])
            D = mask_desc(D, MODES[mode]["mask"], len(vocab), tab["x"].shape[1])
            colid.desc = torch.as_tensor(D, device=dev)
        try:
            mean, absm = _infer(model, Xa, tab["ya"], Xq, names, dev, seed, tab["pq"], recipe(mode, False))
        finally:
            if colid is not None:
                colid.desc = None
        res[f"kumo_{mode}"] = res[f"kumo_{mode}_dist"] = tab["pq"] + mean
        hit[f"kumo_{mode}_dist"] = absm
    if tab is not None:
        cov = tab["covered"]
        res = {a: np.where(cov, v, np.nan).astype(np.float32) for a, v in res.items()}
        hit = {a: np.where(cov, v, np.nan).astype(np.float32) for a, v in hit.items()}
    return res, hit


def _infer(model, Xa, ya, Xq, names, dev, seed, offset, rec):
    gen = torch.Generator(dev).manual_seed(int(seed) % (2 ** 63 - 1))
    out, absm = [], []
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
            model.fit(x=_tables(Xa, names, dev), y=_ytab(ya, dev), recipe=rec,
                      num_estimators=kumo_arm.N_ESTIMATORS, generator=gen)
            for i in range(0, len(Xq), kumo_arm.QUERY_CHUNK):
                q = model.predict(_tables(Xq[i:i + kumo_arm.QUERY_CHUNK], names, dev)).numerical.float()
                out.append(q.mean(-1).cpu().numpy())
                off = torch.as_tensor(offset[i:i + kumo_arm.QUERY_CHUNK], dtype=torch.float32, device=q.device)
                absm.append((q + off[:, None]).abs().mean(-1).cpu().numpy())
    finally:
        model.clear()
    cat = lambda v: np.concatenate(v).astype(np.float32) if v else np.zeros(0, np.float32)
    return cat(out), cat(absm)


# ----------------------------------------------------------------------------- training
def train(mode: str, study: str, steps: int, lr_id: float, lr_bb: float, q_max: int,
          seed: int = 0, lr_lora: float = 2e-4) -> None:
    import pandas as pd
    import sdm
    import train_sgsa_rung1 as R1
    from anchor_rerouting import AnchorScreenRerouter
    from train_anchor_hybrid import _seed_from, _support_standardize
    from train_funcmap2 import load, split
    t0 = time.time()
    import zlib
    rng = np.random.default_rng(zlib.crc32(f"{mode}|{study}|{seed}".encode()))
    torch.manual_seed(seed)
    df, sz, _, external, phf, _, scr, feat_mask = load()
    kumo_arm.GENE_FEAT = (external, feat_mask)
    fold = f"study:{study}"
    folds = pd.read_csv(R1.DATA / "folds.csv")
    outer_fit, test, _ = split(df, scr, folds, "3_study_out", fold, seed)
    model_ctx, obs_ctx, _, _ = R1.build_context(df, sz, scr, phf, external, feat_mask, outer_fit,
                                                _seed_from(fold, seed, "r3-ctx-out"))
    held = set(df.screen_id.to_numpy()[test])
    if obs_ctx[:, sorted(held)].any():
        raise AssertionError("held-study screen present in the training context")
    route = AnchorScreenRerouter(model_ctx, tau=0.10)
    _ss = scr.sort_values("screen_id")
    canon = _ss.canon.astype(str).to_numpy(); category = _ss.category.astype(str).to_numpy()
    study_of = _ss.study.astype(str).to_numpy()
    raw_all = df.unified_signed.to_numpy(np.float32)
    s_all = df.screen_id.to_numpy(np.int64)
    fit_rows = {}
    for r in outer_fit:
        fit_rows.setdefault(int(s_all[r]), []).append(r)
    fit_rows = {s: np.asarray(v) for s, v in fit_rows.items() if len(v) >= 60 and s not in held}
    screens = sorted(fit_rows)
    has_data = obs_ctx.any(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        kumo_arm._disable_unsupported_triton()
    model = sdm.models.KumoTabular(task="regression", size=kumo_arm.SIZE, device=dev)
    rec = recipe(mode, True)
    spec = MODES[mode]
    colid, vocab = None, None
    for p in model.parameters():
        p.requires_grad_(spec["finetune"])
    re_ = model.models["regression"].row_embedding
    d_cell, n_readout = re_.channels, int(re_.readout_token.size(-2))
    n_layers = len(re_.row_blocks) if spec["identity"] == "deep" else 0
    groups = [dict(params=list(model.parameters()), lr=lr_bb, weight_decay=0.01)] if spec["finetune"] else []
    if spec.get("lora"):
        lmods = add_lora(model, spec["lora"])              # added AFTER freezing: only A/B train
        groups.append(dict(params=[p for m in lmods for p in m.parameters()], lr=lr_lora, weight_decay=0.0))
        print(f"[lora] r={spec['lora']} on {len(lmods)} projections, "
              f"{sum(p.numel() for m in lmods for p in m.parameters()):,} params", flush=True)
    params = [p for g in groups for p in g["params"]]
    level = torch.linspace(0.001, 0.999, 999, device=dev)
    losses, t_last = [], time.time()
    opt = None
    for step in range(steps):
        t = int(rng.choice(screens))
        rows = fit_rows[t]
        Ks = [k for k in KS if k <= len(rows) - 60]
        K = int(rng.choice(Ks))
        perm = rng.permutation(rows)
        anchors, query = np.sort(perm[:K]), np.sort(perm[K:K + q_max])
        a_z, q_z = _support_standardize(raw_all, anchors, query)
        elig = has_data & (study_of != study_of[t])
        elig[t] = False
        tab = table(route, df, t, anchors, query, a_z, canon, category, BETA_TRAIN[K], elig=elig,
                    seed=int(rng.integers(1 << 30)), max_context=2048)
        if tab is None:
            continue
        Xa, Xq, names = tab["Xa"], tab["Xq"], tab["names"]
        if spec["identity"]:
            keep = keep_nonconstant(Xa)
            Xa, Xq = Xa[:, keep], Xq[:, keep]
            names_k = [n for n, k in zip(names, keep) if k]
            if vocab is None:
                vocab = type_vocab(names)
                D0 = descriptors(names, vocab, tab["donor_of_slot"], tab["x"], tab["s"],
                                 tab["conc_g"], tab["sim_g"], tab["nobs_g"])
                colid = ColumnIdentity(D0.shape[1], d_cell, n_layers, n_readout,
                                       spec.get("mlp_hidden", 0)).to(dev)
                colid.attach(model)
                groups.append(dict(params=list(colid.parameters()), lr=lr_id, weight_decay=0.0))
                params = params + list(colid.parameters())
            names = names_k
            D = descriptors(names, vocab, tab["donor_of_slot"], tab["x"], tab["s"],
                            tab["conc_g"], tab["sim_g"], tab["nobs_g"])
            D = mask_desc(D, spec["mask"], len(vocab), tab["x"].shape[1])
            colid.desc = torch.as_tensor(D, device=dev)
        if opt is None:
            opt = torch.optim.AdamW(groups)
        target = torch.as_tensor(np.nan_to_num(q_z - tab["pq"]), dtype=torch.float32, device=dev)
        fin = torch.as_tensor(np.isfinite(q_z), device=dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            out = model(x_context=_tables(Xa, names, dev), y_context=_ytab(tab["ya"], dev),
                        x_query=_tables(Xq, names, dev), recipe=rec)[0]
        qpred = out.numerical.float()                                   # [Q, 999]
        diff = target[:, None] - qpred
        loss = torch.maximum(level * diff, (level - 1) * diff)[fin].mean()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 25 == 0:
            print(f"[{mode} {study}] step {step + 1}/{steps} loss(last25)={np.mean(losses[-25:]):.4f} "
                  f"({time.time() - t_last:.0f}s)", flush=True)
            t_last = time.time()
    (CKPT / mode).mkdir(parents=True, exist_ok=True)
    out_path = CKPT / mode / f"{safe(study)}.pt"
    meta = dict(mode=mode, study=study, steps=steps, lr_id=lr_id, lr_bb=lr_bb, q_max=q_max,
                seed=seed, losses=losses, minutes=(time.time() - t0) / 60, n_train_screens=len(screens))
    if spec["finetune"]:
        meta["state"] = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    if spec.get("lora"):
        meta.update(lora=lora_state(model), lora_r=spec["lora"], lora_alpha=LORA_ALPHA, lr_lora=lr_lora)
    if spec["identity"]:
        meta.update(colid={k: v.cpu() for k, v in colid.state_dict().items()},
                    d_desc=int(D0.shape[1]), d_cell=int(d_cell), n_layers=n_layers,
                    n_readout=n_readout, mlp_hidden=int(spec.get("mlp_hidden", 0)), vocab=vocab)
    torch.save(meta, out_path)
    print(f"[done] {mode} {study}: {len(losses)} steps, first25 {np.mean(losses[:25]):.4f} -> "
          f"last25 {np.mean(losses[-25:]):.4f}, {meta['minutes']:.1f} min -> {out_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--study", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=None, help="legacy: identity lr (c9) or backbone lr (c8)")
    ap.add_argument("--lr-id", type=float, default=1e-3)
    ap.add_argument("--lr-bb", type=float, default=1e-5)
    ap.add_argument("--q-max", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    a = ap.parse_args()
    lr_id, lr_bb = a.lr_id, a.lr_bb
    if a.lr is not None:
        lr_id, lr_bb = (a.lr, lr_bb) if MODES[a.mode]["identity"] else (lr_id, a.lr)
    train(a.mode, a.study, a.steps, lr_id, lr_bb, a.q_max, a.seed, a.lr_lora)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
