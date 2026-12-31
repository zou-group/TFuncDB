"""H: one Kumo, no fusion. Full DB table + learned screen-metadata column embeddings + external gene
evidence as cells in each gene's row (plan: ~/.claude/plans/yes-scope-the-deials-bubbly-stardust.md).

Injection points (pretrained Kumo-large, sdm RowEmbedding; all projections zero-initialised so the step-0
model equals plain Kumo on the same table):
  * cell embedding output [.., R, C, 256]:
      - every column c gets col[c, 0] (from the column encoder), broadcast over rows;
      - every evidence column ev_<src> gets, per row (gene), EvidenceMLP_src(source vector of that gene),
        masked where the gene lacks the source (Kumo's own NaN cell embedding remains);
  * row-attention block i (0..5) pre-hook: column tokens += col[c, 1 + i]; block 0 also adds the target
    screen's task vector to the 4 readout tokens.
Columns are aligned BY NAME per ensemble member (sdm shuffles columns), rows by the table's
anchor_genes / query_genes (sdm never reorders rows).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import fullid as F  # noqa: E402
import kumo_ft as K  # noqa: E402

PIE = Path(os.environ["FUNCMAP_ASSETS"]) / "features"
INPUTS = PIE
SOURCES = ["gene_text", "go_bp", "go_mf", "go_cc", "disease", "gene_group",
           "string_space", "depmap", "esm", "string_old"]
N_LAYERS, N_READOUT, D_CELL = 6, 4, 256


# ----------------------------------------------------------------------------- data
class EvidenceBank:
    """All external gene sources on the FuncMap gene axis, as fp16 GPU tensors + have masks + PC1 scalar
    (used as the evidence column's cell VALUE so sdm keeps the column; NaN where missing).
    perm: optional gene permutation (H-perm): gene g receives the evidence of gene perm[g]."""

    def __init__(self, dev, perm: np.ndarray | None = None, sections=INPUTS / "sections5.npz"):
        cs = np.load(PIE / "cache_sources.npz")
        X, H = {}, {}
        X["gene_text"] = np.load(PIE / "raw_gene_text.npy", mmap_mode="r")
        H["gene_text"] = np.load(PIE / "raw_gene_text_have.npy")
        with np.load(sections) as sec:
            SX, SH = sec["X"], sec["have"]
        for j, name in enumerate(["go_bp", "go_mf", "go_cc", "disease", "gene_group"]):
            X[name] = SX[:, j]; H[name] = SH[:, j]
        for name, key in (("string_space", "string_space"), ("depmap", "depmap_gene_effect"), ("esm", "esm"),
                          ("string_old", "string_old")):
            X[name] = cs[key]; H[name] = cs[key + "_have"]
        n = len(cs["genes"])
        idx = np.arange(n) if perm is None else np.asarray(perm)
        assert sorted(idx.tolist()) == list(range(n))
        self.dim, self.X, self.have, self.pc1 = {}, {}, {}, {}
        for s in SOURCES:
            x = np.asarray(X[s], np.float32)[idx]; h = np.asarray(H[s], bool)[idx]
            assert x.shape[0] == n and h.shape == (n,)
            self.dim[s] = x.shape[1]
            self.X[s] = torch.as_tensor(x, dtype=torch.float16, device=dev)
            self.have[s] = torch.as_tensor(h, device=dev)
            self.pc1[s] = _pc1(x, h)
        self.n = n

    def columns(self, genes: np.ndarray) -> np.ndarray:
        return np.column_stack([self.pc1[s][genes] for s in SOURCES]).astype(np.float32)


def _pc1(x, h):
    """First principal-component score over genes that have the source (label-free), NaN elsewhere."""
    out = np.full(len(x), np.nan, np.float32)
    if h.sum() < 3:
        return out
    xc = x[h].astype(np.float64); xc -= xc.mean(0)
    v = np.random.default_rng(0).normal(size=xc.shape[1])
    for _ in range(50):
        v = xc.T @ (xc @ v); v /= np.linalg.norm(v) + 1e-12
    v *= np.sign(v[np.argmax(np.abs(v))])
    sc = xc @ v
    out[h] = (sc / (sc.std() + 1e-12)).astype(np.float32)
    return out


class ScreenMeta:
    def __init__(self, dev, path=INPUTS / "screen_meta.npz"):
        z = np.load(path)
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        self.cat, self.cat_sizes = t(z["cat"], torch.long), [int(v) for v in z["cat_sizes"]]
        self.num, self.pheno, self.pheno_m = t(z["num"]), t(z["pheno"]), t(z["pheno_mask"])
        self.report, self.report_m, self.context = t(z["report"]), t(z["report_mask"]), t(z["context"])
        self.n = self.cat.shape[0]
        pn = nn.functional.normalize
        self.cos_pheno = pn(self.pheno, dim=-1) @ pn(self.pheno, dim=-1).T          # [S, S]
        self.cos_ctx = pn(self.context, dim=-1) @ pn(self.context, dim=-1).T
        self.match = (self.cat[:, None, :] == self.cat[None, :, :]).float()          # [S, S, 12]


# ----------------------------------------------------------------------------- table
class HTableBuilder:
    """fullid full table (every eligible donor + priors) + evidence columns ev_<src> (unless no_evidence)."""

    def __init__(self, scr, phf, bank: EvidenceBank | None, width=F.WIDTH_FULL):
        self.base = F.TableBuilder(scr, phf, width)
        self.bank = bank

    def __call__(self, *args, **kw):
        tab = self.base(*args, **kw)
        if tab is None or self.bank is None:
            return tab
        tab["Xa"] = np.hstack([tab["Xa"], self.bank.columns(tab["anchor_genes"])])
        tab["Xq"] = np.hstack([tab["Xq"], self.bank.columns(tab["query_genes"])])
        tab["names"] = list(tab["names"]) + [f"ev_{s}" for s in SOURCES]
        return tab


def column_table(tab, vocab):
    """Per-name static column info: type id, donor screen id (-1), donor stats [3], evidence source id (-1)."""
    tid, donor, stats, ev = [], [], [], []
    unk = len(vocab)
    for n in tab["names"]:
        m = re.fullmatch(r"(raw|obs)(\d+)", n)
        t = m.group(1) if m else n
        tid.append(vocab.index(t) if t in vocab else unk)
        j = -1
        if m and int(m.group(2)) < len(tab["donor_of_slot"]):
            j = int(tab["donor_of_slot"][int(m.group(2))])
        donor.append(j)
        stats.append((tab["conc_g"][j], tab["sim_g"][j], np.log1p(tab["nobs_g"][j]) / 10.0) if j >= 0 else (0., 0., 0.))
        ev.append(SOURCES.index(n[3:]) if n.startswith("ev_") and n[3:] in SOURCES else -1)
    return dict(index={n: i for i, n in enumerate(tab["names"])}, tid=np.array(tid), donor=np.array(donor),
                stats=np.nan_to_num(np.array(stats, np.float32)), ev=np.array(ev), s=int(tab["s"]))


# ----------------------------------------------------------------------------- modules
def _mlp(i, h, o, p, zero_out=False):
    last = nn.Linear(h, o)
    if zero_out:
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), last)


class ScreenEncoder(nn.Module):
    def __init__(self, meta: ScreenMeta, d_t, d_col, p):
        super().__init__()
        self.cat = nn.ModuleList(nn.Embedding(k, 16) for k in meta.cat_sizes)
        self.pheno = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_t))
        self.ctx = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, d_t))
        self.rep = nn.Linear(65, 32)
        d_in = 16 * len(meta.cat_sizes) + meta.num.shape[1] + 2 * d_t + 32
        self.mlp = _mlp(d_in, d_col, d_col, p)
        self.meta = meta

    def forward(self):                                   # [S, d_col] for all screens
        m = self.meta
        cat = torch.cat([e(m.cat[:, j]) for j, e in enumerate(self.cat)], -1)
        rep = self.rep(torch.cat([m.report * m.report_m[:, None], m.report_m[:, None]], -1))
        h = torch.cat([cat, m.num, self.pheno(m.pheno) * m.pheno_m[:, None], self.ctx(m.context), rep], -1)
        return self.mlp(h)


class HModule(nn.Module):
    def __init__(self, meta: ScreenMeta, bank: EvidenceBank | None, vocab: list[str], cfg: dict):
        super().__init__()
        d_t, d_col, h_e, p = cfg["d_t"], cfg["d_col"], cfg["h_e"], cfg["dropout"]
        self.cfg, self.vocab, self.meta, self.bank = dict(cfg), list(vocab), meta, bank
        self.src_dropout = cfg["src_dropout"]
        self.screen = ScreenEncoder(meta, d_t, d_col, p)
        self.type_emb = nn.Embedding(len(vocab) + 1, d_col)
        self.pair = _mlp(4 * d_col + meta.match.shape[-1] + 2 + 3, d_col, d_col, p)
        self.col_head = nn.Sequential(nn.LayerNorm(d_col), nn.Linear(d_col, (1 + N_LAYERS) * D_CELL))
        self.task_head = nn.Sequential(nn.LayerNorm(d_col), nn.Linear(d_col, N_READOUT * D_CELL))
        for head in (self.col_head, self.task_head):
            nn.init.zeros_(head[1].weight); nn.init.zeros_(head[1].bias)
        self.ev = nn.ModuleDict()
        if bank is not None:
            for s in SOURCES:
                self.ev[s] = nn.Sequential(nn.LayerNorm(bank.dim[s]), _mlp(bank.dim[s], h_e, D_CELL, p, zero_out=True))
        # per-call state
        self.ctab: dict | None = None
        self.row_genes: torch.Tensor | None = None
        self._col = self._task = self._ev = self._ev_pos = None
        self.enabled = True

    # ---- state
    def set_table(self, tab, row_genes: np.ndarray):
        self.ctab = column_table(tab, self.vocab)
        self.row_genes = torch.as_tensor(np.asarray(row_genes, np.int64), device=self.type_emb.weight.device)

    def clear(self):
        self.ctab = self.row_genes = None
        self._col = self._task = self._ev = self._ev_pos = None

    def prepare(self, cols: tuple[str, ...]):
        """Called per ensemble member with its post-preprocessing column order. The (small) encoders run in
        float32 with autocast off; hooks cast to Kumo's working dtype when adding."""
        with torch.autocast(device_type="cuda", enabled=False):
            self._prepare(cols)

    def _prepare(self, cols: tuple[str, ...]):
        ct, dev = self.ctab, self.type_emb.weight.device
        ix = np.array([ct["index"][c] for c in cols])
        tid = torch.as_tensor(ct["tid"][ix], device=dev)
        donor = ct["donor"][ix]; s = ct["s"]
        E = self.screen()                                                         # [S, d_col]
        v = self.type_emb(tid)                                                    # [C, d_col]
        dm = np.flatnonzero(donor >= 0)
        if len(dm):
            j = torch.as_tensor(donor[dm], device=dev)
            es = E[s].expand(len(dm), -1); ej = E[j]
            stats = torch.as_tensor(ct["stats"][ix][dm], device=dev)
            pin = torch.cat([ej, es, ej * es, (ej - es).abs(), self.meta.match[j, s],
                             self.meta.cos_pheno[j, s][:, None], self.meta.cos_ctx[j, s][:, None], stats], -1)
            v = v.index_add(0, torch.as_tensor(dm, device=dev), self.pair(pin))
        self._col = self.col_head(v).view(len(cols), 1 + N_LAYERS, D_CELL)          # [C, 7, D]
        self._task = self.task_head(E[s]).view(N_READOUT, D_CELL)                     # [K, D]
        self._ev, self._ev_pos = None, None
        if self.bank is not None and len(self.ev):
            evc = ct["ev"][ix]; pos = np.flatnonzero(evc >= 0)
            if len(pos):
                g = self.row_genes; vecs = []
                for p in pos:
                    src = SOURCES[evc[p]]
                    h = self.bank.have[src][g]
                    if self.training and self.src_dropout > 0:
                        h = h & (torch.rand(h.shape, device=dev) >= self.src_dropout)
                    x = self.bank.X[src][g].float()
                    vecs.append(self.ev[src](x) * h[:, None].to(x.dtype))
                self._ev = torch.stack(vecs, 1)                                       # [R, n_ev, D]
                self._ev_pos = torch.as_tensor(pos, device=dev)

    # ---- hooks
    def cell_hook(self, module, args, output):                                        # [.., R, C, D]
        if not self.enabled or self._col is None:
            return None
        output.add_(self._col[:, 0].to(output.dtype))
        if self._ev is not None:
            assert output.shape[-3] == self._ev.shape[0], (output.shape, self._ev.shape)
            output[..., self._ev_pos, :] += self._ev.to(output.dtype)
        return None

    def layer_hook(self, i):
        def pre(module, args, kwargs):                                                # key_value [.., R, K+C, D]
            if self.enabled and self._col is not None:
                kv = kwargs["key_value"]
                kv[..., N_READOUT:, :].add_(self._col[:, 1 + i].to(kv.dtype))
                if i == 0:
                    kv[..., :N_READOUT, :].add_(self._task.to(kv.dtype))
            return None
        return pre

    def attach(self, model):
        re_ = model.models["regression"].row_embedding
        assert len(re_.row_blocks) == N_LAYERS and int(re_.readout_token.size(-2)) == N_READOUT
        re_.cell_embedding.register_forward_hook(self.cell_hook)
        for i, blk in enumerate(re_.row_blocks):
            blk.register_forward_pre_hook(self.layer_hook(i), with_kwargs=True)


def make_callback_cls():
    from sdm import Stype
    from sdm.models.callback import Callback

    class HCallback(Callback):
        def __init__(self, hm: HModule):
            self.hm = hm
            self.seen: list[tuple[str, ...]] = []

        def on_context_preprocessing_end(self, model, x, y, related_tables):
            cols = tuple(x.columns[Stype.numerical])
            self.seen.append(cols)
            self.hm.prepare(cols)
            return x, y, related_tables

    return HCallback


# ----------------------------------------------------------------------------- forward / inference
def forward_train(model, hm, cb_cls, tab, dev, rec):
    hm.set_table(tab, np.concatenate([tab["anchor_genes"], tab["query_genes"]]))
    try:
        out = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(tab["ya"], dev),
                    x_query=K._tables(tab["Xq"], tab["names"], dev), recipe=rec, callbacks=[cb_cls(hm)])
    finally:
        hm.clear()
    q = out.numerical.float()
    return q[0] if q.dim() == 3 else q


@torch.no_grad()
def infer(model, hm, cb_cls, tab, dev, seed, rec, n_est=4, chunk=2048, ya=None):
    """Chunked inference; returns (mean residual, |q+p| hit score). ya overrides the context target."""
    out, absm = [], []
    y = tab["ya"] if ya is None else ya
    for i in range(0, len(tab["Xq"]), chunk):
        gen = torch.Generator(dev).manual_seed(int(seed) % (2 ** 63 - 1))
        qg = tab["query_genes"][i:i + chunk]
        hm.set_table(tab, np.concatenate([tab["anchor_genes"], qg]))
        try:
            with torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
                q = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(y, dev),
                          x_query=K._tables(tab["Xq"][i:i + chunk], tab["names"], dev), recipe=rec,
                          num_estimators=n_est, generator=gen, callbacks=[cb_cls(hm)]).numerical.float()
        finally:
            hm.clear()
        if q.dim() == 3:
            q = q.mean(0)
        off = torch.as_tensor(tab["pq"][i:i + chunk], dtype=torch.float32, device=q.device)
        out.append(q.mean(-1).cpu().numpy()); absm.append((q + off[:, None]).abs().mean(-1).cpu().numpy())
    return np.concatenate(out).astype(np.float32), np.concatenate(absm).astype(np.float32)


def new_h(dev, vocab, cfg, meta, bank):
    model, lmods = F.new_model(dev, "lora", int(cfg["lora_r"]))
    hm = HModule(meta, bank, vocab, cfg).to(dev)
    hm.attach(model)
    return model, lmods, hm


def load_h(path, dev, meta, bank):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, lmods, hm = new_h(dev, ck["vocab"], ck["cfg"], meta, bank)
    missing, unexpected = model.load_state_dict(ck["lora"], strict=False)
    want = [k for k in model.state_dict() if ".parametrizations.weight.0." in k]
    assert not unexpected and not any(k in missing for k in want), "LoRA load mismatch"
    hm.load_state_dict(ck["hm"])
    for p in list(model.parameters()) + list(hm.parameters()):
        p.requires_grad_(False)
    model.eval(); hm.eval()
    return model, hm, ck
