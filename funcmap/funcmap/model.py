"""FuncMap = H (effect model) + E expert (enriched-hit model), both adapters on NVIDIA Kumo Tabular (large).

H       LoRA adapters on every attention block of the pretrained in-context model, plus the H module that encodes
        screen metadata and gene evidence. Predicts a distribution of the standardised effect of every query gene
        given the measured genes; its mean is the predicted effect.
Expert  a copy of H whose adapters were fine-tuned to rank enriched hits, with a small head on the 1,024-d latent:
            enriched score = sign * predicted effect of the copy (standardised) + bound * tanh(f(latent))
        where sign turns the model's internal convention into "the perturbation increases the readout".

Both are run on the same table of prior-screen features, built once per prediction.
"""
from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .corpus import Episode

N_ESTIMATORS = 4          # ensemble members per forward pass, as in the published evaluation
CHUNK = 2048              # query genes per forward pass


class BoundedHead(nn.Module):
    def __init__(self, bound: float):
        super().__init__()
        self.bound = float(bound)
        self.net = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, z):
        return self.bound * torch.tanh(self.net(z.float()).flatten())


def seed_from(*parts) -> int:
    """A stable 62-bit seed from text parts (independent of Python's hash randomisation)."""
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)


def beta_for(k: int, table: dict) -> float:
    """Weight of measured-gene concordance in the prior-screen weighting, by number of measured genes.

    The published folds chose this value per fold on inner validation; the release uses the values the model
    was trained with, taking the entry whose K is nearest on a log scale.
    """
    ks = sorted(int(x) for x in table)
    best = min(ks, key=lambda x: abs(np.log(x) - np.log(max(int(k), 1))))
    return float(table[str(best)])


@dataclass
class Weights:
    """State of one adapted model: `lora` and `hm` tensors, its configuration, and (expert only) the head."""
    cfg: dict
    vocab: list
    lora: dict
    hm: dict
    head: dict | None = None
    bound: float | None = None

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "Weights":
        """From an in-memory training checkpoint (development and tests)."""
        return cls(cfg=ck["cfg"], vocab=ck["vocab"], lora=ck["lora"], hm=ck["hm"], head=ck.get("head"),
                   bound=ck.get("bound"))


def load_bundle(folder: str | Path) -> tuple[Weights, Weights, dict]:
    """Read weights/config.json and the two safetensors files. Returns (H, expert, config)."""
    from safetensors.torch import load_file
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    out = []
    for part in ("h", "expert"):
        info = config[part]
        tensors = load_file(str(folder / info["file"]))
        groups: dict[str, dict] = {"lora": {}, "hm": {}, "head": {}}
        for name, value in tensors.items():
            group, key = name.split("/", 1)
            groups[group][key] = value
        out.append(Weights(cfg=info["cfg"], vocab=info["vocab"], lora=groups["lora"], hm=groups["hm"],
                           head=groups["head"] or None, bound=info.get("bound")))
    return out[0], out[1], config


class Runner:
    """Builds the prior-screen table for one episode and runs H and the expert on it."""

    def __init__(self, episode: Episode, device: str = "cuda"):
        self.ep, self.dev = episode, device
        up = episode.corpus.up
        self.up = up
        if device.startswith("cuda"):
            up.kumo_arm._disable_unsupported_triton()
        self.bank = up.H.EvidenceBank(device)
        self.builder = up.H.HTableBuilder(episode.scr, episode.phf, self.bank)
        self.cb_cls = up.H.make_callback_cls()
        self.recipe = up.F.recipe_shuffle(False)
        self.tab = None

    def build_table(self, beta: float, table_seed: int):
        ep = self.ep
        z, self.mu, self.sd = ep.standardised_anchors()
        canon = ep.scr.canon.astype(str).to_numpy(); cats = ep.scr.category.astype(str).to_numpy()
        tab = self.builder(ep.route, ep.thin, ep.screen, ep.anchor_rows, ep.query_rows, z, canon, cats, float(beta),
                           ep.elig, int(table_seed), None, ep.hit, ep.hitobs)
        if tab is None:
            raise ValueError("the measured genes cannot anchor a prediction: at least 8 finite values with at "
                             "least 3 distinct values are needed, and at least one prior screen must be usable")
        if len(tab["Xa"]) != len(ep.anchor_rows) or len(tab["Xq"]) != len(ep.query_rows):
            raise ValueError("the table dropped rows; reduce the number of measured genes")
        self.tab = tab
        return tab

    def _load(self, w: Weights):
        H = self.up.H
        model, _lmods, hm = H.new_h(self.dev, w.vocab, w.cfg, self.ep.screen_meta, self.bank)
        missing, unexpected = model.load_state_dict(w.lora, strict=False)
        want = [k for k in model.state_dict() if ".parametrizations.weight.0." in k]
        if unexpected or any(k in missing for k in want):
            raise RuntimeError("adapter weights do not match the base model (wrong base-model revision?)")
        hm.load_state_dict(w.hm)
        for p in list(model.parameters()) + list(hm.parameters()):
            p.requires_grad_(False)
        return model.eval(), hm.eval()

    @staticmethod
    def _free(*objects):
        del objects
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def predict_effect(self, w: Weights, infer_seed: int) -> np.ndarray:
        """H: predicted value of every query gene in the units and convention of the anchor values."""
        model, hm = self._load(w)
        mean, _ = self.up.H.infer(model, hm, self.cb_cls, self.tab, self.dev, int(infer_seed), self.recipe,
                                  n_est=N_ESTIMATORS, chunk=CHUNK)
        self._free(model, hm)
        return (self.tab["pq"] + mean) * self.sd + self.mu

    @torch.no_grad()
    def predict_enriched(self, w: Weights, infer_seed: int, modality_sign: int) -> np.ndarray:
        """Expert: enriched score of every query gene (standardised units, perturbation convention)."""
        K, F = self.up.K, self.up.F
        model, hm = self._load(w)
        head = BoundedHead(w.bound).to(self.dev)
        head.load_state_dict(w.head); head.eval()
        tab, dev, out = self.tab, self.dev, []
        hooked: list[torch.Tensor] = []
        handle = model.models["regression"].icl_block.head.register_forward_pre_hook(
            lambda _m, a: hooked.append(a[0].detach()))
        try:
            for start in range(0, len(tab["Xq"]), CHUNK):
                rows = slice(start, min(start + CHUNK, len(tab["Xq"])))
                xq = tab["Xq"][rows]; n = len(xq); hooked.clear()
                try:
                    hm.set_table(tab, np.r_[tab["anchor_genes"], tab["query_genes"][rows]])
                    with torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
                        q = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(tab["ya"], dev),
                                  x_query=K._tables(xq, tab["names"], dev), recipe=F.recipe_shuffle(False),
                                  num_estimators=N_ESTIMATORS,
                                  generator=torch.Generator(dev).manual_seed(int(infer_seed) % (2 ** 63 - 1)),
                                  callbacks=[self.cb_cls(hm)]).numerical.float()
                finally:
                    hm.clear()
                if q.dim() == 3:
                    q = q.mean(0)
                latent = torch.cat([v.reshape(-1, n, 1024) for v in hooked], 0).float()
                assert latent.shape == (N_ESTIMATORS, n, 1024), latent.shape
                prior = torch.as_tensor(np.nan_to_num(tab["pq"][rows]), dtype=torch.float32, device=dev)
                base = modality_sign * (q + prior[:, None]).mean(-1)
                bonus = head(latent.reshape(-1, 1024)).reshape(N_ESTIMATORS, n).mean(0)
                out.append((base + bonus).cpu().numpy().astype(np.float32))
        finally:
            handle.remove()
        self._free(model, hm, head)
        return np.concatenate(out)
