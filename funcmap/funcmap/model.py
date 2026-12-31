"""FuncMap = H, LoRA adapters plus a metadata and gene-evidence module on NVIDIA Kumo Tabular (large).

H predicts, for every query gene, a distribution of its standardised effect given the measured genes: 999 quantiles
(levels 0.001 to 0.999). Its mean is the predicted effect; its tails give the hit scores (see predict.py).
"""
from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .corpus import Episode

N_ESTIMATORS = 4          # ensemble members per forward pass, as in the published evaluation
CHUNK = 2048              # query genes per forward pass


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
    """State of H: `lora` and `hm` tensors and its configuration."""
    cfg: dict
    vocab: list
    lora: dict
    hm: dict

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "Weights":
        """From an in-memory training checkpoint (development and tests)."""
        return cls(cfg=ck["cfg"], vocab=ck["vocab"], lora=ck["lora"], hm=ck["hm"])


def load_bundle(folder: str | Path) -> tuple[Weights, dict]:
    """Read weights/config.json and funcmap_h.safetensors. Returns (H, config)."""
    from safetensors.torch import load_file
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    info = config["h"]
    groups: dict[str, dict] = {"lora": {}, "hm": {}}
    for name, value in load_file(str(folder / info["file"])).items():
        group, key = name.split("/", 1)
        groups[group][key] = value
    return Weights(cfg=info["cfg"], vocab=info["vocab"], lora=groups["lora"], hm=groups["hm"]), config


class Runner:
    """Builds the prior-screen table for one episode and runs H on it."""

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
    def predict_quantiles(self, w: Weights, infer_seed: int) -> np.ndarray:
        """H: 999 quantiles (levels 0.001..0.999) of every query gene's effect, standardised by the measured genes
        and in the corpus convention (positive = the gene promotes the readout). Shape [query genes, 999].

        The same forward pass, chunking and seeds as the effect prediction; the mean over the quantiles is the
        standardised predicted effect."""
        K, F = self.up.K, self.up.F
        model, hm = self._load(w)
        tab, dev, out = self.tab, self.dev, []
        for start in range(0, len(tab["Xq"]), CHUNK):
            rows = slice(start, min(start + CHUNK, len(tab["Xq"])))
            try:
                hm.set_table(tab, np.r_[tab["anchor_genes"], tab["query_genes"][rows]])
                with torch.amp.autocast("cuda", torch.float16, enabled=dev.startswith("cuda")):
                    q = model(x_context=K._tables(tab["Xa"], tab["names"], dev), y_context=K._ytab(tab["ya"], dev),
                              x_query=K._tables(tab["Xq"][rows], tab["names"], dev), recipe=self.recipe,
                              num_estimators=N_ESTIMATORS,
                              generator=torch.Generator(dev).manual_seed(int(infer_seed) % (2 ** 63 - 1)),
                              callbacks=[self.cb_cls(hm)]).numerical.float()
            finally:
                hm.clear()
            if q.dim() == 3:
                q = q.mean(0)
            prior = torch.as_tensor(np.nan_to_num(tab["pq"][rows]), dtype=torch.float32, device=q.device)
            out.append((q + prior[:, None]).cpu().numpy().astype(np.float32))
        self._free(model, hm)
        quantiles = np.concatenate(out)
        assert quantiles.shape == (len(tab["Xq"]), 999), quantiles.shape
        return quantiles
