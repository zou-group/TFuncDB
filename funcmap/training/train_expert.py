"""Train the E expert: a copy of H fine-tuned to rank enriched hits, with a bounded head on its latent.

    enriched score = sign * (prior + mean predicted quantile) of the fine-tuned copy  +  bound * tanh(f(z))
    f = LayerNorm(1024) -> Linear(1024, 64) -> GELU -> Linear(64, 1), output layer initialised to zero

Recipe of the published benchmark (final expert): bound 1.0; 200 steps; one source table per step with 200
measured genes and up to 128 query genes, hits over-sampled; pairwise logistic loss, enriched hit versus every
other query gene, weighted to undo the over-sampling; the LoRA adapters and the H module are updated together
with the head; warm-up 50 steps, then cosine decay to 10%.

Source tables come from screens that have directional hit calls (corpus/direction_v3_1), at least 260 genes,
and are not from Shifrut 2018 or Carnevale 2022 (two screens of these studies are the same experiment, so
both are left out as sources in every fold).

    python training/train_expert.py --study __none__ --h-checkpoint runs/refit/all_studies.pt --out runs/expert
    python training/train_expert.py --study "Arce 2025" --h-checkpoint runs/folds/Arce_2025.pt --out runs/expert

This file is a self-contained port of the scripts that trained the released expert. With the same checkpoint
and seed it draws the same tables in the same order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_h as TH  # noqa: E402  (activates the vendored modules)

H, F, K = TH.H, TH.F, TH.K
EXCLUDE_STUDIES = {"Shifrut 2018", "Carnevale 2022"}
HIT_CAP = 256
STEPS = 200


class BoundedHead(nn.Module):
    def __init__(self, bound: float):
        super().__init__()
        self.bound = float(bound)
        self.net = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, base):
        return base + self.bound * torch.tanh(self.net(z.float()).flatten())


def pair_loss(score, E, w):
    """Weighted logistic loss over (enriched, other) pairs of one table."""
    pos, neg = E == 1, E == 0
    if not pos.any() or not neg.any():
        return score.sum() * 0, False
    wp = (w[pos] / w[pos].sum())[:, None] * (w[neg] / w[neg].sum())[None, :]
    return (nn.functional.softplus(-(score[pos, None] - score[None, neg])) * wp).sum(), True


class ExpertRun(TH.Run):
    """The H training run object plus directional hit labels and hit-enriched training tables."""

    def __init__(self, a):
        a.variant = "H"
        super().__init__(a)
        self.ck = torch.load(a.h_checkpoint, map_location="cpu", weights_only=False)
        assert self.ck["study"] == a.study and self.ck["variant"] == "H", "the checkpoint is not the H of this fold"
        self.cfg = self.ck["cfg"]
        data = Path(os.environ["FUNCMAP_ASSETS"]) / "corpus"
        truth = data / "direction_v3_1"
        reg = pd.read_csv(truth / "direction_registry.csv")
        scr = pd.read_csv(data / "screens.csv")
        m = scr[["screen_id", "fai", "organism", "imode"]].merge(
            reg[["fai", "sid", "modality_sign", "eligible", "study_name"]], on="fai", how="left")
        # corpus screen -> (row of the label matrices, whether it has directional calls)
        self.v31 = {int(r.screen_id): (None if pd.isna(r.sid) else int(r.sid), bool(r.eligible) if pd.notna(r.eligible) else False)
                    for r in m.itertuples()}
        # sign that turns the corpus convention into "the perturbation increases the readout"
        self.ms = {int(r.screen_id): (int(r.modality_sign) if pd.notna(r.modality_sign)
                                      else (-1 if r.imode in ("CRISPRn", "CRISPRi") else 1)) for r in m.itertuples()}
        self.org = dict(zip(scr.screen_id, scr.organism))
        g = pd.read_csv(truth / "genes.csv")
        look = g.set_index(["legacy_feature_gid", "organism"]).gid
        self.look = look[~look.index.duplicated()]
        z = np.load(truth / "matrices.npz"); self.E31, self.D31 = z["E"], z["D"]
        self.gene = self.df.gene_id.to_numpy(np.int64)

    def labels31(self, s, rows):
        sid31, elig = self.v31.get(int(s), (None, False))
        if sid31 is None or not elig:
            return None
        org = self.org[int(s)]
        gid = self.look.reindex(pd.MultiIndex.from_arrays([self.gene[rows], np.repeat(org, len(rows))])).to_numpy()
        ok = np.isfinite(gid); gi = np.where(ok, gid, 0).astype(int)
        E = np.where(ok, self.E31[gi, sid31], np.nan); D = np.where(ok, self.D31[gi, sid31], np.nan)
        return E.astype(float), D.astype(float)

    def make_train_tab(self, s, rows, k, rng):
        perm = rng.permutation(rows); anchors = np.sort(perm[:k]); rest = perm[k:]
        h = self.hitlab[rest]; is_hit = np.isfinite(h) & (h == 1)
        hits, non = rest[is_hit], rest[~is_hit]
        nh = min(len(hits), HIT_CAP, self.a.q_max // 2)
        hsel = rng.choice(hits, nh, replace=False) if nh else hits[:0]
        nn_ = min(len(non), self.a.q_max - nh)
        nsel = rng.choice(non, nn_, replace=False) if nn_ else non[:0]
        query = np.sort(np.concatenate([hsel, nsel]))
        pi_h = nh / max(len(hits), 1); pi_n = nn_ / max(len(non), 1)
        hq = self.hitlab[query]; w = np.where(np.isfinite(hq) & (hq == 1), 1 / max(pi_h, 1e-9), 1 / max(pi_n, 1e-9))
        az, qz = TH._support_standardize(self.raw, anchors, query)
        elig = self.has_data & (self.study_of != self.study_of[s]); elig[s] = False
        tab = self.builder(self.route, self.df, s, anchors, query, az, self.canon, self.cat, K.BETA_TRAIN[k], elig,
                           int(rng.integers(1 << 30)), 2048, self.hit, self.hitobs)
        return tab, qz, query, w.astype(np.float32)

    def load_model(self):
        model, lmods, hm = H.new_h(self.dev, self.ck["vocab"], self.cfg, self.meta, self.bank)
        missing, unexpected = model.load_state_dict(self.ck["lora"], strict=False)
        want = [k for k in model.state_dict() if ".parametrizations.weight.0." in k]
        assert not unexpected and not any(k in missing for k in want), "LoRA load mismatch"
        hm.load_state_dict(self.ck["hm"])
        return model, lmods, hm

    def sources(self):
        return [s for s in sorted(self.train_by)
                if self.study_of[s] not in EXCLUDE_STUDIES and self.v31.get(int(s), (None, False))[1]
                and len(self.train_by[s]) >= 260]

    def source_stream(self, n_tables: int):
        rng = np.random.default_rng(TH._seed_from(self.fold, 0, "joint-gradients-tables"))
        screens = self.sources()
        done = 0
        while done < n_tables:
            s = int(rng.choice(screens))
            tab, qz, query, w = self.make_train_tab(s, self.train_by[s], 200, rng)
            if tab is None:
                continue
            E, D = self.labels31(s, query)
            valid = np.isfinite(qz) & tab["covered"]
            known = valid & np.isfinite(E) & np.isfinite(D)
            if not valid.any():
                continue
            yield done, s, tab, query, w, E, known
            done += 1


def train_expert(run: ExpertRun, bound: float, steps: int = STEPS):
    torch.manual_seed(TH._seed_from(run.fold, 0, "joint-gradients-init") % (2 ** 31))
    model, lmods, hm = run.load_model()
    head = BoundedHead(bound).to(run.dev)
    shared = [p for p in list(hm.parameters()) + [p for m in lmods for p in m.parameters()] if p.requires_grad]
    hp = list(head.parameters())
    opt = torch.optim.AdamW([
        dict(params=list(hm.parameters()), lr=run.cfg["lr_new"], weight_decay=run.cfg["wd_new"]),
        dict(params=[p for m in lmods for p in m.parameters()], lr=run.cfg["lr_lora"], weight_decay=0.0),
        dict(params=hp, lr=1e-3, weight_decay=0.01),
    ])
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    hooked: list[torch.Tensor] = []
    handle = model.models["regression"].icl_block.head.register_forward_pre_hook(lambda _m, a: hooked.append(a[0]))
    trace, active, start = [], 0, time.time()
    try:
        for done, s, tab, query, w, E, known in run.source_stream(steps):
            model.train(); hm.train(); head.train(); opt.zero_grad(set_to_none=True); hooked.clear()
            warm = min(1.0, (done + 1) / 50); prog = max(0, done - 50) / max(1, steps - 50)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * warm * (0.1 + 0.9 * (1 + math.cos(math.pi * prog)) / 2)
            with torch.amp.autocast("cuda", torch.bfloat16):
                q = H.forward_train(model, hm, run.cb_cls, tab, run.dev, F.recipe_shuffle(True))
            assert len(hooked) == 1, len(hooked)
            latent = hooked[0].reshape(-1, 1024)
            assert len(latent) == len(query)
            base = run.ms[s] * (torch.as_tensor(np.nan_to_num(tab["pq"]), dtype=torch.float32, device=run.dev) + q.float().mean(-1))
            score = head(latent, base)
            ix = torch.as_tensor(known, device=run.dev)
            loss, ok = pair_loss(score[ix], torch.as_tensor(E[known], device=run.dev), torch.as_tensor(w[known], device=run.dev))
            assert torch.isfinite(loss)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(shared + hp, 1.0, error_if_nonfinite=True)
            opt.step()
            active += int(ok)
            if done % 20 == 0 or done == steps - 1:
                trace.append(dict(step=done + 1, screen=s, loss=float(loss.detach()), gradient=float(norm),
                                  enriched=int(np.nansum(E[known])), elapsed=time.time() - start))
                print("expert", run.a.study, trace[-1], flush=True)
            del q, latent, base, score, loss
    finally:
        handle.remove()
    return model.eval(), hm.eval(), head.eval(), dict(steps=steps, active_tables=active, trace=trace, seconds=time.time() - start)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default="__none__", help='held-out study of the H checkpoint (a benchmark fold); default: the all-studies model')
    ap.add_argument("--h-checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bound", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = "all_studies" if a.study == "__none__" else K.safe(a.study)
    destination = out / f"{name}_expert.pt"
    assert not destination.exists(), f"already complete: {destination}"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    run = ExpertRun(argparse.Namespace(study=a.study, seed=0, variant="H", q_max=128, val_q=4096,
                                       refit_from=str(a.h_checkpoint) if a.study == "__none__" else "",
                                       h_checkpoint=a.h_checkpoint))
    sources = run.sources()
    studies = sorted({str(run.study_of[s]) for s in sources})
    print(f"expert sources: {len(sources)} screens from {len(studies)} studies", flush=True)
    model, hm, head, audit = train_expert(run, a.bound, a.steps)
    sha = hashlib.sha256(Path(a.h_checkpoint).read_bytes()).hexdigest()
    tmp = destination.with_suffix(".tmp")
    torch.save(dict(head=head.state_dict(), hm=hm.state_dict(), bound=a.bound, steps=a.steps,
                    lora={k: v.detach().cpu() for k, v in model.state_dict().items() if ".parametrizations.weight.0." in k},
                    cfg=run.cfg, vocab=run.ck["vocab"], source_checkpoint_sha256=sha, source_screens=sources,
                    source_studies=studies, deployment=a.study == "__none__"), tmp)
    tmp.replace(destination)
    (out / f"{name}_expert.json").write_text(json.dumps(dict(
        status="complete", study=a.study, bound=a.bound, steps=a.steps, source_H_sha256=sha, n_source_screens=len(sources),
        source_studies=studies, fit=audit, gpu=torch.cuda.get_device_name(),
        peak_cuda_GB=torch.cuda.max_memory_allocated() / 2 ** 30), indent=2) + "\n")
    print("wrote", destination, flush=True)


if __name__ == "__main__":
    main()
