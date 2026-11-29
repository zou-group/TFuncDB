"""Train H: LoRA adapters on NVIDIA Kumo Tabular (large) plus the H module (screen metadata and gene evidence).

Most users should run training/train.py, which calls this script twice and then exports the weights.

The model on every study of the database (stages 1 and 2 of training/train.py):
    python training/train_h.py --out runs/                                                    # select
    python training/train_h.py --out runs/ --refit-from runs/select/all_studies.done.json     # refit
  "select" holds 15% of the studies back (inner validation). A 16-configuration fractional-factorial search
  (300 steps each) picks three finalists, which train for up to 2,000 steps; the checkpoint with the best
  inner-validation Spearman whose hit AUROC is within 0.005 of the untrained model is kept. "refit" trains on
  every study with the selected configuration and learning-rate schedule and stops at the selected step.

One fold of the paper's benchmark (one study held out, the published recipe):
    python training/train_h.py --study "Arce 2025" --out runs/
  The held-out study and the inner-validation studies are excluded from training targets and from prior-screen
  data. There is no refit.

An interrupted run can be started again with the same command: finished configurations are read back from
<name>.resume.pt in the output folder.

Needs FUNCMAP_ASSETS (the assets folder) and a GPU with 80 GB of memory at the default --q-max 512.
"""
from __future__ import annotations
# Derived from the script that trained the published folds (sha256 below); the differences are the import
# lines and the no-held-out-study mode.
SOURCE_SHA256 = "1e6e95ed0d2c876a8a2e8e3276f71a240bc2d5f0aa3fdb64e45caeb967573feb"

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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from funcmap._upstream import activate  # noqa: E402
activate(os.environ["FUNCMAP_ASSETS"])      # puts the vendored research modules on sys.path
import hmodel as H  # noqa: E402
import fullid as F  # noqa: E402
import kumo_ft as K  # noqa: E402
import kumo_arm  # noqa: E402
import train_sgsa_rung1 as R1  # noqa: E402
import train_sgsa_rung3 as R3  # noqa: E402
from anchor_rerouting import AnchorScreenRerouter  # noqa: E402
from train_anchor_hybrid import _seed_from, _support_standardize, _screen_rows  # noqa: E402
from train_funcmap2 import load, split  # noqa: E402

KDIST = {"uniform": (10, 50, 200, 1000), "w200": (50, 200, 200, 1000)}
FACTORS = [   # (name, (low, high)); a design row picks one level per factor
    ("enc", ((64, 128), (256, 256))),       # (d_t, d_col)
    ("h_e", (256, 1024)),
    ("dropout", (0.1, 0.3)),
    ("src_dropout", (0.1, 0.3)),
    ("wd_new", (0.01, 0.1)),
    ("lora_r", (8, 32)),
    ("lr_lora", (1e-4, 3e-4)),
    ("lr_new", (3e-4, 1e-3)),
    ("kdist", ("uniform", "w200")),
]
N_CONFIGS = 16


def design():
    """2^(9-5) two-level fractional factorial, 16 runs, resolution III: every factor balanced (8/8) and all
    main-effect columns mutually orthogonal. Base factors A-D full factorial; E=ABC, F=ABD, G=ACD, H=BCD, J=AB."""
    rows = []
    for i in range(16):
        A, B, C, D = [1 if (i >> k) & 1 else -1 for k in range(4)]
        rows.append([A, B, C, D, A * B * C, A * B * D, A * C * D, B * C * D, A * B])
    return np.array(rows)


def sobol_configs():   # name kept for callers; returns the fractional-factorial configurations
    out = []
    for row in design():
        c = {}
        for (name, lv), u in zip(FACTORS, row):
            v = lv[int(u > 0)]
            if name == "enc":
                c["d_t"], c["d_col"] = v
            else:
                c[name] = v
        out.append(c)
    return out


def cfg_id(c):
    return "_".join(f"{k}{v}" for k, v in sorted(c.items()))


class Run:
    def __init__(self, a):
        self.a = a
        self.dev = "cuda"
        assert torch.cuda.is_available(), "GPU required"
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
        kumo_arm._disable_unsupported_triton()
        df, sz, _, external, phf, _, scr, fmask = load()
        kumo_arm.GENE_FEAT = (external, fmask)
        self.df = df
        fold = "study:" + a.study; self.fold = fold
        folds = pd.read_csv(R1.DATA / "folds.csv")
        if a.study == "__none__":
            outer_fit, test = np.arange(len(df)), np.array([], dtype=np.int64)
        else:
            assert not a.refit_from, "--refit-from is for the all-studies model"
            outer_fit, test, _ = split(df, scr, folds, "3_study_out", fold, a.seed)
        fit_by = _screen_rows(df, outer_fit)
        train_by, val_by = R3.inner_studies(scr, fit_by, fold, a.seed)
        self.inner_val_studies = sorted({str(x) for x in scr.set_index("screen_id").study.loc[sorted(val_by)]})
        if a.refit_from:
            train_by = dict(fit_by)
        self.train_by = {s: r for s, r in train_by.items() if len(r) >= 70}
        self.val_by = val_by
        train_rows = np.sort(np.concatenate(list(self.train_by.values())))
        ctx, obs, hit, hitobs = R1.build_context(df, sz, scr, phf, external, fmask, train_rows,
                                                 _seed_from(fold, a.seed, "fullid-context"))
        self.held_screens = sorted(set(df.screen_id.to_numpy()[test]) | (set() if a.refit_from else set(val_by)))
        self.train_studies = sorted({str(x) for x in scr.set_index("screen_id").study.loc[sorted(self.train_by)]})
        assert not obs[:, self.held_screens].any(), "held-out or inner-validation study leaked into donors"
        self.hit = hit.cpu().numpy() if torch.is_tensor(hit) else np.asarray(hit)
        self.hitobs = hitobs.cpu().numpy() if torch.is_tensor(hitobs) else np.asarray(hitobs)
        self.route = AnchorScreenRerouter(ctx, tau=0.1)
        ss = scr.sort_values("screen_id")
        self.canon, self.cat = ss.canon.astype(str).to_numpy(), ss.category.astype(str).to_numpy()
        self.study_of = ss.study.astype(str).to_numpy()
        self.raw = df.unified_signed.to_numpy(np.float32)
        self.hitlab = df.hit.to_numpy(np.float32)
        self.has_data = obs.any(0)
        self.meta = H.ScreenMeta(self.dev)
        self.perm = None
        if a.variant == "Hnoev":
            self.bank = None
        else:
            if a.variant == "Hperm":
                n = int(np.load(H.PIE / "cache_sources.npz")["genes"].shape[0])
                self.perm = np.random.default_rng(_seed_from(fold, a.seed, "hperm")).permutation(n)
            self.bank = H.EvidenceBank(self.dev, perm=self.perm)
        self.builder = H.HTableBuilder(scr, phf, self.bank)
        self.cb_cls = H.make_callback_cls()
        self.level = torch.linspace(.001, .999, 999, device=self.dev)
        vr = np.random.default_rng(_seed_from(fold, a.seed, "fullid-validation"))   # same episodes as F-series
        self.validation = []
        for s in sorted(val_by):
            rows = val_by[s]
            if len(rows) >= 200 + 20:
                tab, qz, q = self.make_tab(s, rows, 200, vr, q_max=a.val_q)
                if tab is not None:
                    self.validation.append((s, tab, qz, self.hitlab[q]))
        assert self.validation, "no inner-validation episodes"
        self.v0 = None
        print(f"[setup] {a.study} {a.variant} train screens {len(self.train_by)} val screens {len(self.validation)} "
              f"val studies {sorted(set(self.study_of[list(val_by)]))}", flush=True)

    def make_tab(self, s, rows, k, rng, q_max):
        perm = rng.permutation(rows)
        anchors, query = np.sort(perm[:k]), np.sort(perm[k:k + q_max])
        az, qz = _support_standardize(self.raw, anchors, query)
        elig = self.has_data & (self.study_of != self.study_of[s]); elig[s] = False
        tab = self.builder(self.route, self.df, s, anchors, query, az, self.canon, self.cat, K.BETA_TRAIN[k],
                           elig, int(rng.integers(1 << 30)), 2048, self.hit, self.hitobs)
        return tab, qz, query

    def validate(self, model, hm):
        model.eval(); hm.eval(); recs = []
        rec = F.recipe_shuffle(False)
        for s, tab, qz, hq in self.validation:
            mean, absm = H.infer(model, hm, self.cb_cls, tab, self.dev, 17, rec, n_est=1)
            pred = tab["pq"] + mean
            ok = np.isfinite(pred) & np.isfinite(qz) & tab["covered"]
            rho = spearmanr(pred[ok], qz[ok]).statistic if ok.sum() >= 10 else np.nan
            okh = ok & np.isfinite(hq)
            auc = roc_auc_score(hq[okh], absm[okh]) if okh.sum() >= 10 and np.unique(hq[okh]).size == 2 else np.nan
            recs.append((self.study_of[s], rho, auc))
        d = pd.DataFrame(recs, columns=["study", "rho", "auc"]).groupby("study").mean()
        return float(d.rho.mean()), float(d.auc.mean())

    def vocab(self):
        s0 = next(s for s in sorted(self.train_by) if len(self.train_by[s]) >= 400)
        tab0, _, _ = self.make_tab(s0, self.train_by[s0], 200, np.random.default_rng(0), self.a.q_max)
        return K.type_vocab(tab0["names"])

    def train_config(self, cfg, steps, tag, patience=None, eval_every=None, stop_at=None):
        a, dev = self.a, self.dev
        seed = _seed_from(self.fold, a.seed, f"hrich|{a.variant}|{cfg_id(cfg)}")
        torch.manual_seed(seed % (2 ** 31)); rng = np.random.default_rng(seed)
        vocab = self.vocab()
        model, lmods, hm = H.new_h(dev, vocab, cfg, self.meta, self.bank)
        groups = [dict(params=list(hm.parameters()), lr=cfg["lr_new"], weight_decay=cfg["wd_new"]),
                  dict(params=[p for m in lmods for p in m.parameters()], lr=cfg["lr_lora"], weight_decay=0.0)]
        opt = torch.optim.AdamW(groups)
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
        params = [p for g in opt.param_groups for p in g["params"]]
        rec = F.recipe_shuffle(True)
        if self.v0 is None:                     # zero-init => identical step-0 model for every config
            self.v0 = self.validate(model, hm)
        v0 = self.v0
        hist = [dict(step=0, rho=v0[0], auc=v0[1])]
        print(f"[{tag}] step 0 val rho={v0[0]:.5f} auc={v0[1]:.5f}", flush=True)
        best = dict(step=0, rho=v0[0], auc=v0[1]); best_state = self.state(model, hm, cfg)
        best_raw = dict(best)
        stale = 0; losses = []; t0 = time.time()
        screens = sorted(self.train_by); done = 0
        ee = eval_every or a.eval_every
        while done < steps:
            s = int(rng.choice(screens)); rows = self.train_by[s]
            ks = [k for k in KDIST[cfg["kdist"]] if k <= len(rows) - 60]
            if not ks:
                continue
            k = int(rng.choice(ks))
            tab, qz, _ = self.make_tab(s, rows, k, rng, a.q_max)
            if tab is None:
                continue
            valid = torch.as_tensor(np.isfinite(qz) & tab["covered"], device=dev)
            if not valid.any():
                continue
            warm = min(1., (done + 1) / max(1, a.warmup)); prog = max(0., done - a.warmup) / max(1, steps - a.warmup)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * warm * (.1 + .9 * (1 + math.cos(math.pi * prog)) / 2)
            model.train(); hm.train(); opt.zero_grad(set_to_none=True)
            target = torch.as_tensor(np.nan_to_num(qz - tab["pq"]), dtype=torch.float32, device=dev)
            with torch.amp.autocast("cuda", torch.bfloat16):
                q = H.forward_train(model, hm, self.cb_cls, tab, dev, rec)
            diff = target[:, None] - q
            loss = torch.maximum(self.level * diff, (self.level - 1) * diff)[valid].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step(); done += 1; losses.append(float(loss.detach()))
            if done % 25 == 0:
                print(f"[{tag}] step {done} loss={np.mean(losses[-25:]):.5f} grad={float(gn):.3f} "
                      f"{(time.time() - t0) / done:.2f}s/step mem={torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
            if stop_at and done == stop_at:
                best = dict(step=done, rho=float("nan"), auc=float("nan"), loss=float(np.mean(losses[-100:])))
                best_state = self.state(model, hm, cfg)
                print(f"[{tag}] stopped at the selected step {done}", flush=True); break
            if done % ee == 0 or done == steps:
                v = self.validate(model, hm); hist.append(dict(step=done, rho=v[0], auc=v[1], loss=float(np.mean(losses[-100:]))))
                print(f"[{tag}] step {done} val rho={v[0]:.5f} auc={v[1]:.5f}", flush=True)
                if v[0] > best_raw["rho"] + 1e-5:
                    best_raw = dict(step=done, rho=v[0], auc=v[1]); stale = 0
                else:
                    stale += 1
                if v[0] > best["rho"] + 1e-5 and (np.isnan(v0[1]) or v[1] >= v0[1] - 0.005):
                    best = dict(step=done, rho=v[0], auc=v[1])
                    best_state = self.state(model, hm, cfg)
                if patience and done >= a.min_steps and stale >= patience:
                    print(f"[{tag}] early stop at {done}", flush=True); break
        out = dict(cfg=cfg, cfg_id=cfg_id(cfg), step0=hist[0], best=best, best_raw=best_raw, history=hist, steps_run=done,
                   sec_per_step=(time.time() - t0) / max(done, 1), peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   n_new_params=int(sum(p.numel() for p in hm.parameters())),
                   guard_auc_ok=bool(np.isnan(v0[1]) or best["auc"] >= v0[1] - 0.005),
                   state=best_state, vocab=vocab)
        del model, hm, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        return out

    def state(self, model, hm, cfg):
        return dict(hm={k: v.detach().cpu().clone() for k, v in hm.state_dict().items()}, lora=K.lora_state(model))


def _resume_args(a):
    return json.loads(json.dumps(vars(a), default=str))


def _resume_load(out, tag, a, grid):
    """Configurations finished by an earlier, preempted attempt of this run (same arguments).

    Every configuration trains from its own seed and a fresh model, so a finished one is reused as is.
    Stage-1 results are scores only; stage-2 results carry the best weights.
    """
    path, old, s1, s2, attempts = out / f"{tag}.resume.pt", out / f"{tag}.progress.json", [], [], []
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=False)
        if d["args"] == _resume_args(a) and d["source_sha256"] == SOURCE_SHA256:
            s1, s2, attempts = d["stage1"], d["stage2"], d["attempts"]
    elif old.exists():                      # an attempt made before resume files were written: scores only
        try:
            d = json.loads(old.read_text())
        except json.JSONDecodeError:
            d = None
        if d and d["args"] == _resume_args(a) and d["study"] == a.study and d["variant"] == a.variant:
            s1 = d["stage1"]
            attempts = [dict(note="stage-1 scores taken from the progress file of an earlier attempt",
                             sha256=hashlib.sha256(old.read_bytes()).hexdigest())]
    for i, r in enumerate(s1):
        assert r["cfg_id"] == cfg_id(grid[i]) and r["steps_run"] == a.stage1_steps, ("resume mismatch", i)
        r["cfg"] = grid[i]
    attempts = attempts + [dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), host=os.uname().nodename,
                                job=os.environ.get("SLURM_JOB_ID"), restart=os.environ.get("SLURM_RESTART_COUNT"),
                                gpu=torch.cuda.get_device_name(0), reused_stage1=len(s1), reused_stage2=len(s2))]
    print(f"[resume] reusing {len(s1)} stage-1 and {len(s2)} stage-2 configurations", flush=True)
    return s1, s2, attempts


def _resume_save(out, tag, a, stage1, stage2, attempts):
    path = out / f"{tag}.resume.pt"; tmp = out / f"{tag}.resume.tmp"
    torch.save(dict(args=_resume_args(a), source_sha256=SOURCE_SHA256, stage1=stage1, stage2=stage2,
                    attempts=attempts), tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", default="__none__", help="held-out study (a benchmark fold); default: no study held out")
    p.add_argument("--variant", choices=["H", "Hperm", "Hnoev"], default="H")
    p.add_argument("--out", required=True); p.add_argument("--fixed-cfg-from", default="")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--q-max", type=int, default=512)
    p.add_argument("--val-q", type=int, default=4096); p.add_argument("--stage1-steps", type=int, default=300)
    p.add_argument("--stage2-steps", type=int, default=2000); p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--patience", type=int, default=6); p.add_argument("--min-steps", type=int, default=500)
    p.add_argument("--warmup", type=int, default=200); p.add_argument("--top", type=int, default=3)
    p.add_argument("--smoke-steps", type=int, default=0); p.add_argument("--smoke-cfg", default="")
    p.add_argument("--refit-from", default="", help="done.json of the select stage; trains on every study")
    a = p.parse_args()
    assert a.variant == "H"
    deploy = a.study == "__none__"
    out = Path(a.out) / (("refit" if a.refit_from else "select") if deploy else "folds"); out.mkdir(parents=True, exist_ok=True)
    tag = "all_studies" if deploy else K.safe(a.study); done_flag = out / f"{tag}.done.json"
    assert not done_flag.exists(), f"already complete: {done_flag}"
    run = Run(a)
    log = dict(study=a.study, variant=a.variant, args=vars(a), stage1=[], stage2=[],
               perm_sha=None if run.perm is None else hashlib.sha256(run.perm.tobytes()).hexdigest())
    grid = sobol_configs()
    if a.smoke_steps:
        idx = [int(i) for i in a.smoke_cfg.split(":")] if a.smoke_cfg else [0]
        for i in idx:
            r = run.train_config(grid[i], a.smoke_steps, f"smoke {a.variant} cfg{i}", eval_every=a.smoke_steps)
            log["stage1"].append({k: v for k, v in r.items() if k not in ("state",)})
        (out / f"{tag}.smoke.json").write_text(json.dumps(log, indent=1, default=str)); return
    kept1, kept2, done2, attempts = [], [], [], []
    if a.refit_from:
        src = json.loads(Path(a.refit_from).read_text())
        assert deploy and src["study"] == "__none__" and src["variant"] == "H", "--refit-from needs the done.json of an all-studies select stage"
        assert src["args"]["seed"] == a.seed, "--seed differs from the select stage"
        for key in ("stage2_steps", "warmup", "q_max"):
            if getattr(a, key) != src["args"][key]:
                print(f"[refit] --{key.replace('_', '-')} taken from the select stage: {src['args'][key]}", flush=True)
            setattr(a, key, src["args"][key])
        stop = int(src["selected"]["best"]["step"]); c = src["selected"]["cfg"]
        if stop == 0:
            print("[refit] the select stage kept the untrained model: no configuration beat it on inner validation. "
                  "Nothing to train; the untrained adapters are written as the refit checkpoint.", flush=True)
        best = run.train_config(c, a.stage2_steps if stop else 0, f"refit {cfg_id(c)}", eval_every=10 ** 9, stop_at=stop)
        assert best["steps_run"] == stop and best["best"]["step"] == stop, (best["steps_run"], stop)
        log["stage2"].append({k: v for k, v in best.items() if k not in ("state",)})
        log["refit_from"] = dict(path=a.refit_from, sha256=hashlib.sha256(Path(a.refit_from).read_bytes()).hexdigest(),
                                 checkpoint_sha256=src["selected"]["sha256"], inner_val=src["selected"]["best"])
        finalists = []
    elif a.variant == "H":
        kept1, kept2, attempts = _resume_load(out, tag, a, grid)
        log["attempts"] = attempts
        if kept1:
            log["stage1"] = list(kept1); run.v0 = (kept1[0]["step0"]["rho"], kept1[0]["step0"]["auc"])
        for i, c in enumerate(grid):
            if i < len(kept1):
                continue
            _resume_save(out, tag, a, log["stage1"], kept2, attempts)
            r = run.train_config(c, a.stage1_steps, f"s1 cfg{i}", eval_every=a.stage1_steps)   # eval at end only
            log["stage1"].append({k: v for k, v in r.items() if k not in ("state",)})
            (out / f"{tag}.progress.json").write_text(json.dumps(log, indent=1, default=str))
        _resume_save(out, tag, a, log["stage1"], kept2, attempts)
        ranked = sorted(log["stage1"], key=lambda r: -r["best"]["rho"])
        finalists = [r["cfg"] for r in ranked][:a.top]
    else:
        src = json.loads(Path(a.fixed_cfg_from).read_text())
        assert src["study"] == a.study and src["variant"] == "H"
        finalists = [src["selected"]["cfg"]]
        log["fixed_cfg_from"] = a.fixed_cfg_from
    best = best if a.refit_from else None
    for j, c in enumerate(finalists):
        if j < len(kept2) and kept2[j]["cfg_id"] == cfg_id(c):
            r = kept2[j]; print(f"[resume] stage-2 finalist {j} reused: {cfg_id(c)}", flush=True)
        else:
            kept2 = kept2[:j]
            r = run.train_config(c, a.stage2_steps, f"s2 {a.variant} {cfg_id(c)}", patience=a.patience)
        done2.append(r)
        if not a.refit_from:
            _resume_save(out, tag, a, log["stage1"], done2, attempts)
        log["stage2"].append({k: v for k, v in r.items() if k not in ("state",)})
        (out / f"{tag}.progress.json").write_text(json.dumps(log, indent=1, default=str))
        assert r["guard_auc_ok"]
        if best is None or r["best"]["rho"] > best["best"]["rho"]:
            best = r
    if best["best"]["step"] == 0:
        log["note"] = "no trained checkpoint beat the frozen step-0 reference under the AUROC guard; step-0 state kept"
    ck = dict(variant=a.variant, study=a.study, cfg=best["cfg"], vocab=best["vocab"], inner_val=best["best"],
              step0=best["step0"], held_study_excluded=not deploy, inner_val_excluded=not a.refit_from,
              deployment=deploy, stage=("refit" if a.refit_from else "select") if deploy else "fold", seed=a.seed,
              train_studies=run.train_studies, inner_val_studies=run.inner_val_studies,
              n_train_screens=len(run.train_by), source_sha256=SOURCE_SHA256,
              perm=None if run.perm is None else run.perm, **best["state"])
    path = out / f"{tag}.pt"; tmp = path.with_suffix(".tmp"); torch.save(ck, tmp); tmp.replace(path)
    log["selected"] = dict(cfg=best["cfg"], best=best["best"], is_step0=best["best"]["step"] == 0, path=str(path),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    done_flag.write_text(json.dumps(log, indent=1, default=str)); print("[done]", done_flag, flush=True)


if __name__ == "__main__":
    main()
