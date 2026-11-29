"""`funcmap predict`: screen description + measured genes -> predicted effect and hit scores for every other gene.

Conventions
  Input effects are the effect of the perturbation on the readout (positive = the perturbation increases it),
  in any unit. The corpus stores effects as "the gene promotes the readout", which is the same number for a
  gain-of-function screen and its negative for a loss-of-function screen; the conversion is done here, in both
  directions, from the perturbation type in the screen description.

Outputs per gene (everything comes from H's predicted distribution of the effect, 999 quantiles)
  predicted_effect  mean of the distribution: the predicted effect, in the units of the measured effects
  effect_q05, effect_q95
                    5th and 95th percentiles of the distribution, in the same units (a 90% interval)
  enriched_score    ranking score for "a hit that increases the readout": q95 + 0.25 * (q95 - q05)
  depleted_score    ranking score for "a hit that decreases the readout": -q05
  hit_score         ranking score for a hit in either direction: max(q95, -q05) + 0.25 * (q95 - q05)
                    (q05 and q95 standardised by the measured effects and oriented so that positive means the
                    perturbation increases the readout; these are the scores evaluated in the paper)
  call              one class per gene: `enriched` for the top N genes of the enriched ranking, `depleted` for
                    the top N of the depleted ranking (N = --top, default 50), empty otherwise. A gene on both
                    lists gets the class of its predicted direction.
  The scores are in units of the standard deviation of the measured effects. They rank genes within one screen;
  they are not probabilities and carry no significance threshold. N is a follow-up budget, not a significance
  cut-off.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__, spec as S
from .corpus import Corpus, ScreenFeatures, encode_screen
from .model import Runner, Weights, beta_for, load_bundle, seed_from
from .textembed import TextEncoder

MIN_MEASURED = 10
DEFAULT_MAX_CONTEXT = 1000
DEFAULT_TOP = 50


class InputError(ValueError):
    pass


@dataclass
class Measured:
    gene_ids: np.ndarray        # mapped gene ids, unique
    effects: np.ndarray         # as given by the user (perturbation convention unless effect_sign: gene)
    labels: list                # the user's gene names, same order
    report: dict                # what happened to the rows of the file


def read_measured(path: str | Path, corpus: Corpus, organism: str) -> Measured:
    path = Path(path)
    t = pd.read_csv(path, sep=None, engine="python")
    low = {c.lower().strip(): c for c in t.columns}
    gcol = next((low[c] for c in ("gene", "gene_symbol", "symbol", "ensembl_id", "target") if c in low), None)
    ecol = next((low[c] for c in ("effect", "effect_size", "lfc", "logfc", "log2fc", "score", "zscore") if c in low), None)
    if gcol is None or ecol is None:
        raise InputError(f"{path.name}: need a gene column (gene) and an effect column (effect); found {list(t.columns)}")
    eff = pd.to_numeric(t[ecol], errors="coerce")
    ok = eff.notna() & np.isfinite(eff) & t[gcol].notna()
    names = t.loc[ok, gcol].astype(str).str.strip().tolist()
    eff = eff[ok].to_numpy(np.float64)
    ids = corpus.map_genes(names, organism)
    unmapped = sorted({n for n, i in zip(names, ids) if i < 0})
    keep = ids >= 0
    d = pd.DataFrame(dict(gene_id=ids[keep], effect=eff[keep], label=np.asarray(names)[keep]))
    n_dup = int(d.gene_id.duplicated().sum())
    d = d.groupby("gene_id", sort=False).agg(effect=("effect", "mean"), label=("label", "first")).reset_index()
    report = dict(rows_in_file=int(len(t)), rows_without_a_number=int((~ok).sum()), genes_not_recognised=len(unmapped),
                  examples_not_recognised=unmapped[:10], duplicate_rows_averaged=n_dup, genes_used=int(len(d)))
    return Measured(d.gene_id.to_numpy(np.int64), d.effect.to_numpy(np.float64), d.label.tolist(), report)


def assign_calls(enriched, depleted, covered, top: int, direction):
    """One class per gene: the `top` best genes of each ranking, a gene on both lists going to one of them.

    A gene on both lists is called by its predicted direction: `direction` < 0 (predicted effect below the mean
    of the measured genes) calls it depleted, otherwise enriched. Lists are capped at a quarter of the predicted
    genes so that small screens are not called wholesale.
    Returns (calls, n_per_list, indices of the genes that were on both lists).
    """
    enriched, depleted, covered = np.asarray(enriched, float), np.asarray(depleted, float), np.asarray(covered, bool)
    direction = np.asarray(direction, float)
    n = min(int(top), int(covered.sum()) // 4)
    calls = np.full(len(enriched), "", dtype=object)
    if n <= 0:
        return calls, 0, []
    top_e = set(np.argsort(-np.where(covered, enriched, -np.inf), kind="stable")[:n].tolist())
    top_d = set(np.argsort(-np.where(covered, depleted, -np.inf), kind="stable")[:n].tolist())
    both = sorted(top_e & top_d, key=lambda i: -enriched[i])
    for i in both:
        (top_e if direction[i] < 0 else top_d).discard(i)
    calls[sorted(top_e)] = "enriched"
    calls[sorted(top_d)] = "depleted"
    return calls, n, both


Q05, Q95 = 49, 949          # indices of the 5th and 95th percentiles among H's 999 quantile levels (0.001..0.999)
TAIL_WIDTH = 0.25           # weight of the interval width in the enriched and either-direction hit scores


def _peak_gpu_gb(device: str):
    import torch
    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    return None


@dataclass
class Prediction:
    table: pd.DataFrame
    report: dict


def predict(corpus: Corpus, weights: tuple[Weights, dict], feat: ScreenFeatures, modality_sign: int,
            measured: Measured, organism: str, *, candidates=None, device: str = "cuda", seed: int = 0,
            max_context: int = DEFAULT_MAX_CONTEXT, top: int = DEFAULT_TOP, effect_sign: str = "perturbation",
            beta: float | None = None,
            fit_rows=None, table_seed: int | None = None, infer_seed: int | None = None,
            context_seed: int = 0) -> Prediction:
    """Run H for one screen. The keyword-only arguments after `effect_sign` exist for tests."""
    h_w, config = weights
    if len(measured.gene_ids) < MIN_MEASURED:
        raise InputError(f"{len(measured.gene_ids)} measured genes were recognised; at least {MIN_MEASURED} are needed")
    if np.unique(measured.effects).size < 3:
        raise InputError("the measured effects need at least 3 distinct values")
    to_gene = float(modality_sign) if effect_sign == "perturbation" else 1.0      # user value -> corpus convention
    rng = np.random.RandomState(seed_from("context", seed) % (2 ** 31))
    use = np.arange(len(measured.gene_ids))
    if len(use) > max_context:
        use = np.sort(rng.choice(len(use), max_context, replace=False))
    anchor_genes, anchor_values = measured.gene_ids[use], measured.effects[use] * to_gene
    if candidates is None:
        candidates = corpus.default_candidates(organism)
    candidates = pd.unique(np.asarray(candidates, np.int64))                   # keeps the given order
    query = candidates[~np.isin(candidates, measured.gene_ids)]
    if not len(query):
        raise InputError("no gene left to predict")
    t0 = time.time()
    episode = corpus.with_screen(feat, anchor_genes, anchor_values, query, device, fit_rows=fit_rows,
                                 context_seed=context_seed)
    runner = Runner(episode, device)
    k = len(anchor_genes)
    beta = beta_for(k, config["beta_by_k"]) if beta is None else float(beta)
    table_seed = seed_from("table", seed) if table_seed is None else table_seed
    infer_seed = seed_from("infer", seed) if infer_seed is None else infer_seed
    tab = runner.build_table(beta, table_seed)
    covered = np.asarray(tab["covered"], bool)
    zq = runner.predict_quantiles(h_w, infer_seed).astype(np.float64)       # [genes, 999], standardised, corpus convention
    mu, sd = runner.mu, runner.sd
    effect_gene = zq.mean(1) * sd + mu                                       # corpus convention, user units
    predicted = effect_gene * to_gene                                        # back to the user's convention
    lo_g, hi_g = zq[:, Q05] * sd + mu, zq[:, Q95] * sd + mu                  # 90% interval, corpus convention
    lo, hi = (lo_g, hi_g) if to_gene > 0 else (-hi_g, -lo_g)                 # ... in the user's convention
    oq = zq if modality_sign > 0 else -zq[:, ::-1]                           # perturbation convention, still ascending
    q05, q95 = oq[:, Q05], oq[:, Q95]
    width = q95 - q05
    enriched = q95 + TAIL_WIDTH * width
    depleted = -q05
    hit = np.maximum(q95, -q05) + TAIL_WIDTH * width
    direction = oq.mean(1)                                                   # standardised predicted effect
    for a in (predicted, lo, hi, enriched, depleted, hit):
        a[~covered] = np.nan

    sym_q, ens_q = corpus.gene_label(query, organism)
    sym_m, ens_m = corpus.gene_label(measured.gene_ids, organism)
    used = np.zeros(len(measured.gene_ids), bool); used[use] = True
    order = np.argsort(-np.where(np.isfinite(enriched), enriched, -np.inf), kind="stable")     # best enriched first
    calls, n_list, both = assign_calls(enriched, depleted, covered, top, direction)
    nan_m, nan_q = np.full(len(sym_m), np.nan), np.full(len(sym_q), np.nan)
    out = pd.DataFrame(dict(
        gene_symbol=np.r_[sym_m, sym_q[order]], ensembl_id=np.r_[ens_m, ens_q[order]],
        status=np.r_[np.where(used, "measured", "measured_not_used"), np.where(covered, "predicted", "no_prior_data")[order]],
        measured_effect=np.r_[measured.effects, nan_q], predicted_effect=np.r_[nan_m, predicted[order]],
        effect_q05=np.r_[nan_m, lo[order]], effect_q95=np.r_[nan_m, hi[order]],
        enriched_score=np.r_[nan_m, enriched[order]], depleted_score=np.r_[nan_m, depleted[order]],
        hit_score=np.r_[nan_m, hit[order]],
        call=np.r_[np.full(len(sym_m), "", dtype=object), calls[order]]))
    prior = episode.scr.iloc[np.flatnonzero(episode.elig)]
    report = dict(
        funcmap_version=__version__, model=config.get("model", {}),
        weights=dict(h=config["h"].get("sha256")), device=device, seconds=round(time.time() - t0, 1),
        peak_gpu_memory_gb=_peak_gpu_gb(device),
        measured_genes=dict(measured.report, used_as_context=int(k), max_context=int(max_context),
                            mean=float(measured.effects.mean()), sd=float(measured.effects.std())),
        predicted_genes=int(covered.sum()), genes_without_prior_data=int((~covered).sum()),
        calls=dict(
            rule=f"the {n_list} best genes of the enriched ranking and the {n_list} best of the depleted ranking; a gene "
                 f"on both lists is called by the sign of its predicted effect relative to the measured genes",
            top_requested=int(top), top_used=int(n_list), enriched=int((calls == "enriched").sum()),
            depleted=int((calls == "depleted").sum()), on_both_lists=[str(sym_q[i]) for i in both]),
        prior_screens=dict(used=int(episode.elig.sum()), studies=int(prior.study.nunique()),
                           same_organism=int((prior.organism == episode.scr.organism.iloc[episode.screen]).sum())),
        settings=dict(beta=beta, seed=int(seed), ensemble_members=4, effect_sign=effect_sign,
                      perturbation_sign=int(modality_sign)),
        columns=dict(predicted_effect="predicted effect of the perturbation on the readout, in the units of the "
                                      "measured effects" if effect_sign == "perturbation" else
                                      "predicted gene-promotes-readout effect, in the units of the measured effects",
                     effect_q05="5th percentile of the predicted effect (same units and convention)",
                     effect_q95="95th percentile of the predicted effect (same units and convention)",
                     enriched_score="ranking score for hits that increase the readout: q95 + 0.25 * (q95 - q05), "
                                    "standardised, perturbation convention (higher = more likely)",
                     depleted_score="ranking score for hits that decrease the readout: -q05 (higher = more likely)",
                     hit_score="ranking score for a hit in either direction: max(q95, -q05) + 0.25 * (q95 - q05)",
                     call="one class per gene: enriched, depleted, or empty (not among the top genes of either ranking)"),
    )
    return Prediction(out, report)


def run(screen_file, measured_file, out_dir, assets, *, candidates_file=None, device="cuda", seed=0,
        max_context=DEFAULT_MAX_CONTEXT, top=DEFAULT_TOP, check_only=False, weights_dir=None) -> dict:
    """File-level entry point used by the command line."""
    assets = Path(assets)
    corpus = Corpus(assets)
    sp = S.load(screen_file, corpus.levels)
    measured = read_measured(measured_file, corpus, sp.organism)
    warnings = list(sp.notes)
    if measured.report["genes_used"] < MIN_MEASURED:
        raise InputError(f"{measured.report['genes_used']} measured genes were recognised; at least {MIN_MEASURED} are needed "
                         f"(not recognised: {measured.report['examples_not_recognised']})")
    if measured.report["genes_not_recognised"]:
        warnings.append(f"{measured.report['genes_not_recognised']} gene name(s) were not recognised and were left out")
    if measured.report["genes_used"] > max_context:
        warnings.append(f"more than {max_context} measured genes: a random {max_context} are used as context, the rest "
                        f"are echoed as measured_not_used")
    candidates = None
    if candidates_file:
        names = [l.strip().split(",")[0].split("\t")[0] for l in Path(candidates_file).read_text().splitlines() if l.strip()]
        ids = corpus.map_genes(names, sp.organism)
        if (ids < 0).any():
            warnings.append(f"{int((ids < 0).sum())} candidate gene name(s) were not recognised")
        candidates = np.unique(ids[ids >= 0])
    summary = dict(screen=dict(readout_name=sp.readout_name, organism=sp.organism, perturbation=sp.perturbation,
                               corpus_fields=sp.corpus_fields(), numeric=sp.numeric, protocol=sp.protocol),
                   measured_genes=measured.report, warnings=warnings)
    if check_only:
        return summary
    encoder = TextEncoder(assets / "text_encoder")
    feat = encode_screen(sp, corpus.levels, encoder, corpus.screen_meta)
    weights = load_bundle(Path(weights_dir) if weights_dir else assets / "weights")
    result = predict(corpus, weights, feat, sp.modality_sign, measured, sp.organism, candidates=candidates,
                     device=device, seed=seed, max_context=max_context, top=top, effect_sign=sp.effect_sign)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(out_dir / "predictions.csv", index=False, float_format="%.6g")
    report = dict(result.report, screen=summary["screen"], warnings=list(dict.fromkeys(warnings + sp.notes)),
                  text_embedded=dict(readout=feat.readout_source, protocol=feat.context_text),
                  reporter_encoded=bool(feat.report_mask))
    (out_dir / "run_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
