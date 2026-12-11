#!/usr/bin/env python3
"""MAINTAINER ONLY -- regenerates figures/source_data/figure6/ from the pipeline outputs in maintainer/inputs/figure6/.

Reviewers do not need this script: figure6.py reads only the files it writes, which are shipped in the repo.
Its inputs are copies of the pipeline outputs (source paths and sha256 in inputs/figure6/PROVENANCE.json).

Figure 6 = camera-ready Figure6_v11. FuncMap = H alone. Liu et al. 2026, Task 3 (the Liu study held out of training),
200 anchors per assay = 10 known enriched regulators from other screens (the same 10 in every run and assay) + 190 of
the published random draw; every other assayed gene (18,912 per assay) is ranked. Three primary assays: IFN-gamma high
vs low (screen 66), tumor abundance (100), spleen abundance (91). Confirmed enriched hits = the authors' MAGeCK positive
FDR < 0.11 and log2 fold change above the paper's threshold: 12 + 12 + 8 = 32. Hits that fall among the anchors are
scored by leave-one-out: the episode is repeated with that one gene moved from the anchors to the ranked genes (199
anchors), and its held-out percentile is placed in the main run's ranking.

Inputs (figures/maintainer/inputs/figure6/)
  Figure6_Liu_genes.csv.gz                 the 18,912 ranked genes per assay and run (5 runs x 3 assays), measured
                                           log2 fold change (Y), hit label (E), every method's scores
  Figure6_Liu_revealed_hits.csv            enriched hits among the anchors: FuncMap score, rank and percentile from
                                           their leave-one-out episode (n_pool = 18,913: the 18,912 + itself)
  Figure6_Liu_anchors.csv                  the 200 anchors of every run and assay; control = 1 for the 10 planted regulators
  Figure6_Liu_study_metrics.csv            panel b: mean and s.d. over five runs, all 32 hits (anchor hits at their
                                           leave-one-out rank)
  Figure6_Liu_study_metrics_queryonly.csv  the same on the initially unmeasured hits only (24.6 per run)
  Figure6_Liu_{assay,run}_metrics*.csv     the same per assay and per run
  Figure6_invivo_task3.csv                 panel e: FuncMap on every in vivo screen in the corpus, Task 3, K = 200
  Figure6_invivo_screen_meta.csv           organism and cell group of those screens

Outputs (source_data/figure6/)
  panel_b_metrics.csv            8 methods x {E_AUROC, signed_rho, E_P200, E_R200}: mean, sd, n_runs (all 32 hits)
  panel_b_metrics_queryonly.csv  the same on the initially unmeasured hits (not drawn; reported in the text)
  panels_cd_genes.csv.gz         run 0, three assays: every ranked gene plus the anchor hits; log2fc, FuncMap enriched
                                 score, percentile (1 = best), enriched_hit, anchor_hit (1 = leave-one-out row)
  panel_e_invivo.csv             one row per in vivo screen drawn in panel e (30; Liu tumor vs spleen is excluded)
  liu_hit_ranks.csv              every hit in every run: role (query / anchor_loo), FuncMap rank, percentile, tier
  liu_hit_recall_summary.csv     per run and pooled: hits in the top 1% and top 10%, by role

    python figures/maintainer/figure6_source_data.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent          # figures/
SRC = HERE / "maintainer" / "inputs" / "figure6"
OUT = HERE / "source_data/figure6"
RUN = 0
SCREENS = {66: "IFN-gamma high vs low", 100: "tumor abundance", 91: "spleen abundance"}
METRICS = ["E_AUROC", "signed_rho", "E_P200", "E_R200"]
METHODS = ["gene_mean", "knn", "svd", "catboost", "assayformer_ours", "tabicl_native", "kumo_small", "FuncMap"]
N_HITS = 32
#: panel e: the Liu tumor-vs-spleen comparison (the authors' Fig. 3a) is not one of the three primary assays
DROP_E = {(21, "Liu 2026", "tumour_infiltration")}
ORGANISM = {"NCBITaxon:9606": "human", "NCBITaxon:10090": "mouse", "NCBITaxon:10116": "rat"}
CELLS = {"CD4": "CD4", "CD8": "CD8", "CAR": "CAR T", "other": "T"}
MIN_POS = 10                                           # fewer confirmed hits than this -> dagger in panel e


def panel_b() -> None:
    for src, dst in (("Figure6_Liu_study_metrics.csv", "panel_b_metrics.csv"),
                     ("Figure6_Liu_study_metrics_queryonly.csv", "panel_b_metrics_queryonly.csv")):
        m = pd.read_csv(SRC / src)
        assert m.n_runs.eq(5).all()
        m = m[m.metric.isin(METRICS) & m.method.isin(METHODS)][["method", "metric", "mean", "sd", "n_runs"]]
        assert len(m) == len(METRICS) * len(METHODS), len(m)
        m.to_csv(OUT / dst, index=False, float_format="%.10g")


def hit_tables(g: pd.DataFrame, rv: pd.DataFrame, anchors: pd.DataFrame) -> pd.DataFrame:
    """All hits of all runs: query hits ranked among the 18,912; anchor hits at their leave-one-out rank."""
    g = g.copy()
    g["percentile"] = g.groupby(["repeat", "screen"]).FuncMap__E.rank(pct=True)
    g["n_ranked"] = g.groupby(["repeat", "screen"]).gene.transform("size")
    g["rank"] = g.groupby(["repeat", "screen"]).FuncMap__E.rank(ascending=False, method="min").astype(int)
    q = g[g.E.eq(1)].assign(role="query")
    a = rv[rv.E.eq(1)].rename(columns={"pct": "percentile", "n_pool": "n_ranked"}).assign(role="anchor_loo")
    a["rank"] = a["rank"].astype(int)
    a = a.merge(anchors[["repeat", "screen", "gene", "control"]], on=["repeat", "screen", "gene"], how="left")
    assert a.control.notna().all(), "an anchor hit is not in the anchor list"
    q["control"] = 0
    cols = ["repeat", "screen", "gene", "role", "control", "Y", "FuncMap__E", "rank", "n_ranked", "percentile"]
    h = pd.concat([q[cols], a[cols]], ignore_index=True)
    h["assay"] = h.screen.map(SCREENS)
    h["tier"] = np.select([h.percentile >= 0.99, h.percentile >= 0.90], ["top 1%", "top 1-10%"], "below top 10%")
    h = h.rename(columns={"Y": "log2fc", "FuncMap__E": "funcmap_enriched_score"})
    per_run = h.groupby("repeat").size()
    assert per_run.eq(N_HITS).all(), per_run
    return h[["repeat", "screen", "assay", "gene", "role", "control", "log2fc", "funcmap_enriched_score",
              "rank", "n_ranked", "percentile", "tier"]].sort_values(["repeat", "screen", "rank"])


def recall_summary(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role, x in [("query", h[h.role.eq("query")]), ("anchor_loo", h[h.role.eq("anchor_loo")]), ("all", h)]:
        per = x.groupby("repeat").agg(hits=("gene", "size"), top1=("percentile", lambda p: int((p >= 0.99).sum())),
                                      top10=("percentile", lambda p: int((p >= 0.90).sum())))
        for r, t in per.iterrows():
            rows.append(dict(role=role, run=str(r), hits=t.hits, top1=t.top1, top10=t.top10,
                             top1_recall=t.top1 / t.hits, top10_recall=t.top10 / t.hits))
        m, s = per.mean(), per.std(ddof=1)
        rows.append(dict(role=role, run="mean", hits=m.hits, top1=m.top1, top10=m.top10,
                         top1_recall=m.top1 / m.hits, top10_recall=m.top10 / m.hits))
        rows.append(dict(role=role, run="sd", hits=s.hits, top1=s.top1, top10=s.top10))
    return pd.DataFrame(rows)


def panels_cd(g: pd.DataFrame, rv: pd.DataFrame) -> None:
    """Rows keep the pipeline's order (ranked genes as in the genes table, then the anchor hits as in the revealed-hit
    table): the label solver's random restarts index rows, so the order fixes the label layout of the paper's figure."""
    g = g[g.repeat.eq(RUN)].copy()
    g["percentile"] = g.groupby("screen").FuncMap__E.rank(pct=True)
    q = g.rename(columns={"Y": "log2fc", "E": "enriched_hit", "FuncMap__E": "funcmap_enriched_score"})
    q = q.assign(anchor_hit=0)
    a = rv[rv.repeat.eq(RUN) & rv.E.eq(1)].rename(columns={"Y": "log2fc", "FuncMap__E": "funcmap_enriched_score",
                                                            "pct": "percentile"})
    a = a.assign(enriched_hit=1, anchor_hit=1)
    cols = ["screen", "gene", "log2fc", "funcmap_enriched_score", "percentile", "enriched_hit", "anchor_hit"]
    t = pd.concat([q[cols], a[cols]], ignore_index=True)
    t["enriched_hit"] = t.enriched_hit.astype(int)
    assert int(t.enriched_hit.sum()) == N_HITS and set(t.screen) == set(SCREENS)
    #: full round-trip precision: the label solver breaks exact ties in leader length on the last bits of the
    #: percentile, so rounding it (even to 7 significant figures) can swap two labels relative to the paper
    t.to_csv(OUT / "panels_cd_genes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def panel_e() -> None:
    d = pd.read_csv(SRC / "Figure6_invivo_task3.csv")
    meta = pd.read_csv(SRC / "Figure6_invivo_screen_meta.csv")
    d = d.merge(meta, left_on="screen", right_on="screen_id", how="left").drop(columns="screen_id")
    keep = [(s, st, r) not in DROP_E for s, st, r in zip(d.screen, d.study, d.readout)]
    assert len(d) - sum(keep) == len(DROP_E)
    d = d[keep].copy()
    d["subject"] = [f"{ORGANISM[o]} {CELLS[c]}" for o, c in zip(d.organism, d.cell_grp)]
    d["few_hits"] = (d.n_pos < MIN_POS).astype(int)
    cols = ["screen", "study", "readout", "subject", "library_kind", "n_auc", "n_pos", "anchor_hits",
            "rho", "rho_sd", "rho_p", "auc", "auc_sd", "auc_p", "few_hits", "hit_label_source"]
    d[cols].rename(columns={"n_auc": "genes_scored", "n_pos": "hits_mean"}) \
        .to_csv(OUT / "panel_e_invivo.csv", index=False, float_format="%.6g")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():                                  # nothing stale survives a rebuild
        p.unlink()
    panel_b()
    g = pd.read_csv(SRC / "Figure6_Liu_genes.csv.gz", usecols=["repeat", "screen", "gene", "Y", "E", "FuncMap__E"])
    assert g.groupby(["repeat", "screen"]).size().eq(18912).all()
    rv = pd.read_csv(SRC / "Figure6_Liu_revealed_hits.csv")
    anchors = pd.read_csv(SRC / "Figure6_Liu_anchors.csv")
    h = hit_tables(g, rv, anchors)
    h.to_csv(OUT / "liu_hit_ranks.csv", index=False, float_format="%.7g")
    recall_summary(h).to_csv(OUT / "liu_hit_recall_summary.csv", index=False, float_format="%.4f")
    panels_cd(g, rv)
    panel_e()
    for p in sorted(OUT.iterdir()):
        print("wrote", p)


if __name__ == "__main__":
    main()
