#!/usr/bin/env python3
"""Figure 6 -- genome-wide prediction seeded by a focused in vivo screen (Liu et al. 2026), and all in vivo screens.

FuncMap = H alone. Task 3 (the whole Liu study held out of training), 200 anchors per assay: 10 known enriched
regulators from other screens (the same 10 in every run and assay) + 190 random genes; the other 18,912 genes per
assay are ranked. Confirmed enriched hits: authors' MAGeCK FDR < 0.11 with the paper's log2 fold-change threshold,
32 across the three primary assays (IFN-gamma 12, tumor abundance 12, spleen abundance 8). Hits that fall among the
anchors (7.4 per run) are scored by leave-one-out: that gene alone is moved from the anchors to the ranked genes.

  Panel a of the paper (workflow illustration) is artwork and is not part of this repository.
  b  Liu study, eight methods, mean and s.d. over five runs, on all 32 hits: enriched-hit AUROC, Spearman rho of the
     signed effect (AssayFormer has no signed output), precision@200 and recall@200. Best method outlined, FuncMap's
     value printed. The same metrics on the initially unmeasured hits only: source_data/figure6/panel_b_metrics_queryonly.csv
  c  IFN-gamma high vs low, d  tumor and spleen abundance: measured log2 fold change against FuncMap's rank percentile
     (run 0); all ranked genes as density; enriched hits as triangles coloured by rank tier (top 1 %, top 1-10 %,
     below top 10 %); anchor hits at their leave-one-out percentile
  e  every in vivo screen in the corpus (Task 3, K = 200, FuncMap only): Spearman rho and enriched-hit AUROC, mean
     and s.d. over five runs; pale bar = not different from chance (P >= 0.05); dagger = fewer than 10 hits

Reads only:
  source_data/figure6/panel_b_metrics.csv      (b)
  source_data/figure6/panels_cd_genes.csv.gz   (c, d)
  source_data/figure6/panel_e_invivo.csv       (e)

    python figures/figure6.py [--out DIR]       -> DIR/Figure6.pdf, .svg, .png (default figures/out)
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import toby_style as ts  # noqa: E402

ts.apply()
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

plt.rcParams["savefig.bbox"] = "standard"           # keep the exact page size
plt.rcParams["savefig.dpi"] = 600

DATA = HERE / "source_data" / "figure6"

# ── page geometry (mm): the b-e block of the paper's figure (panel a is artwork, left out) ─────────────────────────
W = 180.0
KEY_H, B_H, CD_H = 9.5, 24.0, 54.0                 # method key, panel b, panels c-d; panel e's depth is computed
H = None                                           # set in main() once panel e's depth is known


def rect(x, y_top, w, h):
    """Axes rectangle from mm; x from the left, y_top from the top of the page."""
    return [x / W, 1 - (y_top + h) / H, w / W, h / H]


# ── methods: colours and grouping as in Figure 4 ───────────────────────────────────────────────────────────────────
PAL = dict(deep_blue="#4C65A4", periwinkle="#8B8FCA", lavender="#B7AED9", peach="#FFD7A8",
           orange="#F3A683", rose_brown="#B9786F", grey="#A3A3A8", rule="#6B7A8F")
GROUPS = [
    [("gene_mean", "Gene mean", PAL["grey"])],
    [("knn", "kNN", to_hex(ts.tint(PAL["lavender"], 0.35))), ("svd", "SVD", PAL["lavender"]),
     ("catboost", "CatBoost", PAL["periwinkle"])],
    [("assayformer_ours", "AssayFormer", PAL["peach"])],
    [("tabicl_native", "TabICL", PAL["orange"]), ("kumo_small", "Kumo", PAL["rose_brown"])],
    [("FuncMap", "FuncMap", PAL["deep_blue"])],
]
METHODS = [m for g in GROUPS for m, _, _ in g]
COLORS = {m: c for g in GROUPS for m, _, c in g}
GROUP_OF = {m: i for i, g in enumerate(GROUPS) for m, _, _ in g}
B_METRICS = [("E_AUROC", "Significant hit AUROC"), ("signed_rho", "Spearman ρ"), ("E_P200", "Precision@200"),
             ("E_R200", "Recall@200")]

# ── c, d: enriched-hit rank tiers ──────────────────────────────────────────────────────────────────────────────────
TIERS = {"Top 1%": "#542788", "Top 1–10%": "#B2ABD2", "Below top 10%": "#B35806"}     # PuOr
EDGE, EDGE_LW, MARK_S = "#1A1A1A", 0.25, 9.0
DENSITY = LinearSegmentedColormap.from_list("density", ["#FFFFFF", "#EDEDEF", "#B4B5BA"])
SCREENS_CD = [(66, "IFN-γ high vs low"), (100, "Tumor"), (91, "Spleen")]
CD_X = {66: 13.0, 100: 71.0, 91: 129.0}            # left edge (mm) of each scatter
PANEL_W, PANEL_H, TOP_PAD = 45.0, 38.0, 9.0
LIN_TICKS = [0, 25, 50, 75, 90, 100]
Q = (0.5, 99.5)                                     # x range: percentiles of the screen's log2 fold changes


def tier_of(pct: float) -> str:
    """pct = rank percentile in (0, 100], 100 = best."""
    return "Top 1%" if pct >= 99 else "Top 1–10%" if pct >= 90 else "Below top 10%"


def axis_style(ax):
    ax.tick_params(labelsize=5.0, length=2, pad=1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ── data ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def load_metrics() -> pd.DataFrame:
    f = pd.read_csv(DATA / "panel_b_metrics.csv")
    assert set(f.method) == set(METHODS) and f.n_runs.eq(5).all()
    assert set(f.metric) == {k for k, _ in B_METRICS}
    return f.set_index(["method", "metric"])


def load_genes() -> pd.DataFrame:
    """Run 0, three Liu assays: the 18,912 ranked genes per assay (percentile among them, 1 = best) plus the anchor
    hits at their leave-one-out percentile."""
    #: exact parse: the label solver breaks exact ties on the last bits of the percentile (see the maintainer script)
    g = pd.read_csv(DATA / "panels_cd_genes.csv.gz", float_precision="round_trip")
    assert int(g.enriched_hit.sum()) == 32 and g.percentile.notna().all()
    return g


# ── key: one row of method swatches ────────────────────────────────────────────────────────────────────────────────
def method_key(fig):
    kx = fig.add_axes([0, 1 - 8.0 / H, 1, 8.0 / H]); kx.axis("off")
    kx.set_xlim(0, W); kx.set_ylim(0, 8)
    x = 8.0
    for members in GROUPS:
        for _, label, colour in members:
            kx.add_patch(Rectangle((x, 3.2), 2.6, 1.6, fc=colour, ec="none"))
            kx.text(x + 3.3, 4.0, label, fontsize=5.3, va="center", ha="left")
            x += 3.3 + 1.02 * len(label) + 3.2
        x += 1.6


# ── b ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def panel_b(fig, frame, y_top):
    lefts, w, h = [9.0, 54.0, 99.0, 144.0], 31.0, 16.0
    for (metric, title), left in zip(B_METRICS, lefts):
        ax = fig.add_axes(rect(left, y_top + 3.5, w, h))
        shown = [m for m in METHODS if np.isfinite(frame.loc[(m, metric), "mean"])]   # no AssayFormer rho
        x, prev, xs = 0.0, None, []
        for m in shown:                                    # small gap between method families
            if prev is not None and GROUP_OF[m] != GROUP_OF[prev]:
                x += 0.35
            xs.append(x); x += 1.0; prev = m
        means = np.array([frame.loc[(m, metric), "mean"] for m in shown])
        sds = np.nan_to_num(np.array([frame.loc[(m, metric), "sd"] for m in shown], dtype=float))
        floor = 0.4 if metric == "E_AUROC" else 0.0
        for xi, m, mu, sd in zip(xs, shown, means, sds):
            ax.bar(xi, mu - floor, 0.8, bottom=floor, color=COLORS[m], lw=0, zorder=2)
            ax.errorbar(xi, mu, yerr=sd, fmt="none", ecolor=ts.INK, elinewidth=0.45, capsize=0, zorder=3)
        if metric == "E_AUROC":
            ax.axhline(0.5, color=PAL["rule"], lw=0.4, ls=(0, (2, 1.5)), zorder=1)
            ax.set_ylim(0.4, 1.0)
        else:
            ax.set_ylim(0, (means + sds).max() * 1.28)
        best = int(np.nanargmax(means))                    # outline the best method's bar
        ax.bar(xs[best], means[best] - floor, 0.8, bottom=floor, fill=False, ec=ts.INK, lw=0.5, zorder=4)
        fm = shown.index("FuncMap")
        ax.text(xs[fm], means[fm] + sds[fm] + 0.03 * np.diff(ax.get_ylim())[0], f"{means[fm]:.3f}",
                ha="center", va="bottom", fontsize=5.0)
        ax.set_xlim(-0.8, xs[-1] + 0.8); ax.set_xticks([])
        ax.set_title(title, fontsize=5.8, pad=2.0)
        ax.locator_params(axis="y", nbins=3)
        axis_style(ax)


# ── c, d helpers ───────────────────────────────────────────────────────────────────────────────────────────────────
def nice_ticks(lo, hi, most=5):
    """Smallest round step giving at most `most` ticks inside [lo, hi]."""
    for step in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
        t = np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step)
        if len(t) <= most:
            return np.round(t, 6)
    return t


def decimal_formatter(ticks):
    """Fewest decimals (>= 1) that print every tick exactly; Unicode minus."""
    dec = next((d for d in (1, 2, 3) if np.allclose(np.round(ticks, d), ticks, atol=1e-9)), 3)
    return FuncFormatter(lambda v, _: f"{v:.{dec}f}".replace("-", "−") if abs(v) > 1e-12 else f"{0:.{dec}f}")


def _cross(a, b):
    (x1, y1, x2, y2), (x3, y3, x4, y4) = a, b
    d = lambda ax, ay, bx, by, cx, cy: (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)  # noqa: E731
    return (d(x1, y1, x2, y2, x3, y3) * d(x1, y1, x2, y2, x4, y4) < 0) and \
           (d(x3, y3, x4, y4, x1, y1) * d(x3, y3, x4, y4, x2, y2) < 0)


def uncrossed_order(px, py, lx, slots) -> list:
    """Assignment of points to label slots (ascending y) with the fewest crossing leader lines, ties broken by total
    vertical leader length: exhaustive up to 7 labels, else pairwise-swap descent from 42 starts (y order, x order and
    40 seeded random permutations), best kept."""
    n = len(px)

    def cost(perm):
        segs = [(px[i], py[i], lx, slots[k]) for k, i in enumerate(perm)]
        return (sum(_cross(segs[a], segs[b]) for a in range(n) for b in range(a + 1, n)),
                sum(abs(py[i] - slots[k]) for k, i in enumerate(perm)))

    if n <= 7:
        return min(([cost(list(p)), list(p)] for p in permutations(range(n))), key=lambda r: r[0])[1]

    def descend(perm):
        perm, best, improved = list(perm), cost(perm), True
        while improved:
            improved = False
            for a in range(n):
                for b in range(a + 1, n):
                    cand = perm.copy(); cand[a], cand[b] = cand[b], cand[a]
                    c = cost(cand)
                    if c < best:
                        perm, best, improved = cand, c, True
        return best, perm

    rng = np.random.default_rng(0)
    starts = [list(np.argsort(py)), list(np.argsort(px))] + [list(rng.permutation(n)) for _ in range(40)]
    return min((descend(s) for s in starts), key=lambda r: r[0])[1]


def label_points(ax, a: pd.DataFrame, ext) -> None:
    """Italic gene labels in one column per side of the panel, ordered so leader lines do not cross, spread to a
    minimum spacing and kept inside the axes. a: columns gene, x, y, call."""
    if a.empty:
        return
    x_mid = 0.5 * (ext[0] + ext[1]); span_y = ext[3] - ext[2]; span_x = ext[1] - ext[0]
    h_in = ax.get_position().height * ax.figure.get_figheight()
    gap = max(0.085 * span_y, (5.0 * 1.3 / 72.0) / h_in * span_y)     # one 5-pt text line, 30 % leading
    groups = [("left", a[a.x < x_mid]), ("right", a[a.x >= x_mid])]
    L, R = groups[0][1], groups[1][1]
    if len(L) and len(R) and (L.x.max() + 0.13 * span_x) > (R.x.min() - 0.13 * span_x) - 0.30 * span_x:
        groups = [("left", a)]                          # two columns would collide: one column for all labels
    for side, part in groups:
        if part.empty:
            continue
        part = part.sort_values("y")
        ys = list(part.y.to_numpy(float))
        centre = float(np.mean(ys))
        need = gap * (len(ys) - 1)
        if len(ys) > 1 and ys[-1] - ys[0] < need:
            ys = list(np.linspace(centre - need / 2, centre + need / 2, len(ys)))
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gap)
        top, bottom = ext[3] - 0.05 * span_y, ext[2] + 0.05 * span_y
        shift = max(0.0, ys[-1] - top); ys = [y - shift for y in ys]
        shift = max(0.0, bottom - ys[0]); ys = [y + shift for y in ys]
        x_text = (part.x.max() + 0.13 * span_x) if side == "left" else (part.x.min() - 0.13 * span_x)
        if side == "left" and len(groups) == 1 and len(L) and len(R):
            x_text = L.x.max() + 0.13 * span_x
        part = part.iloc[uncrossed_order(part.x.to_numpy(float) / span_x, part.y.to_numpy(float) / span_y,
                                         x_text / span_x, np.asarray(ys) / span_y)]
        for t, y in zip(part.itertuples(), ys):
            ax.annotate(t.gene, (t.x, t.y), (x_text, y), fontsize=5.0, fontstyle="italic", color=ts.INK,
                        ha="left" if side == "left" else "right", va="center", zorder=5,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
                        arrowprops=dict(arrowstyle="-", lw=0.35, color=TIERS[t.call], shrinkA=0.8, shrinkB=1.2))


# ── c, d ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def panels_cd(fig, genes, y_top) -> dict:
    counts = {}
    for s, title in SCREENS_CD:
        d = genes[genes.screen.eq(s)]
        x_all, y_all = d.log2fc.to_numpy(float), 100 * d.percentile.to_numpy(float)
        h = d[d.enriched_hit.eq(1)]
        a = pd.DataFrame(dict(gene=h.gene, x=h.log2fc, y=100 * h.percentile,
                              call=[tier_of(p) for p in 100 * h.percentile]))
        ax = fig.add_axes(rect(CD_X[s], y_top + TOP_PAD, PANEL_W, PANEL_H))
        lo_x, hi_x = np.percentile(x_all, Q)
        lo_x, hi_x = min(lo_x, a.x.min()), max(hi_x, a.x.max())
        px = 0.06 * (hi_x - lo_x)
        ext = (lo_x - px, hi_x + px, -2.0, 102.0)
        ax.hexbin(x_all, y_all, gridsize=(34, 28), extent=ext, cmap=DENSITY, bins="log", mincnt=1,
                  linewidths=0, rasterized=True, zorder=1)
        for c in (99.0, 90.0):
            ax.axhline(c, color=ts.RULE, lw=0.35, ls=(0, (1.6, 1.4)), zorder=0)
        ax.axvline(0, color=ts.RULE, lw=0.4, ls=(0, (2, 1.5)), zorder=0)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_yticks(LIN_TICKS, [f"{t:g}" for t in LIN_TICKS])
        ax.minorticks_off()
        ticks = nice_ticks(*ext[:2])
        ax.xaxis.set_ticks(ticks)
        ax.xaxis.set_major_formatter(decimal_formatter(ticks))
        axis_style(ax)
        k10 = int((a.y >= 90).sum())
        counts[s] = (k10, len(a))
        ax.text(0.5, 1.0 + 4.6 / PANEL_H, title, transform=ax.transAxes, ha="center", va="baseline", fontsize=6.0)
        ax.text(0.5, 1.0 + 1.2 / PANEL_H, f"Enriched hits in top 10%: {k10} of {len(a)}",
                transform=ax.transAxes, ha="center", va="baseline", fontsize=5.0, color=ts.MUTED)
        ax.set_xlabel("Measured log2 fold change", fontsize=5.5, labelpad=1.0)
        if s in (66, 100):
            ax.set_ylabel("FuncMap rank (percentile)", fontsize=5.5, labelpad=1.0)
        label_points(ax, a, ext)
        for t in a.itertuples():
            ax.scatter(t.x, t.y, s=MARK_S, marker="^", color=TIERS[t.call], edgecolor=EDGE, lw=EDGE_LW, zorder=6)
    return counts


# ── e: every in vivo screen, three-column table ────────────────────────────────────────────────────────────────────
READOUT = {
    "MC38_spleen_vs_input": "Spleen vs input (MC38)", "B16_spleen_vs_input": "Spleen vs input (B16)",
    "MC38_tumor_vs_input": "Tumor vs input (MC38)", "B16_tumor_vs_input": "Tumor vs input (B16)",
    "tfh_vs_input": "Tfh cells vs input", "th1_vs_input": "Th1 cells vs input", "tfh_vs_th1": "Tfh vs Th1",
    "mp_vs_input": "Memory precursor", "te_vs_input": "Terminal effector",
    "tmigratory": "Circulating abundance", "tsequestered": "Sequestered in tissue",
    "meninges_vs_blood": "Meninges vs blood", "parenchyma_vs_blood": "Spinal cord vs blood",
    "meninges_vs_spleen": "Meninges vs spleen", "parenchyma_vs_spleen": "Spinal cord vs spleen",
    "parenchyma_vs_meninges": "Spinal cord vs meninges", "spleen_vs_blood": "Spleen vs blood",
    "tumor_vs_spleen_enrichment": "Tumor vs spleen", "spleen_abundance": "Abundance in spleen",
    "tumour_abundance": "Abundance in tumor", "tumor_infiltration": "Tumor infiltration",
    "til_enrichment": "Tumor infiltration", "ifng_production": "IFN-γ production",
    "expansion_invivo": "Expansion in vivo",
}
C_RHO, C_AUC, PALE, DDAG = "#8FA8D7", "#D88FB8", 0.55, "†"
BX = (1.2, 61.0, 120.8)                              # left edge (mm) of each of the three columns
X_STUDY, W_STUDY, X_READ, W_READ, X_GENES, W_GENES = 0.0, 14.2, 14.2, 20.4, 34.6, 5.6
X_RHO, W_RHO, X_AUC, W_AUC, BLOCK_W = 41.0, 7.2, 50.0, 7.2, 58.8
TOP_PAD_E, BOTTOM_PAD, ROW_H, GROUP_GAP, HEAD_H, TXT, BAR_H = 4.4, 2.4, 2.45, 0.85, 7.6, 5.0, 1.45
RHO_LO, RHO_HI, RHO_TICKS = -0.10, 0.80, (0.0, 0.4, 0.8)
AUC_LO, AUC_HI, AUC_TICKS = 0.45, 1.00, (0.5, 0.75, 1.0)


def load_invivo() -> pd.DataFrame:
    d = pd.read_csv(DATA / "panel_e_invivo.csv")
    missing = sorted(set(d.readout) - set(READOUT))
    assert not missing, f"no label for {missing}"
    d["label"] = d.readout.map(READOUT)
    #: Kendirli ran a genome-wide discovery and a targeted validation screen that share readout names: split them
    big = d.study.map(d.study.value_counts()) >= 8
    d["group_name"] = [f"{s} {k.lower()}" if b else s for s, k, b in zip(d.study, d.library_kind, big)]
    d["name_lines"] = [[s, sub] + ([k.lower()] if b else [])
                       for s, sub, k, b in zip(d.study, d.subject, d.library_kind, big)]
    order = d.groupby("group_name").auc.mean().sort_values(ascending=False)   # best-predicted study first
    d["grp_rank"] = d.group_name.map({g: i for i, g in enumerate(order.index)})
    return d.sort_values(["grp_rank", "auc"], ascending=[True, False]).reset_index(drop=True)


def _group_rows(g) -> int:
    return max(len(g), len(g.iloc[0].name_lines))


def _blocks(d) -> list:
    """Split the ordered study groups into three columns, minimising the deepest one."""
    groups = [(k, g) for k, g in d.groupby("grp_rank", sort=True)]
    slots = [_group_rows(g) for _, g in groups]

    def depth(part):
        return sum(ROW_H * slots[i] for i in part) + GROUP_GAP * max(len(part) - 1, 0)

    best, best_max = None, 1e9
    for cuts in combinations(range(1, len(groups)), 2):
        bounds = (0,) + cuts + (len(groups),)
        parts = [range(a, b) for a, b in zip(bounds, bounds[1:])]
        m = max(depth(p) for p in parts)
        if m < best_max:
            best, best_max = parts, m
    return [[groups[i] for i in p] for p in best]


def _block_depth(part) -> float:
    return sum(ROW_H * _group_rows(g) for _, g in part) + GROUP_GAP * max(len(part) - 1, 0)


def panel_e_height(d) -> float:
    return round(TOP_PAD_E + HEAD_H + max(_block_depth(b) for b in _blocks(d)) + BOTTOM_PAD, 1)


def panel_e(ax, d, y_origin: float) -> dict:
    """Draw the table on a page-sized mm axes (y up); y_origin = its top edge."""
    def txt(x, y, s, ha="center", size=TXT, col=ts.INK):
        ax.text(x, y, s, ha=ha, va="center", fontsize=size, color=col, zorder=6)

    def rule(y, lw, x0, x1):
        ax.plot([x0, x1], [y, y], lw=lw, color=ts.INK, solid_capstyle="butt", zorder=5)

    def scale(x0, w, lo, hi, v):
        return x0 + w * (np.clip(v, lo, hi) - lo) / (hi - lo)

    y_top = y_origin - TOP_PAD_E
    for bx, part in zip(BX, _blocks(d)):
        rule(y_top, 0.8, bx, bx + BLOCK_W)
        txt(bx + X_STUDY, y_top - 2.1, "Study", ha="left", size=5.3)
        txt(bx + X_READ, y_top - 2.1, "What is measured", ha="left", size=5.3)
        txt(bx + X_GENES + W_GENES, y_top - 2.1, "Genes", ha="right", size=5.3)
        txt(bx + X_RHO + W_RHO / 2, y_top - 2.1, "ρ", size=5.3)
        txt(bx + X_AUC + W_AUC / 2, y_top - 2.1, "AUROC", size=5.3)
        for x0, w, lo, hi, ticks, span in ((X_RHO, W_RHO, RHO_LO, RHO_HI, RHO_TICKS, "0–0.8"),
                                           (X_AUC, W_AUC, AUC_LO, AUC_HI, AUC_TICKS, "0.5–1")):
            txt(bx + x0 + w / 2, y_top - 4.4, span, size=5.0, col=ts.MUTED)
            ya = y_top - 6.0
            ax.plot([bx + x0, bx + x0 + w], [ya, ya], lw=0.4, color=ts.RULE, zorder=4)
            for t in ticks:
                xt = bx + scale(x0, w, lo, hi, t)
                ax.plot([xt, xt], [ya, ya + 0.6], lw=0.4, color=ts.RULE, zorder=4)
        y = y_top - HEAD_H
        rule(y, 0.5, bx, bx + BLOCK_W)
        for gi, (_, g) in enumerate(part):
            for ri, (_, r) in enumerate(g.iterrows()):
                yc = y - ROW_H / 2
                if ri < len(r.name_lines):
                    txt(bx + X_STUDY + 1.0, yc, r.name_lines[ri], ha="left", col=ts.INK if ri == 0 else ts.MUTED)
                txt(bx + X_READ, yc, r.label, ha="left")
                txt(bx + X_GENES + W_GENES, yc, f"{r.genes_scored:,.0f}", ha="right", col=ts.MUTED)
                for x0, w, lo, hi, base, colour, val, sd, p, mark in (
                        (X_RHO, W_RHO, RHO_LO, RHO_HI, 0.0, C_RHO, r.rho, r.rho_sd, r.rho_p, False),
                        (X_AUC, W_AUC, AUC_LO, AUC_HI, 0.5, C_AUC, r.auc, r.auc_sd, r.auc_p, bool(r.few_hits))):
                    xb, xe = scale(x0, w, lo, hi, base), scale(x0, w, lo, hi, val)
                    ax.add_patch(Rectangle((bx + min(xb, xe), yc - BAR_H / 2), abs(xe - xb), BAR_H,
                                           facecolor=colour if p < 0.05 else ts.tint(colour, PALE),
                                           edgecolor="none", zorder=3))
                    lo_, hi_ = scale(x0, w, lo, hi, val - sd), scale(x0, w, lo, hi, val + sd)
                    ax.plot([bx + lo_, bx + hi_], [yc, yc], lw=0.4, color=ts.INK, zorder=5, solid_capstyle="butt")
                    for xc in (lo_, hi_):
                        ax.plot([bx + xc, bx + xc], [yc - 0.45, yc + 0.45], lw=0.4, color=ts.INK, zorder=5)
                    ax.plot([bx + xb, bx + xb], [yc - BAR_H / 2, yc + BAR_H / 2], lw=0.35, color=ts.INK, zorder=4)
                    if mark:
                        txt(bx + x0 + w + 0.4, yc, DDAG, ha="left")
                y -= ROW_H
            for k in range(len(g), _group_rows(g)):            # name lines past the group's last screen
                txt(bx + X_STUDY + 1.0, y - ROW_H / 2, g.iloc[0].name_lines[k], ha="left", col=ts.MUTED)
                y -= ROW_H
            if gi < len(part) - 1:
                rule(y - GROUP_GAP / 2, 0.3, bx, bx + BLOCK_W)
                y -= GROUP_GAP
        rule(y, 0.8, bx, bx + BLOCK_W)
    return dict(screens=len(d), rho_sig=int((d.rho_p < 0.05).sum()), auc_sig=int((d.auc_p < 0.05).sum()),
                daggers=int(d.few_hits.sum()))


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    global H
    frame, genes, invivo = load_metrics(), load_genes(), load_invivo()
    e_h = panel_e_height(invivo)
    H = KEY_H + B_H + CD_H + e_h
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    method_key(fig)
    panel_b(fig, frame, KEY_H)
    y_cd = KEY_H + B_H
    counts = panels_cd(fig, genes, y_cd)
    ax = fig.add_axes([0, 0, 1, 1], zorder=0)                  # mm canvas for the table, y up
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off"); ax.patch.set_visible(False)
    info = panel_e(ax, invivo, e_h)
    ts.panel_letter(fig, "b", x=1.5 / W, y=1 - (KEY_H + 4.0) / H, va="baseline")
    ts.panel_letter(fig, "c", x=1.5 / W, y=1 - (y_cd + 3.0) / H, va="baseline")
    ts.panel_letter(fig, "d", x=62.0 / W, y=1 - (y_cd + 3.0) / H, va="baseline")
    fig.text(6.0 / W, 1 - (y_cd + 3.0) / H, "IFN-γ", fontsize=6.0, va="baseline")
    fig.text(67.0 / W, 1 - (y_cd + 3.0) / H, "T cell abundance", fontsize=6.0, va="baseline")
    ts.panel_letter(fig, "e", x=1.5 / W, y=1 - (y_cd + CD_H + 3.0) / H, va="baseline")
    print(f"page 180 x {H:.1f} mm | c-d hits in top 10%: "
          + ", ".join(f"screen {s} {k} of {n}" for s, (k, n) in counts.items())
          + f" | e: {info['screens']} screens, rho P<0.05 {info['rho_sig']}, AUROC P<0.05 {info['auc_sig']}, "
            f"{info['daggers']} daggers")
    out = ts.save(fig, Path(out_dir) / "Figure6")
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "out"), help="output directory (default: figures/out)")
    print(*main(ap.parse_args().out), sep="\n")
