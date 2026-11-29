#!/usr/bin/env python3
"""Figure 6 -- genome-wide in silico screen seeded by an in vivo screen (Liu 2026).

FuncMap = H alone; controls-revealed run (known regulators among the 200 revealed genes); k = 200.

  Panel a of the paper (use-case illustration) is artwork and is not part of this repository.
  b  Liu in vivo study, all methods (mean and s.d. over five runs): enriched-hit AUROC, Spearman rho of the
     signed effect (AssayFormer has no signed output), precision@200 and recall@200 of the enriched hits;
     the best method's bar is outlined, FuncMap's value is printed
  c  FuncMap rank of every confirmed enriched hit in the four Liu screens (run 0); bands = top 1 % and 1-10 %.
     Enriched hits that were among the revealed genes are placed at their held-out rank (hold-one-out episode,
     every other revealed gene kept) and drawn like the others
  d  IFN-gamma high vs low, e  tumor vs input and spleen vs input: measured log2 fold change against
     FuncMap's within-screen percentile, all genes as density, enriched hits marked by rank tier
     (top 1 %, top 1-10 %, below top 10 %)

Reads only:
  source_data/figure6/panel_b_metrics.csv      (b)
  source_data/figure6/panels_cde_genes.csv.gz  (c, d, e)

    python figures/figure6.py [--out DIR]       -> DIR/Figure6.pdf, .svg, .png (default figures/out)
"""
from __future__ import annotations

import argparse
import sys
from itertools import permutations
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

plt.rcParams["savefig.bbox"] = "standard"           # keep the exact 180 x 121 mm page
plt.rcParams["savefig.dpi"] = 600

DATA = HERE / "source_data" / "figure6"

# ── page geometry (mm) ──────────────────────────────────────────────────────────────────────────
W = 180.0
A_H = 0.0                       # no panel a: the published figure's 48 mm illustration band is left out
H_BE = 121.0                    # panels b-e block
PAGE_H = A_H + H_BE             # 121 mm


def rect(x, y_top, w, h):
    """Axes rectangle from mm; x from the left, y_top from the top of the b-e block."""
    return [x / W, 1 - (A_H + y_top + h) / PAGE_H, w / W, h / PAGE_H]


# ── methods: colours and grouping as in Figure 5 ───────────────────────────────────────────────
PAL = dict(deep_blue="#4C65A4", periwinkle="#8B8FCA", lavender="#B7AED9", pink="#E8C1CC", peach="#FFD7A8",
           orange="#F3A683", rose_brown="#B9786F", grey="#A3A3A8", rule="#6B7A8F")
GROUPS = [
    [("gene_mean", "Gene mean", PAL["grey"])],
    [("knn", "kNN", to_hex(ts.tint(PAL["lavender"], 0.35))), ("svd", "SVD", PAL["lavender"]),
     ("catboost", "CatBoost", PAL["periwinkle"])],
    [("stack_frozen", "Stack", to_hex(ts.tint(PAL["pink"], 0.45))), ("pie_frozen", "PIE", PAL["pink"])],
    [("assayformer_ours", "AssayFormer", PAL["peach"])],
    [("tabicl_native", "TabICL", PAL["orange"]), ("kumo_small", "Kumo", PAL["rose_brown"])],
    [("FuncMap", "FuncMap", PAL["deep_blue"])],
]
METHODS = [m for g in GROUPS for m, _, _ in g]
COLORS = {m: c for g in GROUPS for m, _, c in g}
GROUP_OF = {m: i for i, g in enumerate(GROUPS) for m, _, _ in g}
B_METRICS = [("E_AUROC", "AUROC"), ("signed_rho", "Spearman ρ"), ("E_P200", "Precision@200"),
             ("E_R200", "Recall@200")]

# ── enriched-hit rank tiers (shared by c, d, e and the key) ────────────────────────────────────
TIER_LABEL = ["Top 1%", "Top 1–10%", "Below top 10%"]
TIER_COLOUR = [ts.CRIMSON, ts.PEACH, ts.DEEP]
COLOUR_OF = dict(zip(TIER_LABEL, TIER_COLOUR))
DENSITY = LinearSegmentedColormap.from_list("density", ["#FFFFFF", "#EDEDEF", "#B4B5BA"])
DENSITY_KEY = "#B4B5BA"
BAND_TOP1, BAND_TOP10 = ts.tint(ts.LAKE, 0.42), ts.tint(ts.LAKE, 0.88)

SCREENS_C = [(66, "IFN-γ high vs low"), (100, "Tumor vs input"), (91, "Spleen vs input"), (21, "Tumor vs spleen")]
SCREENS_DE = [(66, "IFN-γ high vs low"), (100, "Tumor"), (91, "Spleen")]
DE_X = {66: 13.0, 100: 66.0, 91: 110.0}            # left edge (mm) of each d-e panel
CUTS = (99.0, 90.0)                                 # tier boundaries as percentiles
Q = (0.5, 99.5)                                     # d-e x range: percentiles of the screen's log2 fold changes


def tier_of(p: float) -> int:
    """p = within-screen percentile rank in (0, 1], 1 = best."""
    return 0 if p >= 0.99 else 1 if p >= 0.90 else 2


def axis_style(ax):
    ax.tick_params(labelsize=5.0, length=2, pad=1.2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ── data ────────────────────────────────────────────────────────────────────────────────────────
def load_metrics() -> pd.DataFrame:
    f = pd.read_csv(DATA / "panel_b_metrics.csv")
    assert set(f.method) == set(METHODS) and f.n_runs.eq(5).all()
    assert set(f.metric) == {k for k, _ in B_METRICS}
    return f.set_index(["method", "metric"])


def load_genes() -> pd.DataFrame:
    """Run 0, four Liu screens. Query genes: pct = within-screen percentile of FuncMap's enriched-hit score among
    the query genes (1 = best). Revealed enriched hits: pct = their held-out percentile. n_genes = query genes of
    the screen; rank = n_genes * (1 - pct) + 1 (1 = best). Revealed rows also enter the d-e density."""
    g = pd.read_csv(DATA / "panels_cde_genes.csv.gz")
    q = g.revealed.eq(0)
    g["pct"] = g.heldout_percentile
    g.loc[q, "pct"] = g[q].groupby("screen").funcmap_enriched_score.rank(pct=True)
    g["n_genes"] = g.screen.map(g[q].groupby("screen").gene.size())
    g["rank"] = g.n_genes * (1 - g.pct) + 1
    assert int(g.enriched_hit.sum()) == 28 and g.pct.notna().all()
    return g


# ── key: one row of method swatches ─────────────────────────────────────────────────────────────
def method_key(fig):
    kx = fig.add_axes(rect(0, 0, W, 8.0)); kx.axis("off")
    kx.set_xlim(0, W); kx.set_ylim(0, 8)
    x = 8.0
    for members in GROUPS:
        for _, label, colour in members:
            kx.add_patch(Rectangle((x, 3.2), 2.6, 1.6, fc=colour, ec="none"))
            kx.text(x + 3.3, 4.0, label, fontsize=5.3, va="center", ha="left")
            x += 3.3 + 1.02 * len(label) + 3.2
        x += 1.6


# ── b ───────────────────────────────────────────────────────────────────────────────────────────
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
        floor = 0.4 if metric.endswith("AUROC") else 0.0
        for xi, m, mu, sd in zip(xs, shown, means, sds):
            ax.bar(xi, mu - floor, 0.8, bottom=floor, color=COLORS[m], lw=0, zorder=2)
            ax.errorbar(xi, mu, yerr=sd, fmt="none", ecolor=ts.INK, elinewidth=0.45, capsize=0, zorder=3)
        if metric.endswith("AUROC"):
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


# ── c: rank strip ───────────────────────────────────────────────────────────────────────────────
def panel_c(fig, genes, y_top):
    strip_x, count_dx = 24.0, 13.0
    strip_w = 156.0 - strip_x                          # strip ends at 156 mm, count column at 169 mm
    h = 27.0
    r = genes[genes.enriched_hit.eq(1)]
    n = int(r.n_genes.median())
    sx = fig.add_axes(rect(strip_x, y_top + 3.0, strip_w, h))
    sx.axvspan(0.8, 0.10 * n, color=BAND_TOP10, lw=0, zorder=0)
    sx.axvspan(0.8, 0.01 * n, color=BAND_TOP1, lw=0, zorder=0)
    top = 6.2
    sx.text(0.01 * n * 0.85, top + 0.05, "Top 1%", fontsize=5.0, ha="right", va="bottom")
    sx.text(np.sqrt(0.01 * n * 0.10 * n), top + 0.05, "1–10%", fontsize=5.0, ha="center", va="bottom")
    sx.set_xscale("log"); sx.set_xlim(0.8, n * 1.05); sx.set_ylim(-0.75, top)
    fig.canvas.draw()                                  # label widths are measured on the canvas (figure dpi)
    ren, gap = fig.canvas.get_renderer(), 1.2          # gap = px between neighbouring labels
    for row, (s, title) in enumerate(SCREENS_C):
        y = 4.5 - 1.5 * row
        d = r[r.screen.eq(s)].sort_values("rank")
        sx.axhline(y, color=ts.RULE, lw=0.35, zorder=1)
        sx.text(-0.015 * 88.0 / strip_w, y, title, fontsize=5.3, ha="right", va="center",
                transform=sx.get_yaxis_transform())
        right = {1: -1e9, -1: -1e9}                    # right edge (px) of the last label above (1) / below (-1)
        for t in d.itertuples():
            sx.plot(t.rank, y, marker="^", ms=3.4, color=TIER_COLOUR[tier_of(t.pct)], mec="white", mew=0.3, zorder=3)
            probe = sx.text(t.rank, y, t.gene, fontsize=5.0, style="italic")
            w = probe.get_window_extent(ren).width
            probe.remove()
            cx = sx.transData.transform((t.rank, y))[0]
            over = {k: right[k] + gap - (cx - w / 2) for k in (1, -1)}     # > 0: would overlap the last label
            side = 1 if over[1] <= 0 else -1 if over[-1] <= 0 else min((1, -1), key=lambda k: over[k])
            shift = max(0.0, over[side])                                   # nudge right only if both sides taken
            xl = sx.transData.inverted().transform((cx + shift, 0))[0]
            sx.text(xl, y + side * 0.22, t.gene, fontsize=5.0, style="italic", ha="center",
                    va="bottom" if side > 0 else "top", zorder=4)
            right[side] = cx + shift + w / 2
        k10 = int((d.pct >= 0.9).sum())
        sx.text(1.0 + count_dx / strip_w, y, f"{k10}/{len(d)}", fontsize=5.3, ha="right", va="center",
                transform=sx.get_yaxis_transform())
    sx.text(1.0 + count_dx / strip_w, top + 0.05, "In top 10%", fontsize=5.0, ha="right", va="bottom",
            transform=sx.get_yaxis_transform())
    sx.set_xticks([1, 10, 100, 1000, 10000]); sx.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    sx.set_yticks([]); sx.spines["left"].set_visible(False)
    sx.set_xlabel(f"FuncMap rank of the enriched hit (of {n:,} genes)", fontsize=5.5, labelpad=1.0)
    axis_style(sx)


# ── d, e helpers ────────────────────────────────────────────────────────────────────────────────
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


def uncrossed_order(px, py, lx, slots) -> list:
    """Assignment of points to label slots (ascending y) with the fewest crossing leader lines (exhaustive up
    to 7 labels, else pairwise-swap search), ties broken by total vertical leader length."""
    n = len(px)

    def cross(a, b):
        (x1, y1, x2, y2), (x3, y3, x4, y4) = a, b
        d = lambda ax, ay, bx, by, cx, cy: (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)  # noqa: E731
        return (d(x1, y1, x2, y2, x3, y3) * d(x1, y1, x2, y2, x4, y4) < 0) and \
               (d(x3, y3, x4, y4, x1, y1) * d(x3, y3, x4, y4, x2, y2) < 0)

    def cost(perm):
        segs = [(px[i], py[i], lx, slots[k]) for k, i in enumerate(perm)]
        return (sum(cross(segs[a], segs[b]) for a in range(n) for b in range(a + 1, n)),
                sum(abs(py[i] - slots[k]) for k, i in enumerate(perm)))

    if n > 7:
        perm = list(np.argsort(py)); best = cost(perm); improved = True
        while improved:
            improved = False
            for a in range(n):
                for b in range(a + 1, n):
                    cand = perm.copy(); cand[a], cand[b] = cand[b], cand[a]
                    c = cost(cand)
                    if c < best:
                        perm, best, improved = cand, c, True
        return perm
    best = None
    for perm in permutations(range(n)):
        c = cost(perm)
        if best is None or c < best[0]:
            best = (c, list(perm))
    return best[1]


def label_points(ax, a: pd.DataFrame, ext) -> None:
    """Italic gene labels in one column per side of the panel, ordered so leader lines do not cross, spread to
    a minimum spacing and kept inside the axes. a: columns gene, x, y, call."""
    if a.empty:
        return
    x_mid = 0.5 * (ext[0] + ext[1]); span_y = ext[3] - ext[2]; span_x = ext[1] - ext[0]
    for t in a.itertuples():
        ax.scatter(t.x, t.y, s=9, color=COLOUR_OF[t.call], edgecolor="white", lw=0.3, zorder=4)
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
                        arrowprops=dict(arrowstyle="-", lw=0.35, color=COLOUR_OF[t.call], shrinkA=0.8, shrinkB=1.2))


# ── d, e ────────────────────────────────────────────────────────────────────────────────────────
def panels_de(fig, genes, y_top):
    side = 31.0
    for s, title in SCREENS_DE:
        ax = fig.add_axes(rect(DE_X[s], y_top + 10.5, side, side))
        d = genes[genes.screen.eq(s)]
        x_all, y_all = d.log2fc.to_numpy(float), 100 * d.pct.to_numpy(float)
        h = d[d.enriched_hit.eq(1)]
        a = pd.DataFrame(dict(gene=h.gene, x=h.log2fc, y=100 * h.pct,
                              call=[TIER_LABEL[tier_of(p)] for p in h.pct]))
        lo_x, hi_x = np.percentile(x_all, Q)
        lo_x, hi_x = min(lo_x, a.x.min()), max(hi_x, a.x.max())
        px = 0.06 * (hi_x - lo_x)
        ext = (lo_x - px, hi_x + px, -2.0, 102.0)
        k = [int((a.y >= c).sum()) for c in CUTS]
        ax.hexbin(x_all, y_all, gridsize=(30, 26), extent=ext, cmap=DENSITY, bins="log", mincnt=1,
                  linewidths=0, rasterized=True, zorder=1)
        for c in CUTS:
            ax.axhline(c, color=ts.RULE, lw=0.35, ls=(0, (1.6, 1.4)), zorder=0)
        ax.axvline(0, color=ts.RULE, lw=0.4, ls=(0, (2, 1.5)), zorder=0)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_yticks([0, 25, 50, 75, 90, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "90", "100"])
        ticks = nice_ticks(*ext[:2])
        ax.xaxis.set_ticks(ticks)
        ax.xaxis.set_major_formatter(decimal_formatter(ticks))
        axis_style(ax)
        ax.text(0.5, 1.15, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.5)
        ax.text(0.5, 1.03, f"Enriched hits in top 10%: {k[1]} of {len(a)}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=5.0, color=ts.MUTED)
        ax.set_xlabel("Measured log2 fold change", fontsize=5.5, labelpad=1.0)
        if s in (66, 100):
            ax.set_ylabel("FuncMap rank (percentile)", fontsize=5.5, labelpad=1.0)
        label_points(ax, a, ext)
        for t in a.itertuples():
            ax.scatter(t.x, t.y, s=13, marker="^", color=COLOUR_OF[t.call], edgecolor="white", lw=0.3, zorder=6)
    # key shared by c-e
    kx = fig.add_axes(rect(148.0, y_top + 16.0, 31.0, 24.0)); kx.axis("off")
    kx.set_xlim(0, 31); kx.set_ylim(0, 24)
    kx.text(0, 23.0, "Enriched hits, FuncMap rank", fontsize=5.0, color=ts.MUTED, va="center")
    for i, (lab, c) in enumerate(zip(TIER_LABEL, TIER_COLOUR)):
        y = 19.6 - 3.1 * i
        kx.scatter(1.2, y, s=13, marker="^", color=c, edgecolor="white", lw=0.3)
        kx.text(3.0, y, lab, fontsize=5.3, va="center")
    kx.add_patch(Rectangle((0.3, 8.7), 1.8, 1.6, fc=DENSITY_KEY, ec="none"))
    kx.text(3.0, 9.5, "Other genes (density)", fontsize=5.3, va="center")
    kx.plot([0.1, 2.3], [6.1, 6.1], color=ts.RULE, lw=0.35, ls=(0, (1.6, 1.4)))
    kx.text(3.0, 6.1, "90th / 99th percentile", fontsize=5.3, va="center")


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    frame = load_metrics()
    genes = load_genes()
    fig = plt.figure(figsize=(W * ts.MM, PAGE_H * ts.MM))
    method_key(fig)
    yb, yc, yd = 9.5, 33.5, 72.0                       # top of b, c, d within the b-e block (mm)
    panel_b(fig, frame, yb)
    panel_c(fig, genes, yc)
    panels_de(fig, genes, yd)
    for letter, y in (("b", yb + 4.0), ("c", yc + 3.5), ("d", yd + 3.0)):
        ts.panel_letter(fig, letter, x=1.5 / W, y=1 - (A_H + y) / PAGE_H, va="baseline")
    ts.panel_letter(fig, "e", x=57.0 / W, y=1 - (A_H + yd + 3.0) / PAGE_H, va="baseline")
    fig.text(6.0 / W, 1 - (A_H + yd + 3.0) / PAGE_H, "IFN-γ", fontsize=6.0, va="baseline")
    fig.text(61.5 / W, 1 - (A_H + yd + 3.0) / PAGE_H, "T cell abundance", fontsize=6.0, va="baseline")
    out = ts.save(fig, Path(out_dir) / "Figure6")
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "out"), help="output directory (default: figures/out)")
    print(*main(ap.parse_args().out), sep="\n")
