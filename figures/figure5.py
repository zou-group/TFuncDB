#!/usr/bin/env python3
"""Figure 5 -- hit recovery: FuncMap versus nine comparison methods, and FuncMap by phenotype category.

    python figures/figure5.py [--out DIR]          # default: figures/out/Figure5.{pdf,svg,png}

Panels
  a-c  AUROC, precision and recall among the top 200 genes (k = 200) for enriched (left) and depleted (right)
       hits; Task 1 (pooled), Task 2 and Task 3 at K = 10 and K = 50 measured genes.  Bar = mean over the five runs of the study-equal
       mean, line = s.d. over the runs.  Stars on FuncMap's bar only, when FuncMap is the best method and ahead
       of every other method at q < 0.05; the stars give the weakest (largest) q among those contrasts.
       q = Benjamini-Hochberg within the Figure 5 family of 472 contrasts (two-sided sign-flip permutation
       test of the per-study FuncMap - baseline difference; column q_bh of paired.csv).
       * q < 0.05, ** q < 0.01, *** q < 0.001.
  d    FuncMap's hit AUROC (enriched / depleted) and Spearman rho of the effect by the target screen's
       phenotype category; Task 1 pooled, Task 2 and Task 3 at K = 50.  "Studies" = most studies in any cell
       of the row.

Inputs (all inside the repository)
  ../funcmap/benchmark/results/summary/summary.csv    rows figure == "directional"  (bars, s.d.)
  ../funcmap/benchmark/results/summary/paired.csv     rows figure == "directional"  (q values -> stars)
  source_data/figure5/panel_d_phenotype.csv           panel d (written by maintainer/figure5_source_data.py)

FuncMap = H alone. This is the flattened form of the camera-ready script (Figure5_Halone_v2_k200: option "B_bars"
of figure5_audit_v9_options.py, driven by h_alone_figures_20261128/code/figure5_halone_k200.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import toby_style as ts  # noqa: E402

ts.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["savefig.bbox"] = "standard"
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})

BENCH = HERE.parent / "funcmap" / "benchmark" / "results" / "summary"
SOURCE = HERE / "source_data" / "figure5"
W, H = 180.0, 165.0                                   # page, mm

# ----------------------------------------------------------------------------------------------- methods
PAL = dict(deep_blue="#4C65A4", periwinkle="#8B8FCA", lavender="#B7AED9", pink="#E8C1CC", peach="#FFD7A8",
           orange="#F3A683", rose_brown="#B9786F", grey="#A3A3A8", rule="#6B7A8F")
GROUPS = [   # (key header, [(method id, key label, colour)])
    (None, [("gene_mean", "Gene mean", PAL["grey"])]),
    ("Traditional ML", [("knn", "kNN", to_hex(ts.tint(PAL["lavender"], 0.35))), ("svd", "SVD", PAL["lavender"]),
                        ("catboost", "CatBoost, fitted per screen", PAL["periwinkle"])]),
    ("Single-cell foundation models", [("stack_frozen", "Stack", to_hex(ts.tint(PAL["pink"], 0.45))),
                                       ("pie_frozen", "PIE", PAL["pink"])]),
    (None, [("assayformer_ours", "AssayFormer, trained on our database", PAL["peach"])]),
    ("Tabular foundation models", [("tabicl_native", "TabICL, pretrained", PAL["orange"]),
                                   ("kumo_small", "Kumo, pretrained", PAL["rose_brown"])]),
    (None, [("FuncMap", "FuncMap", PAL["deep_blue"])]),
]
METHODS = [m for _, mem in GROUPS for m, _, _ in mem]
COLORS = {m: c for _, mem in GROUPS for m, _, c in mem}

METRICS = ["AUROC", "P_at_200", "recall_at_200"]        # panel rows a, b, c
METRIC_LABEL = {"AUROC": "AUROC", "P_at_200": "Precision@200", "recall_at_200": "Recall@200"}
DIRS = ("E", "D")                                     # panel columns
DIRECTION = {"E": "Enriched hits", "D": "Depleted hits"}
SETTINGS = [(1, "pooled"), (2, "K10"), (2, "K50"), (3, "K10"), (3, "K50")]

# panel d
PHENO = ["proliferation", "persistence", "differentiation", "protein_expression", "trafficking"]
PHENO_LABEL = {"proliferation": "Proliferation", "persistence": "Persistence", "differentiation": "Differentiation",
               "protein_expression": "Protein expression", "trafficking": "Trafficking"}
DCELLS = [(1, "pooled", "Task 1"), (2, "K50", "Task 2"), (3, "K50", "Task 3")]
BLUE, BROWN = PAL["deep_blue"], PAL["rose_brown"]
CMAP_AUC = LinearSegmentedColormap.from_list("auc", ["#FFFFFF", ts.tint(BLUE, 0.55), BLUE])
CMAP_RHO = LinearSegmentedColormap.from_list("rho", ["#FFFFFF", ts.tint(BROWN, 0.55), BROWN])
AUC_LO, AUC_HI = 0.45, 1.00
RHO_LO, RHO_HI = 0.00, 0.60
LAB_W, CELL_W, N_W, GAP_W, ROW_H = 30.0, 12.4, 9.5, 3.5, 4.6


# -------------------------------------------------------------------------------------------------- data
def load_benchmark():
    """Mean / s.d. per (task, setting, metric, direction, method) and the significance mark per cell."""
    s = pd.read_csv(BENCH / "summary.csv", keep_default_na=False)
    o = s[s.figure.eq("directional")].rename(columns={"arm": "method", "mean_over_runs": "mean",
                                                       "sd_over_runs": "sd"}).copy()
    o["rung"] = o.rung.astype(int)
    o[["mean", "sd"]] = o[["mean", "sd"]].astype(float)
    assert o.n_runs.astype(int).eq(5).all() and set(o.method) == set(METHODS)
    p = pd.read_csv(BENCH / "paired.csv", keep_default_na=False)
    d = p[p.figure.eq("directional")].copy()
    d["rung"] = d.rung.astype(int)
    d[["diff", "q_bh"]] = d[["diff", "q_bh"]].astype(float)
    assert len(d) == 472, len(d)                      # the BH family of Figure 5
    marks = {}
    for key, vals in o.groupby(["rung", "setting", "metric", "direction"]):
        c = d[d.rung.eq(key[0]) & d.setting.eq(key[1]) & d.metric.eq(key[2]) & d.direction.eq(key[3])]
        c = c.set_index("baseline")
        assert set(c.index) == set(vals.method) - {"FuncMap"}, key
        top = vals.set_index("method")["mean"].idxmax()
        all_ahead = bool(((c["diff"] > 0) & (c["q_bh"] < 0.05)).all())
        marks[key] = stars(float(c["q_bh"].max())) if (top == "FuncMap" and all_ahead) else ""
    return o, marks


def load_panel_d() -> pd.DataFrame:
    t = pd.read_csv(SOURCE / "panel_d_phenotype.csv", keep_default_na=False)
    t["rung"] = t.rung.astype(int)
    return t


def stars(q: float) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def val(o, rung, s, metric, direction, m):
    r = o[o.rung.eq(rung) & o.setting.eq(s) & o.metric.eq(metric) & o.direction.eq(direction) & o.method.eq(m)]
    return (float(r["mean"].iloc[0]), float(r["sd"].iloc[0])) if len(r) else (np.nan, np.nan)


# ------------------------------------------------------------------------------------------------- axes
def tick_step(span: float) -> float:
    for s in (0.01, 0.02, 0.05, 0.1, 0.2):
        if span / s <= 5:
            return s
    return 0.25


def axis_limits(floor, need):
    """The top of the axis is a labelled tick; half step if a full step wastes > half a step and <= 6 labels."""
    step = tick_step(need - floor)
    upper = round(float(np.ceil(need / step - 1e-9) * step), 6)
    half = step / 2
    up_half = round(float(np.ceil(need / half - 1e-9) * half), 6)
    n_half = round((up_half - np.ceil(floor / half - 1e-9) * half) / half) + 1
    if upper - need > 0.5 * step and n_half <= 6:
        step, upper = half, up_half
    ticks = [round(k * step, 6) + 0.0 for k in range(int(np.ceil(floor / step - 1e-9)),
                                                      int(np.floor(upper / step + 1e-9)) + 1)]
    if abs(ticks[0] - floor) > 1e-9:
        ticks = [floor] + [t for t in ticks if t > floor + 0.75 * step]
    return upper, step, ticks


def set_yticks(ax, ticks):
    dec = max(1, max(len(f"{t:.3f}".rstrip("0").split(".")[1]) for t in ticks))
    ax.set_yticks(ticks, [f"{t:.{dec}f}" for t in ticks])
    ax.tick_params(axis="y", labelsize=5.0, pad=1.0, length=1.8, width=0.5)
    ax.minorticks_off()


def x_layout(gap_k=1.4, gap_t=2.6):
    """x of every (setting, method) bar along one axis; setting centres; first/last x of each task."""
    slots, centres, spans, x, prev_task = {}, {}, {}, 0.0, None
    for rung, s in SETTINGS:
        if prev_task is not None:
            x += gap_t if rung != prev_task else gap_k
        start = x
        for m in METHODS:
            slots[(rung, s, m)] = x
            x += 1.0
        centres[(rung, s)] = (start + x - 1.0) / 2
        spans.setdefault(rung, [start, x - 1.0])[1] = x - 1.0
        prev_task = rung
    return slots, centres, spans


def task_axis_labels(ax, centres, spans):
    ax.set_xticks(list(centres.values()), ["" if s == "pooled" else f"K = {s[1:]}" for (_, s) in centres])
    ax.tick_params(axis="x", length=0, pad=1.2, labelsize=5.0)
    tr = ax.get_xaxis_transform()
    for rung, (a, b) in spans.items():
        ax.plot([a - 0.4, b + 0.4], [-0.17] * 2, color=ts.INK, lw=0.4, transform=tr, clip_on=False)
        ax.text((a + b) / 2, -0.21, f"Task {rung}", ha="center", va="top", fontsize=5.3, transform=tr)


# ------------------------------------------------------------------------------------------------ pieces
def method_key(ax, y_top: float, line: float = 2.9) -> None:
    """One column per method group: muted header on the first line, members below (mm, y up)."""
    x = 9.0
    for (header, members), w in zip(GROUPS, [17.0, 31.0, 31.0, 38.0, 29.0, 14.0]):
        y = y_top
        if header:
            ax.text(x, y, header, fontsize=5.0, ha="left", va="center", color=ts.MUTED, zorder=6)
        y -= line
        for _, label, colour in members:
            ax.add_patch(Rectangle((x, y - 0.85), 2.8, 1.7, fc=colour, ec="none"))
            ax.text(x + 4.0, y, label, fontsize=5.0, ha="left", va="center", color=ts.INK, zorder=6)
            y -= line
        x += w


def bar_panel(fig, o, marks, metric, direction, rect, show_title):
    ax = fig.add_axes(rect)
    ax_h = rect[3] * H
    slots, centres, spans = x_layout()
    part = o[o.metric.eq(metric) & o.direction.eq(direction)
             & pd.Series(list(zip(o.rung, o.setting)), index=o.index).isin(SETTINGS)]
    lo = float((part["mean"] - part["sd"]).min())
    hi = float((part["mean"] + part["sd"]).max())
    floor = (0.5 if lo >= 0.5 else float(np.floor(lo / 0.05 + 1e-9) * 0.05)) if metric == "AUROC" else 0.0
    need = floor + (hi - floor) * ax_h / (ax_h - 3.0)  # 3 mm of head room for the stars
    upper, _, ticks = axis_limits(floor, need)
    for rung, s in SETTINGS:
        for m in METHODS:
            v, sd = val(o, rung, s, metric, direction, m)
            if not np.isfinite(v):                    # Stack / PIE not run at K = 10 (no Perturb-seq profile)
                continue
            x = slots[(rung, s, m)]
            ax.bar(x, v - floor, 0.8, bottom=floor, color=COLORS[m], lw=0, zorder=2)
            ax.errorbar(x, v, yerr=sd, fmt="none", ecolor=ts.INK, elinewidth=0.4, capsize=0, zorder=3)
            mk = marks[(rung, s, metric, direction)]
            if m == "FuncMap" and mk:
                ax.text(x, v + sd + 0.6 * (upper - floor) / ax_h, mk, ha="center", va="bottom", fontsize=5.5,
                        zorder=6, clip_on=False)
    if metric == "AUROC" and floor < 0.5:              # chance line when the axis starts below 0.5
        ax.axhline(0.5, color=PAL["rule"], lw=0.4, ls=(0, (2, 1.5)), zorder=0)
    for a, _ in list(spans.values())[1:]:             # thin separators between tasks
        ax.axvline(a - 1.3, color=ts.RULE, lw=0.3, zorder=0)
    xs = list(slots.values())
    ax.set_ylim(floor, upper)
    set_yticks(ax, ticks)
    ax.set_xlim(min(xs) - 0.8, max(xs) + 0.8)
    task_axis_labels(ax, centres, spans)
    if show_title:
        ax.set_title(DIRECTION[direction], fontsize=5.8, color=ts.MUTED, pad=4.5)


def heat_cell(ax, x, y, value, cmap, lo, hi, dark_above):
    ax.add_patch(Rectangle((x, y), CELL_W, ROW_H, fc=cmap((value - lo) / (hi - lo)), ec="white", lw=0.6))
    ax.text(x + CELL_W / 2, y + ROW_H / 2, f"{value:.2f}", ha="center", va="center", fontsize=5.5,
            color="white" if value > dark_above else ts.INK, zorder=5)


def panel_d(fig, d_top: float, t: pd.DataFrame) -> None:
    fig.text(1.5 / W, 1 - d_top / H, "d", fontsize=8, fontweight="bold", va="baseline")
    fig.text(5.5 / W, 1 - d_top / H, "FuncMap by the target screen's phenotype category", fontsize=6.0,
             va="baseline")
    y_top = d_top + 2.0
    head_h, table_h, key_h = 11.0, len(PHENO) * ROW_H, 7.0
    total = head_h + table_h + key_h
    width = LAB_W + 6 * CELL_W + N_W + GAP_W + 3 * CELL_W + N_W
    xb_0 = (W - width) / 2 + LAB_W                    # hit-AUROC block (left)
    xb_n = xb_0 + 6 * CELL_W
    x0 = xb_n + N_W + GAP_W                           # Spearman block (right)
    xa_n = x0 + 3 * CELL_W
    ax = fig.add_axes([0, 1 - (y_top + total) / H, 1, total / H])
    ax.set_xlim(0, W); ax.set_ylim(0, total); ax.axis("off")
    top = total

    def header(xl, xr, text, y):
        ax.plot([xl + 0.6, xr - 0.6], [y] * 2, color=ts.INK, lw=0.5)
        ax.text((xl + xr) / 2, y + 0.5, text, ha="center", va="bottom", fontsize=5.5)

    header(xb_0, xb_n, "Hit AUROC", top - 3.0)
    header(x0, xa_n, "Spearman ρ, effect size", top - 3.0)
    y_dir, y_task = top - 6.4, top - 9.8
    for k, dname in enumerate(("Enriched", "Depleted")):
        ax.text(xb_0 + (k * 3 + 1.5) * CELL_W, y_dir, dname, ha="center", va="bottom", fontsize=5.3, color=ts.MUTED)
    for j, (_, _, tlabel) in enumerate(DCELLS):
        ax.text(x0 + (j + 0.5) * CELL_W, y_task, tlabel, ha="center", va="bottom", fontsize=5.3, color=ts.MUTED)
        for k in range(2):
            ax.text(xb_0 + (k * 3 + j + 0.5) * CELL_W, y_task, tlabel, ha="center", va="bottom", fontsize=5.3,
                    color=ts.MUTED)
    for xn in (xa_n, xb_n):
        ax.text(xn + N_W / 2, y_task, "Studies", ha="center", va="bottom", fontsize=5.3, color=ts.MUTED)

    hit = t[t.block.eq("hit_auroc")]
    rho = t[t.block.eq("spearman_rho")]
    for i, s in enumerate(PHENO):
        yb = top - head_h - (i + 1) * ROW_H
        ax.text(xb_0 - 1.5, yb + ROW_H / 2, PHENO_LABEL[s], ha="right", va="center", fontsize=5.5)
        n_hit = []
        for k, direction in enumerate(DIRS):
            for j, (rung, setting, _) in enumerate(DCELLS):
                r = hit[hit.rung.eq(rung) & hit.setting.eq(setting) & hit.direction.eq(direction)
                        & hit.stratum.eq(s)].iloc[0]
                n_hit.append(int(r.n_studies))
                heat_cell(ax, xb_0 + (k * 3 + j) * CELL_W, yb, float(r["mean"]), CMAP_AUC, AUC_LO, AUC_HI, 0.80)
        ax.text(xb_n + N_W / 2, yb + ROW_H / 2, str(max(n_hit)), ha="center", va="center", fontsize=5.5)
        g = rho[rho.stratum.eq(s)]
        for j, (rung, setting, _) in enumerate(DCELLS):
            r = g[g.rung.eq(rung) & g.setting.eq(setting)].iloc[0]
            heat_cell(ax, x0 + j * CELL_W, yb, float(r["mean"]), CMAP_RHO, RHO_LO, RHO_HI, 0.42)
        ax.text(xa_n + N_W / 2, yb + ROW_H / 2, str(int(g.n_studies.max())), ha="center", va="center",
                fontsize=5.5)

    def colour_key(x, cmap, lo, hi, ticks, label):
        cw, ch, cy = 24.0, 1.8, 2.6
        ax.imshow(np.linspace(0, 1, 128)[None, :], cmap=cmap, aspect="auto", extent=(x, x + cw, cy, cy + ch),
                  zorder=3)
        ax.add_patch(Rectangle((x, cy), cw, ch, fc="none", ec=ts.RULE, lw=0.4, zorder=4))
        for tk in ticks:
            f = (tk - lo) / (hi - lo)
            ax.plot([x + f * cw] * 2, [cy - 0.5, cy], color=ts.INK, lw=0.4, zorder=5)
            ax.text(x + f * cw, cy - 0.9, f"{tk:g}", ha="center", va="top", fontsize=5.0)
        ax.text(x + cw + 1.8, cy + ch / 2, label, ha="left", va="center", fontsize=5.3)

    colour_key(xb_0, CMAP_AUC, AUC_LO, AUC_HI, (0.5, 1.0), "AUROC")
    colour_key(x0, CMAP_RHO, RHO_LO, RHO_HI, (0, 0.3, 0.6), "Spearman ρ")


# ------------------------------------------------------------------------------------------------- page
def make_figure():
    o, marks = load_benchmark()
    t = load_panel_d()
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    key = fig.add_axes([0, 0, 1, 1]); key.set_xlim(0, W); key.set_ylim(0, H); key.axis("off")
    method_key(key, H - 2.5)
    x_l, x_gap = 12.0, 9.0
    ax_w = (W - x_l - x_gap - 2.0) / 2
    ax_h, row_pitch, y0 = 19.0, 32.0, 19.5
    for i, metric in enumerate(METRICS):
        top = y0 + i * row_pitch
        fig.text(1.5 / W, 1 - top / H, "abc"[i], fontsize=8, fontweight="bold", va="baseline")
        fig.text(5.5 / W, 1 - top / H, METRIC_LABEL[metric], fontsize=6.0, va="baseline")
        for k, direction in enumerate(DIRS):
            x0 = x_l + k * (ax_w + x_gap)
            bar_panel(fig, o, marks, metric, direction,
                      [x0 / W, 1 - (top + 3.0 + ax_h) / H, ax_w / W, ax_h / H], show_title=(i == 0))
    panel_d(fig, y0 + 3 * row_pitch + 3.5, t)
    return fig


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    fig = make_figure()
    paths = ts.save(fig, Path(out_dir) / "Figure5")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "out")
    for p in main(ap.parse_args().out):
        print(p)
