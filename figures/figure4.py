#!/usr/bin/env python3
"""Figure 4: FuncMap against baselines on the three benchmark tasks.

    python figures/figure4.py [--out DIR]          # default: figures/out/

Panels
  a  schematic of the three tasks (drawn procedurally; illustrative values only) and the method key
  b  Task 1 (imputation): Spearman rho and pooled-hit AUROC, every method
  c  Task 2 (unseen screen), K = 10 and K = 50 revealed genes
  d  Task 3 (unseen study),  K = 10 and K = 50 revealed genes

Data (all inside the repository, nothing else is read)
  ../funcmap/benchmark/results/summary/summary.csv   bar height = mean over the five runs (mean_over_runs),
                                                     error line = s.d. over the five runs (sd_over_runs, ddof 1)
  ../funcmap/benchmark/results/summary/paired.csv    significance: per study FuncMap - baseline averaged over the runs,
                                                     two-sided sign-flip permutation test over studies, Benjamini-Hochberg
                                                     q within the 111 contrasts of this figure family (column q_bh);
                                                     95% percentile study bootstrap (ci_low, ci_high)
  Only rows with figure == "overall" are used.

Significance marks: stars above a baseline bar (* q < 0.05, ** q < 0.01, *** q < 0.001) when FuncMap is ahead
(diff > 0), the bootstrap interval is above zero and q < 0.05; nothing otherwise.  When the FuncMap vs runner-up
contrast is not significant, a bracket labelled "n.s." joins the two bars.

Axes: Spearman from 0, AUROC from chance (0.5); the upper limit leaves fixed headroom (3 mm for stars, 7 mm with a
bracket) and is then rounded up to the next tick step, so every axis ends on a labelled tick.

FuncMap = H alone. This script is the flattened camera-ready version (Figure4_audit_v8, as rendered by
rerun_auditfix_20261120/code/d/figure4_audit_v8.py from h_alone_figures_20261128/source_data/figure4).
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
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

plt.rcParams["savefig.bbox"] = "standard"
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})

RESULTS = HERE.parent / "funcmap" / "benchmark" / "results" / "summary"

W, H = 180.0, 168.0                  # figure size (mm)
AXIS_H = 28.0                        # height of every bar panel (mm)
HEADROOM_BRACKET_MM = 7.0            # headroom above the highest mean + s.d. when the n.s. bracket is drawn
HEADROOM_STARS_MM = 3.0              # headroom when only stars are drawn
STEPS = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2)

# ------------------------------------------------------------------------------------------- methods and colours
P = dict(magenta="#A85A9E", pink="#D88FB8", green="#7CB997", blue="#6AA3C7", periwinkle="#8FA8D7",
         pale_blue="#C4D7EB", grey="#B7BFCB", slate_mid="#6B7A8F")
_hex = to_hex
GROUPS = [  # (group header or None, [(method id, key label, colour)])
    (None, [("gene_mean", "Gene mean", _hex(ts.shade(P["grey"], 0.12)))]),
    ("Traditional ML", [("knn", "kNN", _hex(ts.tint(P["blue"], 0.5))), ("svd", "SVD", P["blue"]),
                        ("catboost", "CatBoost, fitted per screen", _hex(ts.shade(P["blue"], 0.3)))]),
    ("Single-cell foundation models", [("stack_frozen", "Stack", _hex(ts.tint(P["periwinkle"], 0.45))),
                                       ("pie_frozen", "PIE", P["periwinkle"])]),
    (None, [("assayformer_ours", "AssayFormer, trained on our database", P["green"])]),
    ("Tabular foundation models", [("tabicl_native", "TabICL, pretrained", _hex(ts.tint(P["pink"], 0.35))),
                                   ("kumo_small", "Kumo, pretrained", P["pink"])]),
    (None, [("FuncMap", "FuncMap", P["magenta"])]),
]
METHODS = [m for _, members in GROUPS for m, _, _ in members]
COLORS = {m: c for _, members in GROUPS for m, _, c in members}
KEY = {m: label for _, members in GROUPS for m, label, _ in members}
SHORT = {**KEY, "catboost": "CatBoost", "assayformer_ours": "AssayFormer", "tabicl_native": "TabICL",
         "kumo_small": "Kumo"}
GROUP_OF = {m: i for i, (_, members) in enumerate(GROUPS) for m, _, _ in members}
OURS = "FuncMap"
METRIC_LABEL = {"rho": "Spearman ρ", "auc": "Pooled-hit AUROC"}
TASK = {1: "Task 1: imputation", 2: "Task 2: unseen screen", 3: "Task 3: unseen study"}
# (panel letter, task, settings shown, top of the row in mm)
ROWS = [("b", 1, ["pooled"], 46.0), ("c", 2, ["K10", "K50"], 92.0), ("d", 3, ["K10", "K50"], 131.0)]
BLOCKS = {"rho": 12.0, "auc": 102.0}      # left edge (mm) of the Spearman and AUROC blocks
BLOCK_W, BLOCK_GAP = 76.0, 9.0


# ------------------------------------------------------------------------------------------- data
def load(results: Path = RESULTS) -> tuple[pd.DataFrame, dict]:
    """Bar values (mean, s.d. over five runs) and the significance table, figure family "overall"."""
    s = pd.read_csv(results / "summary.csv")
    o = s[s.figure.eq("overall")].rename(columns={"arm": "method", "mean_over_runs": "mean", "sd_over_runs": "sd"})
    assert o.n_runs.eq(5).all() and set(o.method) == set(METHODS)
    # consistency check against the per-run table
    r = pd.read_csv(results / "runs.csv")
    r = r[r.figure.eq("overall")].groupby(["rung", "setting", "metric", "arm"])["mean"].agg(["mean", "std", "size"])
    chk = o.set_index(["rung", "setting", "metric", "method"])
    r.index.names = chk.index.names
    chk = chk.join(r, rsuffix="_runs")
    assert chk["size"].eq(5).all() and np.allclose(chk["mean_runs"], chk["mean"]) and np.allclose(chk["std"], chk["sd"])

    d = pd.read_csv(results / "paired.csv")
    d = d[d.figure.eq("overall")]
    assert len(d) == 111                                    # the BH family of this figure
    sig = {}
    for row in d.itertuples():
        ahead = row.diff > 0 and row.ci_low > 0 and row.q_bh < 0.05
        sig[(row.rung, row.setting, row.metric, row.baseline)] = dict(q=row.q_bh, mark=stars(row.q_bh) if ahead else "")
    return o, sig


def stars(q: float) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


# ------------------------------------------------------------------------------------------- drawing helpers
def text(ax, x, y, s, size=5.0, ha="center", va="center", colour=None, **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=colour or ts.INK, zorder=kw.pop("zorder", 6), **kw)


def tick_step(span: float, most: int = 4) -> float:
    for s in STEPS:
        if span / s <= most:
            return s
    return 0.5


def positions(order: list[str], pitch: float = 1.0, gap_methods: float = 0.35) -> dict:
    """x position per method: bars side by side, a small gap between method groups."""
    xs, x, prev = {}, 0.0, None
    for m in order:
        if prev is not None and GROUP_OF[m] != GROUP_OF[prev]:
            x += gap_methods
        xs[m] = x
        x += pitch
        prev = m
    return xs


def star_text(ax, x: float, y: float, mark: str, pitch_mm: float) -> None:
    """Stars above a bar: one line when the bar pitch allows, otherwise stacked."""
    if not mark:
        return
    s = mark if pitch_mm >= 2.6 or len(mark) == 1 else "\n".join(mark)
    ax.text(x, y, s, ha="center", va="bottom", fontsize=5.0, color=ts.INK, linespacing=0.42, zorder=6, clip_on=False)


def bracket(ax, x0: float, x1: float, y: float, h: float, label: str) -> None:
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color=ts.INK, lw=0.5, zorder=6, clip_on=False,
            solid_capstyle="butt")
    ax.text((x0 + x1) / 2, y + 0.2 * h, label, ha="center", va="bottom", fontsize=5.0, color=ts.INK, zorder=6,
            clip_on=False)


def grouped_legend(ax, x0: float, y0: float, line: float = 3.05, size: float = 5.0, swatch=(2.8, 1.7)) -> None:
    """Method key with group headers (muted) above their members; mm coordinates."""
    y = y0
    for header, members in GROUPS:
        if header:
            text(ax, x0, y, header, size=size, ha="left", colour=ts.MUTED)
            y -= line
        for m, label, colour in members:
            indent = 1.6 if header else 0.0
            ax.add_patch(Rectangle((x0 + indent, y - swatch[1] / 2), swatch[0], swatch[1], fc=colour, ec="none"))
            text(ax, x0 + indent + swatch[0] + 1.3, y, label, size=size, ha="left")
            y -= line


# ------------------------------------------------------------------------------------------- panel a (schematic)
SCHEMATIC = ts.diverging()           # the house signed-effect scale (red = gene promotes), as in Figure 1a


def panel_a(fig, top: float = 0.0, height: float = 42.0) -> None:
    ax = fig.add_axes([0, (H - top - height) / H, 1, height / H])
    ax.set_xlim(0, W); ax.set_ylim(0, height); ax.axis("off")
    studies = [("1", 3), ("2", 2), ("3", 2)]
    n_genes, cell = 9, 2.35
    pattern = np.array([-1.4, -0.9, -0.4, 0.0, 0.35, 0.8, 1.3])          # illustrative values, not data
    values = np.vstack([np.roll(pattern, s) for s in range(n_genes)])
    held, anchors = {2, 6}, {0, 3, 7}
    tasks = [("1", "Imputation", "20% of target-screen genes held out", "Other screens remain available"),
             ("2", "Unseen screen", "Whole screen held out; K genes revealed", "Sibling readout screens removed"),
             ("3", "Unseen study", "Whole screen held out; K genes revealed", "Every study screen removed")]

    def matrix(x0: float, y0: float, mode: str) -> float:
        cols, x = [], x0
        for si, (_, count) in enumerate(studies):
            for c in range(count):
                cols.append((si, c, x)); x += cell
            x += 1.6
        for j, (si, c, xp) in enumerate(cols):
            removed = (mode == "2" and si == 0 and c == 1) or (mode == "3" and si == 0 and c > 0)
            for g in range(n_genes):
                yp = y0 + (n_genes - 1 - g) * cell
                colour = SCHEMATIC(0.5 + 0.42 * np.tanh(values[g, j]))
                if j == 0:                                           # the target screen
                    shown = g not in held if mode == "1" else g in anchors
                    if shown:
                        ax.add_patch(Rectangle((xp, yp), cell, cell, fc=colour, ec="white", lw=0.3))
                    else:
                        ax.add_patch(Rectangle((xp, yp), cell, cell, fc="white", ec=ts.INK, lw=0.3))
                        text(ax, xp + cell / 2, yp + cell / 2, "?", size=5.0)
                elif removed:                                        # screens removed for this task
                    ax.add_patch(Rectangle((xp, yp), cell, cell, fc=ts.ABSENT, ec="white", lw=0.3, hatch="//////"))
                else:
                    ax.add_patch(Rectangle((xp, yp), cell, cell, fc=ts.tint(colour, 0.35), ec="white", lw=0.3))
        ax.add_patch(Rectangle((x0 - 0.4, y0 - 0.4), cell + 0.8, n_genes * cell + 0.8, fc="none", ec=ts.INK, lw=0.7))
        for si, (name, _) in enumerate(studies):
            ps = [xp for i, _, xp in cols if i == si]
            text(ax, (ps[0] + ps[-1] + cell) / 2, y0 + n_genes * cell + 1.6, name)
        text(ax, x0 - 1.2, y0 + n_genes * cell + 1.6, "Study", ha="right")
        text(ax, x0 + cell / 2, y0 - 1.8, "Target")
        return x

    mx, step, my = 12.0, 42.5, height - 32.0
    for i, (num, name, l1, l2) in enumerate(tasks):
        x0 = mx + i * step
        right = matrix(x0, my, num)
        centre = (x0 + right - 1.0) / 2
        text(ax, centre, height - 4.4, f"Task {num}: {name}", size=6.5)
        text(ax, centre, my - 5.4, l1)
        text(ax, centre, my - 7.9, l2)
    text(ax, mx - 2.2, my + n_genes * cell / 2, "Genes", size=5.5, rotation=90)
    grouped_legend(ax, 136.0, height - 3.0)
    ts.panel_letter(fig, "a", x=1.5 / W, y=1 - (top + 4.2) / H, va="baseline")


# ------------------------------------------------------------------------------------------- one bar panel
def draw_bars(ax, vals: pd.DataFrame, key: tuple, sig: dict) -> dict:
    task, setting, metric = key
    xs = positions([m for m in METHODS if m in vals.index])
    ax.set_xlim(min(xs.values()) - 0.7, max(xs.values()) + 0.7)
    lo = float((vals["mean"] - vals["sd"]).min())
    high = float((vals["mean"] + vals["sd"]).max())
    floor = 0.0 if metric == "rho" and lo >= 0 else 0.5 if metric == "auc" and lo >= 0.5 else None
    step = tick_step(high - (floor if floor is not None else lo))
    floor = floor if floor is not None else float(np.floor(lo / step) * step)

    runner = vals.drop(index=OURS).sort_values("mean", ascending=False).index[0]
    draw_bracket = not sig[(task, setting, metric, runner)]["mark"]       # only for an n.s. FuncMap - runner-up
    head = HEADROOM_BRACKET_MM if draw_bracket else HEADROOM_STARS_MM
    need = floor + (high - floor) * AXIS_H / (AXIS_H - head)
    upper = round(float(np.ceil(need / step - 1e-9) * step), 6)            # the top of the axis is a labelled tick
    half = step / 2
    up_half = round(float(np.ceil(need / half - 1e-9) * half), 6)
    if upper - need > 0.5 * step and round((up_half - floor) / half) + 1 <= 6:
        step, upper = half, up_half                                        # rounding up would waste > half a step
    mm = (upper - floor) / AXIS_H                                          # data units per mm
    pitch = ax.get_position().width * W / (ax.get_xlim()[1] - ax.get_xlim()[0])

    tops = {}
    for m, x in xs.items():
        mean, sd = float(vals.loc[m, "mean"]), float(vals.loc[m, "sd"])
        ax.bar(x, mean - floor, 0.78, bottom=floor, color=COLORS[m], lw=0, zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=ts.INK, elinewidth=0.45, capsize=0, zorder=3)
        tops[m] = mean + sd
        if m != OURS:
            star_text(ax, x, mean + sd + 0.3 * mm, sig[(task, setting, metric, m)]["mark"], pitch)
    if draw_bracket:
        bracket(ax, xs[runner], xs[OURS], max(tops[OURS], tops[runner]) + 1.2 * mm, 0.8 * mm, "n.s.")

    ax.set_ylim(floor, upper)
    ticks = [round(k * step, 6) + 0.0
             for k in range(int(np.ceil(floor / step - 1e-9)), int(np.floor(upper / step + 1e-9)) + 1)]
    assert abs(ticks[-1] - upper) < 1e-9
    dec = max(1, len(f"{step:.3f}".rstrip("0").split(".")[1]))
    ax.set_yticks(ticks, [f"{t:.{dec}f}" for t in ticks])
    ax.tick_params(axis="y", labelsize=5.0, pad=1.0, length=1.8, width=0.5)
    ax.minorticks_off()
    if metric == "auc" and floor < 0.5:
        ax.axhline(0.5, color=P["slate_mid"], lw=0.4, ls=(0, (2, 1.5)), zorder=0)
    return xs


# ------------------------------------------------------------------------------------------- figure
def build(o: pd.DataFrame, sig: dict):
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    panel_a(fig)
    for letter, task, settings, top in ROWS:
        fig.text(1.5 / W, 1 - top / H, letter, fontsize=8, fontweight="bold", va="baseline")
        fig.text(5.5 / W, 1 - top / H, TASK[task], fontsize=6.0, va="baseline")
        y0 = 1 - (top + 3.0 + AXIS_H) / H
        for metric, bx in BLOCKS.items():
            n = len(settings)
            cell_w = (BLOCK_W - (n - 1) * BLOCK_GAP) / n
            for i, setting in enumerate(settings):
                vals = o[o.rung.eq(task) & o.metric.eq(metric) & o.setting.eq(setting)].set_index("method")
                ax = fig.add_axes([(bx + i * (cell_w + BLOCK_GAP)) / W, y0, cell_w / W, AXIS_H / H])
                xs = draw_bars(ax, vals, (task, setting, metric), sig)
                if task == 1:
                    ax.set_xticks(list(xs.values()), [SHORT[m] for m in xs], rotation=45, ha="right",
                                  rotation_mode="anchor")
                    ax.tick_params(axis="x", length=0, pad=1.2, labelsize=5.0)
                else:
                    ax.set_xticks([np.mean(ax.get_xlim())], [f"K = {setting[1:]}"])
                    ax.tick_params(axis="x", length=0, pad=1.2, labelsize=5.5)
                if i == 0:
                    ax.set_ylabel(METRIC_LABEL[metric], labelpad=2.2, fontsize=6.0)
    return fig


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    o, sig = load()
    fig = build(o, sig)
    paths = ts.save(fig, Path(out_dir) / "Figure4")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "out")
    for p in main(ap.parse_args().out):
        print(p)
