"""Figure 2 -- T-Cell Curator benchmark against general-purpose agents: panels c and d.

Panels a and b of the paper (pipeline schematics) are artwork and are not part of this repository.
Page: 180 x 54 mm (the bottom row of the published 180 x 170 mm figure; panel letters as in the paper).

  c     Pooled performance of T-Cell Curator, Claude Opus 4.8 and GPT-5.5 on the 10-study
        benchmark, with 95% cluster-bootstrap intervals over studies (10,000 resamples).
  d     Paired differences, Curator minus each baseline: point = pooled difference,
        line = 95% cluster-bootstrap interval; right column = exact one-sided Wilcoxon
        signed-rank P over the 10 per-study values (unadjusted; ** P < 0.01, * P < 0.05).

Data: source_data/figure2/panel_c.csv and panel_d.csv (the plotted values; per_study.csv holds the per-study
values they are computed from). maintainer/figure2_source_data.py writes them from
../curation/benchmark/published/figure2_per_study.json with the statistics code that produced the published
tables (../curation/benchmark/compare.py: pooled metrics, seeded bootstrap, exact Wilcoxon), so the plotted
values equal Tables 1-2 of ../curation/benchmark/published/FINAL_COMPARISON.md.
GPT-5.5 cost is on the no-cache basis, as in the paper.

Run:  python figures/figure2.py [--out DIR]      (default DIR = figures/out)
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import toby_style as ts  # noqa: E402

ts.apply()
import matplotlib.pyplot as plt  # noqa: E402  (pyplot after ts.apply)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory as blend  # noqa: E402

BENCH = HERE.parent / "curation" / "benchmark"

# ───────────────────────────────────────────────────────────────── statistics
ARMS = ["curator_v16", "claude_opus_4_8", "gpt_5_5"]
BASELINES = ["claude_opus_4_8", "gpt_5_5"]
# figure label -> compare.py metric key
METRIC_KEY = {"F1": "F1", "Precision": "precision", "Recall": "recall",
              "Exact field accuracy": "exact", "Descriptive field accuracy": "drec",
              "Cost": "cost"}
PER_STUDY_KEY = {"F1": "f1", "precision": "p", "recall": "r", "exact": "exact",
                 "drec": "drec", "cost": "cost"}


def load_compare_module():
    """Import ../curation/benchmark/compare.py (standard library only) by file path."""
    spec = importlib.util.spec_from_file_location("benchmark_compare", BENCH / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def benchmark_statistics():
    """Return (table1, table2) exactly as compare.published_tables computes them.

    table1[metric][arm] = (estimate, lo, hi)          95% cluster bootstrap, seed 0
    table2[metric][baseline] = (diff, lo, hi, p)      Curator - baseline; bootstrap seed 1;
                                                      exact one-sided Wilcoxon p
    compare.py reseeds with 1 before every Table 2 row, so all rows of one comparison share
    the same resampled study sets; one pass per comparison therefore reproduces every row.
    """
    cmp = load_compare_module()
    pub = cmp.load_published("nocache")
    S = {a: pub[a][1] for a in ARMS}
    studies, nb = cmp.STUDIES, cmp.NB
    keys = list(METRIC_KEY.values())

    table1 = {m: {} for m in METRIC_KEY}
    for a in ARMS:
        pt = cmp.pooled(S[a], studies)
        ci = cmp.boot(studies, lambda sel, a=a: cmp.pooled(S[a], sel))   # seed 0
        for m, k in METRIC_KEY.items():
            table1[m][a] = (pt[k], ci[k][0], ci[k][1])

    table2 = {m: {} for m in METRIC_KEY}
    x = "curator_v16"
    for y in BASELINES:
        random.seed(1)
        draws = {k: [] for k in keys}
        for _ in range(nb):
            sel = [random.choice(studies) for _ in studies]
            px, py = cmp.pooled(S[x], sel), cmp.pooled(S[y], sel)
            for k in keys:
                draws[k].append(px[k] - py[k])
        ptx, pty = cmp.pooled(S[x], studies), cmp.pooled(S[y], studies)
        for m, k in METRIC_KEY.items():
            d = sorted(draws[k])
            per_x = [S[x][s][PER_STUDY_KEY[k]] for s in studies]
            per_y = [S[y][s][PER_STUDY_KEY[k]] for s in studies]
            dx = [a - b for a, b in zip(per_x, per_y)]
            alt = "less" if k == "cost" else "greater"     # pre-specified: Curator better/cheaper
            table2[m][y] = (ptx[k] - pty[k], d[int(0.025 * nb)], d[int(0.975 * nb) - 1],
                            cmp.wilcoxon(dx, alt))
    return table1, table2


def load_source_data(folder: Path = HERE / "source_data" / "figure2"):
    """(table1, table2) in the structure of benchmark_statistics(), read from source_data/figure2/."""
    import csv
    t1 = {m: {} for m in METRIC_KEY}
    for r in csv.DictReader(open(folder / "panel_c.csv")):
        t1[r["metric"]][r["arm"]] = (float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"]))
    t2 = {m: {} for m in METRIC_KEY}
    for r in csv.DictReader(open(folder / "panel_d.csv")):
        t2[r["metric"]][r["baseline"]] = (float(r["difference"]), float(r["ci_low"]), float(r["ci_high"]),
                                          float(r["p_wilcoxon_one_sided"]))
    return t1, t2


# ───────────────────────────────────────────────────────────────── layout
W, H = 180.0, 54.0             # page (mm): the bottom row of the published figure
PW, PH = 90.0, 52.0            # panels c and d, each 90 x 52 mm, bottom row
COL = {"curator_v16": ts.DEEP, "claude_opus_4_8": ts.BRICK, "gpt_5_5": ts.SKY}
LABEL = {"curator_v16": "T-Cell Curator", "claude_opus_4_8": "Claude Opus 4.8",
         "gpt_5_5": "GPT-5.5"}
MARK = {"claude_opus_4_8": "o", "gpt_5_5": "s"}
ACC = ["F1", "Precision", "Recall", "Exact field accuracy", "Descriptive field accuracy"]
TICK_C = {"F1": "F1", "Precision": "Precision", "Recall": "Recall",
          "Exact field accuracy": "Exact\nfield\naccuracy",
          "Descriptive field accuracy": "Descriptive\nfield\naccuracy"}


def panel_axes(fig, x0, x, y, w, h):
    """Axes from panel-local mm (origin = panel bottom-left; panels sit on the page bottom)."""
    return fig.add_axes([(x0 + x) / W, y / H, w / W, h / H])


def stars(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def draw_c(fig, T1):
    x0 = 0.0
    ax = panel_axes(fig, x0, 11.0, 9.6, 55.0, 34.4)
    axc = panel_axes(fig, x0, 76.5, 9.6, 12.0, 34.4)
    bw = 0.26
    eb = dict(ecolor=ts.INK, elinewidth=0.5, capsize=1.3, capthick=0.5)

    def bars(a, xc, metric):
        for k, arm in enumerate(ARMS):
            est, lo, hi = T1[metric][arm]
            x = xc + (k - 1) * bw
            a.bar(x, est, bw * 0.92, color=COL[arm], lw=0, zorder=2)
            a.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="none", zorder=3, **eb)

    for i, m in enumerate(ACC):
        bars(ax, float(i), m)
    ax.set_xticks(range(len(ACC)), [TICK_C[m] for m in ACC])
    ax.set_xlim(-0.55, len(ACC) - 0.45)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", length=0, pad=2.5)

    bars(axc, 0.0, "Cost")
    axc.set_xlim(-0.55, 0.55)
    axc.set_ylim(0, 10)
    axc.set_yticks([0, 2, 4, 6, 8, 10])
    axc.set_xticks([0], ["Cost"])
    axc.tick_params(axis="x", length=0, pad=2.5)
    axc.set_ylabel("Cost per study (USD)", labelpad=2)

    fig.legend(handles=[Patch(color=COL[a], lw=0, label=LABEL[a]) for a in ARMS],
               loc="upper left", bbox_to_anchor=((x0 + 11.0) / W, (PH - 1.0) / H), ncol=3,
               frameon=False, handlelength=0.9, handleheight=0.9, handletextpad=0.5,
               columnspacing=1.4, borderaxespad=0)
    ts.panel_letter(fig, "c", x=(x0 + 1.5) / W, y=(PH - 4.2) / H, va="baseline")


def draw_d(fig, T2):
    x0 = PW
    ax0, axw = 27.0, 44.0
    ax = panel_axes(fig, x0, ax0, 24.0, axw, 20.6)
    axc = panel_axes(fig, x0, ax0, 7.6, axw, 6.4)
    xp = (x0 + 73.5) / W                      # left edge of the P column (figure fraction)

    def forest(a, metrics):
        tr = blend(fig.transFigure, a.transData)
        for g, m in enumerate(metrics):
            for b in BASELINES:
                est, lo, hi, p = T2[m][b]
                y = g + (-0.2 if b == BASELINES[0] else 0.2)
                a.plot([lo, hi], [y, y], color=COL[b], lw=1.1, solid_capstyle="butt", zorder=2)
                a.plot(est, y, MARK[b], ms=3.2, mfc=COL[b], mec=ts.INK, mew=0.35, zorder=3)
                a.text(xp, y, f"{p:.4f}{stars(p)}", transform=tr, ha="left", va="center",
                       fontsize=5.5)
        a.axvline(0, color=ts.MUTED, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
        a.set_yticks(range(len(metrics)), metrics)
        a.set_ylim(len(metrics) - 0.5, -0.5)
        a.tick_params(axis="y", length=0, pad=2.5)
        a.spines["left"].set_visible(False)

    forest(ax, ACC)
    ax.set_xlim(-0.1, 0.7)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Difference in score (Curator − baseline)", labelpad=1.5)
    forest(axc, ["Cost"])
    axc.set_xlim(-8, 1)
    axc.set_xticks([-8, -6, -4, -2, 0])
    axc.set_ylim(0.62, -0.62)
    axc.set_xlabel("Difference in cost per study (USD)", labelpad=1.5)

    fig.text(xp, 45.4 / H, "P", style="italic", fontsize=5.5, ha="left", va="bottom")
    fig.legend(handles=[Line2D([], [], color=COL[b], lw=1.1, marker=MARK[b], ms=3.2,
                               mfc=COL[b], mec=ts.INK, mew=0.35, label=f"vs {LABEL[b]}")
                        for b in BASELINES],
               loc="upper left", bbox_to_anchor=((x0 + ax0) / W, (PH - 1.0) / H), ncol=2,
               frameon=False, handlelength=1.6, handletextpad=0.5, columnspacing=1.2,
               borderaxespad=0)
    ts.panel_letter(fig, "d", x=(x0 + 1.5) / W, y=(PH - 4.2) / H, va="baseline")


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    T1, T2 = load_source_data()
    plt.rcParams["savefig.bbox"] = "standard"      # exact 180 x 54 mm page
    plt.rcParams["savefig.dpi"] = 450
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    draw_c(fig, T1)
    draw_d(fig, T2)
    paths = ts.save(fig, Path(out_dir) / "Figure2")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output directory")
    print(*main(ap.parse_args().out), sep="\n")
