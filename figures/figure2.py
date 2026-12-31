"""Figure 2 — TFuncDB composition and the T cell Curator benchmark: panels a–e.

Redraws the published Figure 2 from files in this repository; nothing is read from outside it.

  a  headline numbers + paired Assays / Effects composition bars by species, antigen receptor,
     perturbation type and library scale
  b  cumulative assay instances by perturbation type, and cumulative effects by species (stacked)
  c  selection pressure x measured phenotype (bubble matrix with marginal bars)
  d  pooled performance of T cell Curator, Claude Opus 4.8 and GPT-5.5 on the 10-study benchmark,
     with 95% cluster-bootstrap intervals over studies (10,000 resamples)
  e  paired differences, Curator minus each baseline: point = pooled difference, line = 95%
     cluster-bootstrap interval; right column = exact one-sided Wilcoxon signed-rank P over the 10
     per-study values (unadjusted; ** P < 0.01, * P < 0.05)

Data:
  a-c  source_data/figure1/{headline.json, unique_perturbations.json, assays.csv} (aggregates of the released
       database; regenerate with maintainer/figure1_source_data.py)
  d-e  source_data/figure2/panel_c.csv and panel_d.csv (the plotted values of d and e; per_study.csv holds the
       per-study values they are computed from). maintainer/figure2_source_data.py writes them from
       ../curation/benchmark/published/figure2_per_study.json with the statistics code that produced the published
       tables (../curation/benchmark/compare.py: pooled metrics, seeded bootstrap, exact Wilcoxon).
       (The file names keep the panel letters of an earlier layout.)

Cost is on the matched-caching basis, the repository default: both baselines were rerun with prompt caching
enabled (2026-12-24, same inputs, scorer and judge), so all three arms are priced alike. The published runs
had caching disabled for the two baselines while the Curator kept its own, which made the baselines look
dearer than they need be. Panel e keeps that older basis as a second row, because the conclusion moves: the
Curator's cost advantage over Opus is large and significant as published, and not significant once caching is
matched. Only cost changes between the bases - the scores in d and e are those of the published runs
throughout.

Run:  python figures/figure2.py [--out DIR]      (default DIR = figures/out)
Writes Figure2.pdf / .svg / .png (180 mm wide, PNG at 450 dpi).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _style import toby_style as ts  # noqa: E402

ts.apply()
import matplotlib.pyplot as plt  # noqa: E402  (pyplot after ts.apply)
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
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
# "Cost" is the repository default: both baselines rerun with prompt caching enabled, so every
# arm is priced alike. COST_PUBLISHED is the basis the paper used, kept for comparison in e.
COST, COST_PUBLISHED = "Cost", "Cost (as published)"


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
    pub = cmp.load_published()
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

    # The paper's cost basis, same statistics: only the per-study cost differs between S and S_pb.
    S_pb = {a: cmp.load_published("nocache")[a][1] for a in ARMS}
    table1[COST_PUBLISHED] = {}
    for a in ARMS:
        ci = cmp.boot(studies, lambda sel, a=a: cmp.pooled(S_pb[a], sel))     # seed 0
        table1[COST_PUBLISHED][a] = (cmp.pooled(S_pb[a], studies)["cost"], ci["cost"][0], ci["cost"][1])
    table2[COST_PUBLISHED] = {}
    for y in BASELINES:
        random.seed(1)
        draws = []
        for _ in range(nb):
            sel = [random.choice(studies) for _ in studies]
            draws.append(cmp.pooled(S_pb[x], sel)["cost"] - cmp.pooled(S_pb[y], sel)["cost"])
        d = sorted(draws)
        dx = [S_pb[x][s]["cost"] - S_pb[y][s]["cost"] for s in studies]
        est = cmp.pooled(S_pb[x], studies)["cost"] - cmp.pooled(S_pb[y], studies)["cost"]
        table2[COST_PUBLISHED][y] = (est, d[int(0.025 * nb)], d[int(0.975 * nb) - 1],
                                     cmp.wilcoxon(dx, "less"))
    return table1, table2


def load_source_data(folder: Path = HERE / "source_data" / "figure2"):
    """(table1, table2) in the structure of benchmark_statistics(), read from source_data/figure2/."""
    import csv
    t1 = {m: {} for m in METRIC_KEY}
    for r in csv.DictReader(open(folder / "panel_c.csv")):
        t1.setdefault(r["metric"], {})[r["arm"]] = (float(r["estimate"]), float(r["ci_low"]),
                                                    float(r["ci_high"]))
    t2 = {m: {} for m in METRIC_KEY}
    for r in csv.DictReader(open(folder / "panel_d.csv")):
        t2.setdefault(r["metric"], {})[r["baseline"]] = (float(r["difference"]), float(r["ci_low"]),
                                                         float(r["ci_high"]),
                                                         float(r["p_wilcoxon_one_sided"]))
    return t1, t2


# ───────────────────────────────────────────────────────────────── page
# The published page is 180 mm wide: rows 1-2 (a, b, c: the database) on top, then a 5 mm blank band, then
# row 3 (d, e: the curation benchmark), two 90 x 45 mm panels side by side.
W = 180.0
H0 = 166.0                     # drawing height of rows 1-2 before the page is trimmed to their content
ROW3_H = 45.0                  # panels d and e
ROW3_GAP = 3.5                 # page offset of row 3 below the trimmed rows 1-2 (5 mm row gap - 1.5 mm)
ROW_GAP = 5.0                  # blank band between rows a/b and c, measured on rendered pixels
DPI = 450

FT, FA, FN = 6.0, 6.5, 7.0     # ticks/legends/labels, axis titles, headline numbers (pt)
LW = 0.5                       # axes, keylines, frames (pt)

DRED, VERM, ORANGE, LYELLOW = "#B2182B", "#E34A33", "#FDAE61", "#FEE391"
LBLUE, MBLUE, DBLUE = "#ABD9E9", "#4393C3", "#2166AC"
RAINBOW7 = [DRED, VERM, ORANGE, LYELLOW, LBLUE, MBLUE, DBLUE]
EVO = ["#024e52", "#32a4b4", "#33c5b2", "#9ad8c8", "#d5eada"]              # panel a bars
OTHER_GREY = "#9A9EA3"
SLATE = "#5B6670"
OUTLINE = "#8C9096"
PALE = {LYELLOW, LBLUE, ORANGE, "#9ad8c8", "#d5eada"}                      # get a grey hairline

MOD = {"CRISPRn": "CRISPR knockout", "CRISPRi": "CRISPR interference",
       "CRISPRa": "CRISPR activation", "knock-in": "Knock-in", "overexpression": "Overexpression"}
COND = {"marker_sorting": "Marker\nsorting", "tumor_challenge": "Tumor\nchallenge",
        "proliferation": "Proliferation", "chronic_stimulation": "Chronic\nstimulation",
        "infection": "Infection", "suppressive_condition": "Immuno-\nsuppression",
        "trafficking": "In vivo\ntrafficking", "activation": "Activation",
        "cytokine_polarization": "Cytokine\npolarization", "none": "No\nselection",
        "unspecified": "Not\nspecified"}
PHENO = {"persistence": "Persistence", "proliferation": "Proliferation",
         "protein_expression": "Protein expression", "trafficking": "Trafficking",
         "differentiation": "Differentiation", "functional": "Effector function",
         "viability": "Viability", "other": "Other"}

# panels d, e
COL = {"curator_v16": ts.DEEP, "claude_opus_4_8": ts.BRICK, "gpt_5_5": ts.SKY}
LABEL = {"curator_v16": "T Cell Curator", "claude_opus_4_8": "Claude Opus 4.8", "gpt_5_5": "GPT-5.5"}
MARK = {"claude_opus_4_8": "o", "gpt_5_5": "s"}
ACC = ["F1", "Precision", "Recall", "Exact field accuracy", "Descriptive field accuracy"]
TICK_D = {"F1": "F1", "Precision": "Precision", "Recall": "Recall",
          "Exact field accuracy": "Exact\nfield\naccuracy",
          "Descriptive field accuracy": "Descriptive\nfield\naccuracy"}


def load_corpus(folder: Path = HERE / "source_data" / "figure1"):
    """Rows 1-2 read the corpus aggregates shipped for Figure 1 (one row per assay instance)."""
    HL = json.load(open(folder / "headline.json"))
    UP = json.load(open(folder / "unique_perturbations.json"))
    A = pd.read_csv(folder / "assays.csv")
    assert len(A) == HL["fai"] and A.n_effects.sum() == HL["effects"]
    return HL, UP, A


def ink_on(c):
    r, g, b = to_rgb(c)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else ts.INK


def edge_for(c):
    return OUTLINE if c in PALE else "none"


def text_mm(s, pt, style="normal"):
    fp = FontProperties(family=plt.rcParams["font.family"], style=style)
    return TextPath((0, 0), s, size=pt, prop=fp).get_extents().width * 25.4 / 72


def style_axes(ax_):
    ax_.tick_params(labelsize=FT, length=1.8, width=LW, pad=1.2)
    for sp in ax_.spines.values():
        sp.set_linewidth(LW)


def draw_rows12(HL, UP, A):
    """Panels a-c on a 180 x 166 mm canvas, then trimmed to their content. Returns (fig, base, height)."""
    H = H0
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    base = fig.add_axes([0, 0, 1, 1], zorder=-1)
    base.set_xlim(0, W); base.set_ylim(0, H); base.axis("off")

    def axm(x, y, w, h, **kw):
        return fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    def T(x, y, s, size=FT, **kw):
        kw.setdefault("color", ts.INK)
        return base.text(x, y, s, fontsize=size, **kw)

    def letter(x, y, s):
        return base.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left", color=ts.INK)

    R0 = 94.0
    LAX, RAX = 24.0, 116.0
    LET_L, LET_R = 0.5, R0 - 4.0
    GAP_ROW = 4.5
    ROW1_TOP = H - 0.5

    # ═══════════════════════ a: headline numbers + composition bars (left column)
    TILES = [(HL["studies"], "Publications", f"{HL['years'][0]}–{HL['years'][1]}"),
             (HL["fai"], "Assay instances", f"{HL['fai'] / HL['studies']:.1f} per publication"),
             (UP["unique_perturbations"], "Unique perturbations", "Gene × perturbation type"),
             (HL["effects"], "Gene-level effects", f"Mean {HL['effects'] / HL['fai']:,.0f} per assay")]
    BL0, BL1 = 3.5, 89.0
    BAX = RAX - R0 + BL0
    TCW = (BL1 - BL0) / 2                                      # 2 x 2 tiles
    TROW = 9.6
    for k, (v, lab, sub) in enumerate(TILES):
        tx = BL0 + 0.3 + (k % 2) * TCW
        ty = ROW1_TOP - 0.6 - (k // 2) * TROW
        base.plot([tx, tx], [ty - 8.4, ty], color=SLATE, lw=0.8, solid_capstyle="butt")
        T(tx + 1.3, ty - 1.4, f"{v:,}", FN, va="center")
        T(tx + 1.3 + text_mm(f"{v:,}", FN) + 1.2, ty - 1.4, lab, FT, va="center")
        T(tx + 1.3, ty - 4.6, sub, FT, va="center", color=ts.MUTED)
        assert 1.3 + text_mm(f"{v:,}", FN) + 1.2 + text_mm(lab, FT) < TCW - 1.0, lab
    TILES_BOT = ROW1_TOP - 0.6 - TROW - 8.4

    BB = A.rename(columns={"n_effects": "n_eff", "library_scale": "scale"})
    GROUPS = [("species", "Species", ["Human", "Mouse", "Rat"]),
              ("receptor", "Antigen\nreceptor", ["TCR", "CAR"]),
              ("modality", "Perturbation", ["CRISPRn", "CRISPRi", "CRISPRa", "knock-in", "overexpression"]),
              ("scale", "Library\nscale", ["Genome-wide", "Intermediate", "Focused"])]
    GCOL = {}
    for col, _, order in GROUPS:
        assert set(BB[col]) == set(order), col
        n = BB.groupby(col).size().reindex(order)
        ranked = order if col == "scale" else list(n.sort_values(ascending=False, kind="stable").index)
        pal = {2: [EVO[0], EVO[2]], 3: [EVO[0], EVO[1], EVO[3]], 5: EVO}[len(order)]
        GCOL[col] = dict(zip(ranked, pal))
    BX0, KX = BAX, BL1 - 22.5
    BX1 = KX - 2.5
    BAR, BG, ROWK, GAPG = 2.5, 0.4, 2.35, 1.8
    y_top = TILES_BOT - 3.2
    for col, title, order in GROUPS:
        slot_h = max(2 * BAR + BG, len(order) * ROWK)
        cy = y_top - slot_h / 2
        a = BB.groupby(col).agg(assays=("fai", "size"), effects=("n_eff", "sum")).loc[order]
        for j, meas in enumerate(("assays", "effects")):
            yb = cy + BG / 2 if j == 0 else cy - BG / 2 - BAR
            frac = a[meas] / a[meas].sum()
            x = BX0
            for k, f in frac.items():
                w = f * (BX1 - BX0)
                c = GCOL[col][k]
                base.add_patch(Rectangle((x, yb), w, BAR, fc=c, ec="white", lw=0.3))
                lab = f"{a.loc[k, meas]:,}"
                if w > text_mm(lab, FT) + 1.2:
                    T(x + w / 2, yb + BAR / 2, lab, FT, ha="center", va="center", color=ink_on(c))
                x += w
            T(BX0 - 0.8, yb + BAR / 2, "Assays" if j == 0 else "Effects", FT, ha="right", va="center",
              color=ts.MUTED)
        T(BL0 + 0.3, cy, title, FT, ha="left", va="center", linespacing=1.0)
        assert BL0 + 0.3 + max(text_mm(t, FT) for t in title.split("\n")) < BX0 - 0.8 - text_mm("Effects", FT) - 1.0
        ky = cy + (len(order) - 1) * ROWK / 2
        for i, k in enumerate(order):
            yy = ky - i * ROWK
            c = GCOL[col][k]
            base.add_patch(Rectangle((KX, yy - 0.7), 2.0, 1.4, fc=c, ec=edge_for(c), lw=0.25))
            T(KX + 2.6, yy, MOD.get(k, k), FT, va="center")
            assert KX + 2.6 + text_mm(MOD.get(k, k), FT) < R0 - 2.0, k
        y_top -= slot_h + GAPG
    B_BOT = y_top + GAPG
    letter(LET_L, ROW1_TOP, "a")

    # ═══════════════════════ b: cumulative growth, two stacked plots (right column)
    yrs = list(range(HL["years"][0], HL["years"][1] + 1))
    mods = ["CRISPRn", "CRISPRi", "CRISPRa", "knock-in", "overexpression"]
    MCOL = dict(zip(mods, [DBLUE, MBLUE, LBLUE, LYELLOW, ORANGE]))
    sps = ["Human", "Mouse", "Rat"]
    SCOL = dict(zip(sps, [DRED, VERM, ORANGE]))
    D_RIGHT = 155.0
    GAX = 106.0
    GW = D_RIGHT - GAX
    GSEP, GXL = 5.5, 7.5
    CHP = (ROW1_TOP - 2.0 - GSEP - GXL - B_BOT) / 2         # b's x title level with a's bars
    CY1 = ROW1_TOP - 2.0 - CHP
    CY = CY1 - GSEP - CHP
    ac1 = axm(GAX, CY1, GW, CHP)
    ac2 = axm(GAX, CY, GW, CHP)
    cum = np.array([[((A.modality == m) & (A.year <= y)).sum() for y in yrs] for m in mods])
    assert cum[:, -1].sum() == HL["fai"]
    ac1.stackplot(yrs, cum, colors=[MCOL[m] for m in mods], lw=0)
    cumE = np.array([[A.loc[(A.species == s) & (A.year <= y), "n_effects"].sum()
                      for y in yrs] for s in sps]) / 1e6
    assert round(cumE[:, -1].sum() * 1e6) == HL["effects"]
    ac2.stackplot(yrs, cumE, colors=[SCOL[s] for s in sps], lw=0)
    for ax_, stk in ((ac1, cum), (ac2, cumE)):
        tops = np.cumsum(stk, axis=0)
        ax_.plot(yrs, tops[-1], color=OUTLINE, lw=0.3)
        for i in range(len(stk) - 1):
            ax_.plot(yrs, tops[i], color="white", lw=0.25)

    def end_labels(ax_, stack, names, span, ax_h_mm, ax_w_mm, min_gap_mm=2.5):
        tops = np.cumsum(stack, axis=0)[:, -1]
        bots = np.r_[0, tops[:-1]]
        centres = (tops + bots) / 2
        gap = min_gap_mm / ax_h_mm * span
        ys = centres.copy()
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        over = ys[-1] - span * 1.02
        if over > 0:
            ys -= over
            for i in range(len(ys) - 2, -1, -1):
                ys[i] = min(ys[i], ys[i + 1] - gap)
        u = (yrs[-1] - yrs[0]) / ax_w_mm                     # years per mm
        x = yrs[-1]
        for (nm, c), yc, yl in zip(names, centres, ys):
            ax_.plot([x, x + 1.0 * u, x + 1.4 * u], [yc, yl, yl], color=ts.MUTED, lw=0.35, clip_on=False)
            if c in PALE:
                ax_.plot([x + 1.4 * u, x + 3.2 * u], [yl, yl], color=OUTLINE, lw=1.75,
                         solid_capstyle="butt", clip_on=False)
            ax_.plot([x + 1.4 * u, x + 3.2 * u], [yl, yl], color=c, lw=1.4, solid_capstyle="butt",
                     clip_on=False)
            ax_.text(x + 3.7 * u, yl, nm, va="center", ha="left", fontsize=FT, color=ts.INK, clip_on=False)

    Y1, Y2 = 200, 1.4
    end_labels(ac1, cum, [(MOD[m], MCOL[m]) for m in mods], Y1, CHP, GW)
    end_labels(ac2, cumE, [(s, SCOL[s]) for s in sps], Y2, CHP, GW)
    assert GAX + GW + 3.7 * 1.0 + text_mm("CRISPR interference", FT) < W - 0.3
    for ax_, ylab, ylim in ((ac1, "Cumulative\nassay instances", (0, Y1)),
                            (ac2, "Cumulative effects\n(millions)", (0, Y2))):
        ax_.set_xlim(yrs[0], yrs[-1]); ax_.set_ylim(*ylim)
        ax_.set_xticks(yrs[::2], [str(y) for y in yrs[::2]])
        style_axes(ax_)
        ax_.set_ylabel(ylab, fontsize=FA, labelpad=2.0, linespacing=1.0)
        if ax_ is ac2:
            ax_.set_xlabel("Publication year", fontsize=FA, labelpad=1.5)
    ac1.set_yticks([0, 100, 200])
    ac2.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    letter(LET_R, ROW1_TOP, "b")
    ROW2_BOT = min(CY - 8.0, B_BOT)

    # ═══════════════════════ c: selection pressure x measured phenotype (full width)
    gp = A.groupby("phenotype_category").size()
    gc = A.groupby("selection_pressure").size()
    rows = [p for p in gp.sort_values(ascending=False, kind="stable").index if p != "other"] + ["other"]
    TAIL = [c for c in ("none", "unspecified") if c in gc.index]
    cols = [c for c in gc.sort_values(ascending=False, kind="stable").index if c not in TAIL] + TAIL
    MX = pd.crosstab(A.phenotype_category, A.selection_pressure).reindex(index=rows, columns=cols) \
        .fillna(0).astype(int)
    RCOL = dict(zip(rows, RAINBOW7 + [OTHER_GREY]))
    R3_TOP = ROW2_BOT - GAP_ROW
    TOPBAR = 7.5                                             # column-total bars above the matrix
    RBW = 22.0                                               # row-total bars right of the matrix
    CWD = (D_RIGHT - 3.0 - RBW - LAX) / len(cols)
    CHD = 4.75
    PLOT_TOP = R3_TOP - 3.0
    DY0 = PLOT_TOP - TOPBAR - 1.0 - CHD * len(rows)
    axd = axm(LAX, DY0, CWD * len(cols), CHD * len(rows))
    axd.set_xlim(-0.5, len(cols) - 0.5); axd.set_ylim(len(rows) - 0.5, -0.5)
    VMAX, SMAX = int(MX.values.max()), 95.0
    for i, p in enumerate(rows):
        if i:
            axd.axhline(i - 0.5, color="#EEEFF1", lw=0.3, zorder=0)
        for j in range(len(cols)):
            v = MX.iat[i, j]
            if not v:
                continue
            c = RCOL[p]
            s = max(SMAX * v / VMAX, 2.5)
            axd.scatter(j, i, s=s, color=c, lw=0.3, edgecolors=edge_for(c), zorder=3)
            r_mm = np.sqrt(s) / 2 * 25.4 / 72
            axd.text(j + (r_mm + 0.5) / CWD, i, str(v), ha="left", va="center", fontsize=FT, zorder=4)
    assert all(max(text_mm(s_, FT) for s_ in COND[c].split("\n")) < CWD - 0.4 for c in cols), CWD
    axd.set_xticks(range(len(cols)), [COND[c] for c in cols], fontsize=FT, linespacing=1.0)
    axd.set_yticks(range(len(rows)), [PHENO[p] for p in rows], fontsize=FT)
    axd.tick_params(length=0, pad=1.5)
    for sp in axd.spines.values():
        sp.set_visible(True); sp.set_linewidth(LW); sp.set_color(ts.RULE)
    if TAIL:
        axd.axvline(len(cols) - len(TAIL) - 0.5, color=ts.MUTED, lw=0.4, ls=(0, (2, 1.5)))
    axd.set_xlabel("Selection pressure", fontsize=FA, labelpad=2.0)
    axd.set_ylabel("Measured phenotype", fontsize=FA, labelpad=2.0)
    assert max(text_mm(PHENO[p], FT) for p in rows) + 1.5 + 3.5 < LAX

    adt = axm(LAX, PLOT_TOP - TOPBAR, CWD * len(cols), TOPBAR)
    adt.bar(range(len(cols)), gc.loc[cols], 0.4, color=SLATE, lw=0)
    for xi, v in enumerate(gc.loc[cols]):
        adt.text(xi, v + 1.5, str(v), ha="center", va="bottom", fontsize=FT)
    adt.set_xlim(-0.5, len(cols) - 0.5); adt.set_ylim(0, 60)
    assert gc.max() < 50
    adt.set_xticks([]); adt.set_yticks([0, 50]); style_axes(adt)
    adt.spines["bottom"].set_visible(False)
    adt.set_ylabel("Assays", fontsize=FA, labelpad=1.5)

    adr = axm(D_RIGHT - RBW, DY0, RBW, CHD * len(rows))
    adr.barh(range(len(rows)), gp.loc[rows], 0.5, color=[RCOL[p] for p in rows],
             edgecolor=[edge_for(RCOL[p]) for p in rows], lw=0.3)
    for yi, v in enumerate(gp.loc[rows]):
        adr.text(v + 1.5, yi, str(v), va="center", fontsize=FT)
    adr.set_ylim(len(rows) - 0.5, -0.5); adr.set_xlim(0, 70)
    assert gp.max() < 62
    adr.set_yticks([]); adr.set_xticks([0, 30, 60]); style_axes(adr)
    adr.spines["left"].set_visible(True)
    adr.set_xlabel("Assays", fontsize=FA, labelpad=1.5)
    LET_C = letter(LET_L, R3_TOP, "c")

    # the blank band between rows a/b and c is set to ROW_GAP mm, measured on rendered pixels
    fig.set_dpi(400)

    def blank_band(y_hint):
        fig.canvas.draw()
        im = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].min(axis=2)
        ink = (im < 235).any(axis=1)[::-1]                    # index 0 = page bottom
        px = len(ink) / H
        i = int(y_hint * px)
        assert not ink[i], f"no blank band at {y_hint:.1f} mm"
        lo, hi = i, i
        while lo > 0 and not ink[lo - 1]:
            lo -= 1
        while hi < len(ink) - 1 and not ink[hi + 1]:
            hi += 1
        return lo / px, (hi + 1) / px

    def move(arts, dy):
        for a_ in arts:
            if isinstance(a_, plt.Axes):
                x0, y0, w0, h0 = a_.get_position().bounds
                a_.set_position([x0, y0 + dy / H, w0, h0])
            else:
                a_.set_y(a_.get_position()[1] + dy)

    hint = ROW2_BOT - 1.0
    g1 = blank_band(hint)
    move([axd, adt, adr, LET_C], (g1[1] - g1[0]) - ROW_GAP)
    g1 = blank_band(hint)
    assert abs(g1[1] - g1[0] - ROW_GAP) < 0.1

    # trim the canvas so c's x-axis title sits 1 mm above its bottom edge
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    bot_mm = min(inv.transform(a_.get_tightbbox().p0)[1] for a_ in (axd, adr)) * H
    new_h = H - bot_mm + 1.0
    for a_ in fig.axes:
        if a_ is base:                                   # base keeps [0,0,1,1]; its ylim does the shift
            continue
        x0, y0, w0, h0 = a_.get_position().bounds
        a_.set_position([x0, (y0 * H - bot_mm + 1.0) / new_h, w0, h0 * H / new_h])
    base.set_ylim(bot_mm - 1.0, H)
    fig.set_size_inches(W * ts.MM, new_h * ts.MM)
    return fig, base, new_h


def add_row3(fig, base, top_h):
    """Grow the page downwards by row 3 and return (page height, axes-in-page-mm helper)."""
    drop = ROW3_GAP + ROW3_H
    H = top_h + drop
    assert H <= 170.0, H
    for a_ in fig.axes:
        if a_ is base:
            continue
        x0, y0, w0, h0 = a_.get_position().bounds
        a_.set_position([x0, (y0 * top_h + drop) / H, w0, h0 * top_h / H])
    lo, hi = base.get_ylim()
    base.set_ylim(lo - drop, hi)
    fig.set_size_inches(W * ts.MM, H * ts.MM)
    return H


def draw_d(fig, H, T1):
    """Panel d (x 0-90 mm, y 0-45 mm of the page): pooled scores and cost, 95% bootstrap CI."""
    PH = ROW3_H
    mm = lambda x, y, w, h: [x / W, y / H, w / W, h / H]  # noqa: E731
    ax = fig.add_axes(mm(11.0, 9.6, 55.0, PH - 17.6))
    axc = fig.add_axes(mm(76.5, 9.6, 12.0, PH - 17.6))
    bw = 0.26
    eb = dict(ecolor=ts.INK, elinewidth=0.5, capsize=1.3, capthick=0.5)

    def bars(a, xc, metric):
        for k, arm in enumerate(ARMS):
            est, lo, hi = T1[metric][arm]
            x = xc + (k - 1) * bw
            a.bar(x, est, bw * 0.92, color=COL[arm], lw=0, zorder=2)
            a.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="none", zorder=3, **eb)

    for i, m in enumerate(ACC):
        bars(ax, np.array(i, float), m)
    ax.set_xticks(range(len(ACC)), [TICK_D[m] for m in ACC])
    ax.set_xlim(-0.55, len(ACC) - 0.45)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", length=0, pad=2.5)

    bars(axc, np.array(0.0), COST)
    axc.set_xlim(-0.55, 0.55)
    axc.set_ylim(0, 4)
    axc.set_yticks([0, 1, 2, 3, 4])
    axc.set_xticks([0], ["Cost"])
    axc.tick_params(axis="x", length=0, pad=2.5)
    axc.set_ylabel("Cost per study (USD)", labelpad=2)

    fig.legend(handles=[Patch(color=COL[a], lw=0, label=LABEL[a]) for a in ARMS],
               loc="upper left", bbox_to_anchor=(11.0 / W, (PH - 1.0) / H), ncol=3, frameon=False,
               handlelength=0.9, handleheight=0.9, handletextpad=0.5, columnspacing=1.4,
               borderaxespad=0)
    ts.panel_letter(fig, "d", x=0.5 / W, y=(PH - 0.5) / H, va="top")


def draw_e(fig, H, T2):
    """Panel e (x 90-180 mm, y 0-45 mm): paired differences, 95% bootstrap CI, exact Wilcoxon P."""
    PH, X0 = ROW3_H, 90.0
    mm = lambda x, y, w, h: [(X0 + x) / W, y / H, w / W, h / H]  # noqa: E731
    AX0, AXW = 27.0, 44.0
    ax = fig.add_axes(mm(AX0, 19.8, AXW, PH - 7.4 - 19.8))
    axc = fig.add_axes(mm(AX0, 7.6, AXW, 7.0))
    xp = (X0 + 73.5) / W                                  # left edge of the P column

    def stars(p):
        return "**" if p < 0.01 else "*" if p < 0.05 else ""

    def forest(a, metrics):
        tr = blend(fig.transFigure, a.transData)
        for g, m in enumerate(metrics):
            for b in BASELINES:
                est, lo, hi, p = T2[m][b]
                y = g + (-0.24 if b == BASELINES[0] else 0.24)
                a.plot([lo, hi], [y, y], color=COL[b], lw=1.1, solid_capstyle="butt", zorder=2)
                a.plot(est, y, MARK[b], ms=3.2, mfc=COL[b], mec=ts.INK, mew=0.35, zorder=3)
                a.text(xp, y, f"{p:.4f}{stars(p)}", transform=tr, ha="left", va="center", fontsize=5.0)
        a.axvline(0, color=ts.MUTED, lw=0.5, ls=(0, (2, 1.5)), zorder=1)
        a.set_yticks(range(len(metrics)), metrics)
        a.set_ylim(len(metrics) - 0.5, -0.5)
        a.tick_params(axis="y", length=0, pad=2.5)
        a.spines["left"].set_visible(False)

    forest(ax, ACC)
    ax.set_xlim(-0.1, 0.7)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Difference in score (Curator − baseline)", labelpad=1.5)
    forest(axc, [COST, COST_PUBLISHED])
    axc.set_xlim(-8, 2)
    axc.set_xticks([-8, -6, -4, -2, 0, 2])
    axc.set_yticks([0, 1], ["Cost, matched caching", "Cost, as published"])
    axc.set_ylim(1.55, -0.55)
    axc.set_xlabel("Difference in cost per study (USD)", labelpad=1.5)

    fig.text(xp, (PH - 6.6) / H, "P", style="italic", fontsize=5.0, ha="left", va="bottom")
    fig.legend(handles=[Line2D([], [], color=COL[b], lw=1.1, marker=MARK[b], ms=3.2, mfc=COL[b],
                               mec=ts.INK, mew=0.35, label=f"vs {LABEL[b]}") for b in BASELINES],
               loc="upper left", bbox_to_anchor=((X0 + AX0) / W, (PH - 1.0) / H), ncol=2,
               frameon=False, handlelength=1.6, handletextpad=0.5, columnspacing=1.2, borderaxespad=0)
    ts.panel_letter(fig, "e", x=X0 / W, y=(PH - 0.5) / H, va="top")


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    HL, UP, A = load_corpus()
    T1, T2 = load_source_data()
    plt.rcParams["savefig.bbox"] = "standard"      # exact page size
    plt.rcParams["savefig.dpi"] = DPI
    fig, base, top_h = draw_rows12(HL, UP, A)
    H = add_row3(fig, base, top_h)
    draw_d(fig, H, T1)
    draw_e(fig, H, T2)
    ts.nature_check(fig)
    print(f"page {W:.0f} x {H:.1f} mm (rows 1-2 {top_h:.1f} mm, row 3 {ROW3_H:.0f} mm)")
    paths = ts.save(fig, Path(out_dir) / "Figure2")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output directory")
    print(*main(ap.parse_args().out), sep="\n")
