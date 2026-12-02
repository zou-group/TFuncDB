"""Figure 1 — the T-cell functional-screen corpus.

Redraws the camera-ready Figure 1 (pipeline version "Figure1_audit_v8", database corpus_2026-12-02) from the tables in
figures/source_data/figure1/. Nothing is read from outside the repository.

  a  a gene x assay slice of the corpus (effect heatmap) and the record card of one highlighted
     effect (VAV1 in Schmidt 2022 CRISPRa IL-2), one line per schema block
  b  headline numbers + paired Assays / Effects composition bars by species, antigen receptor,
     perturbation type and library scale
  c  cumulative assay instances by perturbation type, and cumulative effects by species
  d  selection pressure x measured phenotype (bubble matrix with marginal bars)
  e  knockout proliferation vs persistence scores per gene, with example regulators

Source data (regenerate with figures/maintainer/figure1_source_data.py, maintainer only):
  headline.json, unique_perturbations.json, assays.csv, panel_a_matrix.csv,
  panel_a_record.json, panel_e_prolif_vs_persistence.csv

Usage:  python figures/figure1.py [--out DIR]       (default DIR = figures/out)
Writes Figure1.pdf / .svg / .png (180 x 166 mm, PNG at 500 dpi).
"""
from __future__ import annotations

import argparse
import json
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
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

SRC = HERE / "source_data" / "figure1"

# ── type and line scale ──────────────────────────────────────────────────────────────────
FT, FA, FN = 6.0, 6.5, 7.0          # ticks/legends/labels, axis titles, headline numbers (pt)
LW = 0.5                            # axes, keylines, frames (pt)

# ── palettes ─────────────────────────────────────────────────────────────────────────────
DRED, VERM, ORANGE, LYELLOW = "#B2182B", "#E34A33", "#FDAE61", "#FEE391"   # rainbow card (c-e)
LBLUE, MBLUE, DBLUE = "#ABD9E9", "#4393C3", "#2166AC"
RAINBOW7 = [DRED, VERM, ORANGE, LYELLOW, LBLUE, MBLUE, DBLUE]
EVO = ["#024e52", "#32a4b4", "#33c5b2", "#9ad8c8", "#d5eada"]              # panel b bars
OTHER_GREY = "#9A9EA3"
POINT_GREY = "#C4C8CD"
SLATE = "#5B6670"
OUTLINE = "#8C9096"
PALE = {LYELLOW, LBLUE, ORANGE, "#9ad8c8", "#d5eada"}                      # get a grey hairline

# ── page grid (mm) ───────────────────────────────────────────────────────────────────────
W, H = 180.0, 166.0
L0, L1, R0, R1 = 0.0, 86.0, 94.0, 180.0     # left / right column edges
LAX, RAX = 24.0, 116.0                      # shared axes left edge per column
LET_L, LET_R = 0.5, R0 - 4.0                # panel-letter x per column
GAP_ROW = 4.5
ROW1_TOP = H - 0.5

# ── plain-English labels ─────────────────────────────────────────────────────────────────
MOD = {"CRISPRn": "CRISPR knockout", "CRISPRi": "CRISPR interference",
       "CRISPRa": "CRISPR activation", "knock-in": "Knock-in", "overexpression": "Overexpression"}
COND = {"marker_sorting": "Marker sorting", "tumor_challenge": "Tumor challenge",
        "proliferation": "Proliferation", "chronic_stimulation": "Chronic stimulation",
        "infection": "Infection", "suppressive_condition": "Immunosuppression",
        "trafficking": "In vivo trafficking", "activation": "Activation",
        "cytokine_polarization": "Cytokine polarization", "none": "No selection",
        "unspecified": "Not specified"}
PHENO = {"persistence": "Persistence", "proliferation": "Proliferation",
         "protein_expression": "Protein expression", "trafficking": "Trafficking",
         "differentiation": "Differentiation", "functional": "Effector function",
         "viability": "Viability", "other": "Other"}
SPECIES = {"NCBITaxon:9606": "human", "NCBITaxon:10090": "mouse", "NCBITaxon:10116": "rat"}


def load():
    """All plotted numbers come from these files."""
    return dict(
        HL=json.load(open(SRC / "headline.json")),
        UP=json.load(open(SRC / "unique_perturbations.json")),
        A=pd.read_csv(SRC / "assays.csv"),                     # one row per assay instance
        PA=pd.read_csv(SRC / "panel_a_matrix.csv", index_col=0),
        REC=json.load(open(SRC / "panel_a_record.json")),
        E=pd.read_csv(SRC / "panel_e_prolif_vs_persistence.csv"),
    )


# ── drawing helpers (the base axes spans the page in millimetres) ────────────────────────
class Page:
    def __init__(self):
        self.fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
        self.base = self.fig.add_axes([0, 0, 1, 1], zorder=-1)
        self.base.set_xlim(0, W); self.base.set_ylim(0, H); self.base.axis("off")

    def axm(self, x, y, w, h, **kw):
        """Axes placed in page millimetres."""
        return self.fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    def T(self, x, y, s, size=FT, **kw):
        kw.setdefault("color", ts.INK)
        return self.base.text(x, y, s, fontsize=size, **kw)

    def letter(self, x, y, s):
        self.base.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left", color=ts.INK)


def ink_on(c):
    """White text on dark fills, ink on light fills."""
    r, g, b = to_rgb(c)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else ts.INK


def edge_for(c):
    return OUTLINE if c in PALE else "none"


def text_mm(s, pt, style="normal"):
    """Rendered width of a string in mm (used to fit labels)."""
    fp = FontProperties(family=plt.rcParams["font.family"], style=style)
    return TextPath((0, 0), s, size=pt, prop=fp).get_extents().width * 25.4 / 72


def style_axes(ax_):
    ax_.tick_params(labelsize=FT, length=1.8, width=LW, pad=1.2)
    for sp in ax_.spines.values():
        sp.set_linewidth(LW)


# ══════════════════════════════════════════════ a: the database, illustrated (left column)
def panel_a(P, d):
    PA, REC, HL = d["PA"], d["REC"], d["HL"]
    assert REC["n_assays"] == HL["fai"]
    VCLIP = 3.0
    CMAP = ts.diverging()                                # red = positive = gene promotes
    genes, labs = list(PA.index), list(PA.columns)
    n_main = len(labs) - 1
    slot = list(range(n_main)) + [n_main + 1]            # gap before the highlighted column
    AX0, ACW, ARH = LAX - 8.0, 3.3, 2.75
    ATOP = ROW1_TOP - 7.0
    ABOT = ATOP - ARH * len(genes)
    for i, g in enumerate(genes):
        yb = ATOP - (i + 1) * ARH
        for j in range(len(labs)):
            v = PA.iat[i, j]
            fc = ts.ABSENT if np.isnan(v) else CMAP((np.clip(v, -VCLIP, VCLIP) + VCLIP) / (2 * VCLIP))
            P.base.add_patch(Rectangle((AX0 + slot[j] * ACW, yb), ACW, ARH, fc=fc, ec="white", lw=0.5))
        P.T(AX0 - 0.8, yb + ARH / 2, g, FT, ha="right", va="center", style="italic")
    xg = AX0 + (n_main + 0.5) * ACW                      # vertical ellipsis = more assays
    for dy in (-0.9, 0.0, 0.9):
        P.base.add_patch(plt.Circle((xg, (ATOP + ABOT) / 2 + dy), 0.22, fc=ts.MUTED, ec="none"))
    XA0, XA1 = AX0, AX0 + (slot[-1] + 1) * ACW
    YB = ATOP + 0.9
    P.base.plot([XA0 + 0.15, XA0 + 0.15, XA1 - 0.15, XA1 - 0.15], [YB, YB + 0.7, YB + 0.7, YB],
                color=ts.INK, lw=LW, solid_joinstyle="miter")
    P.T((XA0 + XA1) / 2, YB + 1.2, "Assays", FA, ha="center", va="bottom")
    xh = AX0 + slot[-1] * ACW
    P.base.add_patch(Rectangle((xh, ABOT), ACW, ATOP - ABOT, fc="none", ec=ts.INK, lw=LW, zorder=5))
    gi = genes.index(REC["gene"])
    P.base.add_patch(Rectangle((xh, ATOP - (gi + 1) * ARH), ACW, ARH, fc="none", ec=ts.INK, lw=1.0,
                               zorder=6))

    # effect colour key
    KX0 = XA1 + 5.0
    KB1 = ATOP - 1.0
    KB0 = KB1 - 11.0
    P.T(KX0, KB1 + 1.8, "Effect", FA, va="center")
    akey = P.axm(KX0, KB0, 1.4, KB1 - KB0)
    akey.imshow(np.linspace(0, 1, 256)[:, None], cmap=CMAP, aspect="auto", origin="lower",
                extent=(0, 1, 0, 1))
    akey.axis("off")
    for yy, num, word in ((KB1 - 0.3, f"+{VCLIP:.0f}", "Promotes"), ((KB0 + KB1) / 2, "0", ""),
                          (KB0 + 0.3, f"−{VCLIP:.0f}", "Restrains")):
        P.T(KX0 + 2.1, yy, num, FT, va="center")
        if word:
            P.T(KX0 + 5.3, yy, word, FT, va="center", color=ts.MUTED)
    YNS = KB0 - 3.4
    P.base.add_patch(Rectangle((KX0, YNS - 0.7), 2.2, 1.4, fc=ts.ABSENT, ec=ts.RULE, lw=0.3))
    P.T(KX0 + 2.9, YNS, "Not screened", FT, va="center")

    # record card: one line per schema block (SCHEMA.md order), values joined by " · "
    HARVEST_REF = {"restimulation": "", "stimulation": " after stimulation",
                   "library_introduction": " after library introduction"}
    STIM = {"ImmunoCult Human CD3/CD28/CD2 T Cell Activator": "CD3/CD28/CD2 restimulation"}
    fdr_txt = "FDR < 0.001" if REC["fdr"] < 1e-3 else f"FDR {REC['fdr']:.3f}"
    hv = REC["harvest"]
    hv = hv[:-1] + " h" if hv.endswith("h") else hv[:-1] + " d"
    SEP = " · "
    # fields shown per block vs fields defined per block in SCHEMA.md 0.2.0
    SHOWN = {"Target": 3, "Cellular system": 5, "Intervention": 4, "Assay": 3, "Phenotype": 3,
             "Effect": 3, "Screen": 4}
    N_SCHEMA = {"Target": 5, "Cellular system": 12, "Intervention": 10, "Assay": 9, "Phenotype": 5,
                "Effect": 6, "Screen": 19}
    CARD = [("Target", REC["gene"], SEP.join(["", REC["gene_id"], REC["target_type"]])),
            ("Cellular system", None, SEP.join([f"{REC['cell_name']} ({REC['cell_type_id']})",
                                                SPECIES[REC["organism"]], REC["cell_class"],
                                                REC["airr_class"]])),
            ("Intervention", None, SEP.join([f"{MOD[REC['intervention_mode']]} ({REC['nuclease']})",
                                             REC["delivery"], REC["library_mode"]])),
            ("Assay", None, SEP.join([STIM[REC["stimulation"]],
                                      f"harvest {hv}{HARVEST_REF[REC['harvest_ref']]}",
                                      COND[REC["selection_category"]].lower()])),
            ("Phenotype", None, SEP.join([REC["phenotype_name"],
                                          REC["phenotype_category"].replace("_", " "),
                                          REC["phenotype_method"].replace("_", " ")])),
            ("Effect", None, SEP.join([f"log2 fold change +{REC['logfc']:.2f}", fdr_txt,
                                       REC["test"]])),
            ("Screen", None, SEP.join([f"{REC['author']} {REC['year']}", REC["doi"],
                                       f"{REC['n_targets']:,} genes"]))]
    HEAD, PADB = 3.5, 0.5
    ROWH = (2.95 * 7 + 4.0 + 0.8 - HEAD - PADB) / 8
    CX0, CX1 = L0 + 0.5, L1
    CT = ABOT - 3.5
    CB = CT - (PADB + ROWH * (len(CARD) + 1) + HEAD)
    P.base.add_patch(FancyBboxPatch((CX0, CB), CX1 - CX0, CT - CB, fc="white", ec=ts.INK, lw=LW,
                                    boxstyle="round,pad=0,rounding_size=1.2", zorder=2))
    P.base.plot([xh + ACW / 2] * 2, [ABOT, CT], color=ts.INK, lw=LW, zorder=3)
    P.T(CX0 + 2.0, CT - HEAD / 2, "Schema block", FT, va="center", color=ts.MUTED, zorder=4)
    P.T(LAX, CT - HEAD / 2, f"{REC['author']} {REC['year']}  ·  {REC['intervention_mode']}  ·  "
        f"{REC['phenotype_name']}", FA, va="center", zorder=4)
    P.base.plot([CX0 + 2.0, CX1 - 2.0], [CT - HEAD] * 2, color=ts.RULE, lw=0.4, zorder=4)
    for k, (blk, italic, val) in enumerate(CARD):
        yc = CT - HEAD - (k + 0.5) * ROWH
        P.T(CX0 + 2.0, yc, blk, FT, va="center", color=ts.MUTED, zorder=4)
        x = LAX
        if italic:                                       # gene symbol in italics
            P.T(x, yc, italic, FT, va="center", style="italic", zorder=4)
            x += text_mm(italic, FT, "italic") + 0.35
        P.T(x, yc, val + " …", FT, va="center", zorder=4)
        last = k == len(CARD) - 1
        P.base.plot([CX0 + 2.0, CX1 - 2.0], [yc - ROWH / 2] * 2, color=ts.RULE if last else "#E6E8EB",
                    lw=0.4 if last else 0.3, zorder=4)
    yc = CT - HEAD - (len(CARD) + 0.5) * ROWH
    P.T(CX0 + 2.0, yc, f"{sum(SHOWN.values())} of {sum(N_SCHEMA.values())} schema fields shown; "
        "… = further fields in the block, not shown", FT, va="center", color=ts.MUTED, zorder=4)
    P.letter(LET_L, ROW1_TOP, "a")
    return CB


# ═════════════════════════════ b: headline numbers + composition bars (right column)
def panel_b(P, d):
    HL, UP, A = d["HL"], d["UP"], d["A"]
    assert len(A) == HL["fai"] and A.n_effects.sum() == HL["effects"]
    TILES = [(HL["studies"], "Publications", f"{HL['years'][0]}–{HL['years'][1]}"),
             (HL["fai"], "Assay instances", f"{HL['fai'] / HL['studies']:.1f} per publication"),
             (UP["unique_perturbations"], "Unique perturbations", "Gene × perturbation type"),
             (HL["effects"], "Gene-level effects", f"Mean {HL['effects'] / HL['fai']:,.0f} per assay")]
    TCW, TROW = (R1 - R0) / 2, 9.6                       # 2 x 2 tiles
    for k, (v, lab, sub) in enumerate(TILES):
        tx = R0 + 0.3 + (k % 2) * TCW
        ty = ROW1_TOP - 0.6 - (k // 2) * TROW
        P.base.plot([tx, tx], [ty - 8.4, ty], color=SLATE, lw=0.8, solid_capstyle="butt")
        P.T(tx + 1.3, ty - 1.4, f"{v:,}", FN, va="center")
        P.T(tx + 1.3 + text_mm(f"{v:,}", FN) + 1.2, ty - 1.4, lab, FT, va="center")
        P.T(tx + 1.3, ty - 4.6, sub, FT, va="center", color=ts.MUTED)
    tiles_bot = ROW1_TOP - 0.6 - TROW - 8.4

    GROUPS = [("species", "Species", ["Human", "Mouse", "Rat"]),
              ("receptor", "Antigen\nreceptor", ["TCR", "CAR"]),
              ("modality", "Perturbation", ["CRISPRn", "CRISPRi", "CRISPRa", "knock-in", "overexpression"]),
              ("library_scale", "Library\nscale", ["Genome-wide", "Intermediate", "Focused"])]
    # colours dark -> light by assay count within each row (library scale: by library size)
    GCOL = {}
    for col, _, order in GROUPS:
        assert set(A[col]) == set(order), col
        n = A.groupby(col).size().reindex(order)
        ranked = order if col == "library_scale" else list(n.sort_values(ascending=False, kind="stable").index)
        pal = {2: [EVO[0], EVO[2]], 3: [EVO[0], EVO[1], EVO[3]], 5: EVO}[len(order)]
        GCOL[col] = dict(zip(ranked, pal))
    BX0, KX = RAX, R1 - 22.5
    BX1 = KX - 2.5
    BAR, BG, ROWK, GAPG = 2.5, 0.4, 2.35, 1.8
    y_top = tiles_bot - 3.2
    for col, title, order in GROUPS:
        slot_h = max(2 * BAR + BG, len(order) * ROWK)
        cy = y_top - slot_h / 2
        a = A.groupby(col).agg(assays=("fai", "size"), effects=("n_effects", "sum")).loc[order]
        for j, meas in enumerate(("assays", "effects")):
            yb = cy + BG / 2 if j == 0 else cy - BG / 2 - BAR
            frac = a[meas] / a[meas].sum()
            x = BX0
            for k, f in frac.items():
                w = f * (BX1 - BX0)
                c = GCOL[col][k]
                P.base.add_patch(Rectangle((x, yb), w, BAR, fc=c, ec="white", lw=0.3))
                lab = f"{a.loc[k, meas]:,}"
                if w > text_mm(lab, FT) + 1.2:          # number only if it fits in the segment
                    P.T(x + w / 2, yb + BAR / 2, lab, FT, ha="center", va="center", color=ink_on(c))
                x += w
            P.T(BX0 - 0.8, yb + BAR / 2, "Assays" if j == 0 else "Effects", FT, ha="right",
                va="center", color=ts.MUTED)
        P.T(R0 + 0.3, cy, title, FT, ha="left", va="center", linespacing=1.0)
        ky = cy + (len(order) - 1) * ROWK / 2
        for i, k in enumerate(order):
            yy = ky - i * ROWK
            c = GCOL[col][k]
            P.base.add_patch(Rectangle((KX, yy - 0.7), 2.0, 1.4, fc=c, ec=edge_for(c), lw=0.25))
            P.T(KX + 2.6, yy, MOD.get(k, k), FT, va="center")
        y_top -= slot_h + GAPG
    P.letter(LET_R, ROW1_TOP, "b")
    return y_top + GAPG, BX1


# ═══════════════════════════════════════════ c: growth (left plot | right plot, one row)
def end_labels(ax_, yrs, stack, names, span, ax_h_mm, ax_w_mm, min_gap_mm=2.5):
    """Direct labels at the right end of a stacked area, spread to a minimum gap."""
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
        ax_.text(x + 3.7 * u, yl, nm, va="center", ha="left", fontsize=FT, color=ts.INK,
                 clip_on=False)


def panel_c(P, d, top, bx1):
    HL, A = d["HL"], d["A"]
    yrs = list(range(HL["years"][0], HL["years"][1] + 1))
    mods = ["CRISPRn", "CRISPRi", "CRISPRa", "knock-in", "overexpression"]
    MCOL = dict(zip(mods, [DBLUE, MBLUE, LBLUE, LYELLOW, ORANGE]))
    sps = ["Human", "Mouse", "Rat"]
    SCOL = dict(zip(sps, [DRED, VERM, ORANGE]))
    CHP, CW_L, CW_R = 21.0, 36.0, bx1 - RAX
    CY = top - 2.0 - CHP
    ac1 = P.axm(LAX, CY, CW_L, CHP)
    ac2 = P.axm(RAX, CY, CW_R, CHP)
    cum = np.array([[((A.modality == m) & (A.year <= y)).sum() for y in yrs] for m in mods])
    assert cum[:, -1].sum() == HL["fai"]
    ac1.stackplot(yrs, cum, colors=[MCOL[m] for m in mods], lw=0)
    cumE = np.array([[A.loc[(A.species == s) & (A.year <= y), "n_effects"].sum() for y in yrs]
                     for s in sps]) / 1e6
    ac2.stackplot(yrs, cumE, colors=[SCOL[s] for s in sps], lw=0)
    for ax_, stk in ((ac1, cum), (ac2, cumE)):
        tops = np.cumsum(stk, axis=0)
        ax_.plot(yrs, tops[-1], color=OUTLINE, lw=0.3)
        for i in range(len(stk) - 1):
            ax_.plot(yrs, tops[i], color="white", lw=0.25)
    Y1, Y2 = 200, 1.4
    end_labels(ac1, yrs, cum, [(MOD[m], MCOL[m]) for m in mods], Y1, CHP, CW_L)
    end_labels(ac2, yrs, cumE, [(s, SCOL[s]) for s in sps], Y2, CHP, CW_R)
    for ax_, ylab, ylim in ((ac1, "Cumulative\nassay instances", (0, Y1)),
                            (ac2, "Cumulative effects\n(millions)", (0, Y2))):
        ax_.set_xlim(yrs[0], yrs[-1]); ax_.set_ylim(*ylim)
        ax_.set_xticks(yrs[::2], [str(y) for y in yrs[::2]])
        style_axes(ax_)
        ax_.set_ylabel(ylab, fontsize=FA, labelpad=2.0, linespacing=1.0)
        ax_.set_xlabel("Publication year", fontsize=FA, labelpad=1.5)
    ac1.set_yticks([0, 100, 200])
    ac2.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1.0"])
    P.letter(LET_L, top, "c")
    return CY - 8.0


# ═══════════════════════ d: selection pressure x measured phenotype (left column, row 3)
def panel_d(P, d, plot_top, plot_h, r3_top):
    A = d["A"]
    gp = A.groupby("phenotype_category").size()
    gc = A.groupby("selection_pressure").size()
    rows = [p for p in gp.sort_values(ascending=False, kind="stable").index if p != "other"] + ["other"]
    TAIL = [c for c in ("none", "unspecified") if c in gc.index]      # set apart on the right
    cols = [c for c in gc.sort_values(ascending=False, kind="stable").index if c not in TAIL] + TAIL
    MX = (pd.crosstab(A.phenotype_category, A.selection_pressure)
          .reindex(index=rows, columns=cols).fillna(0).astype(int))
    RCOL = dict(zip(rows, RAINBOW7 + [OTHER_GREY]))
    TOPBAR, RBW = 6.5, 11.0
    CWD = (L1 - 1.5 - RBW - LAX) / len(cols)
    CHD = (plot_h - TOPBAR - 1.0) / len(rows)
    DY0 = plot_top - plot_h
    axd = P.axm(LAX, DY0, CWD * len(cols), CHD * len(rows))
    axd.set_xlim(-0.5, len(cols) - 0.5); axd.set_ylim(len(rows) - 0.5, -0.5)
    VMAX, SMAX = int(MX.values.max()), 52.0              # bubble area proportional to count
    for i, p in enumerate(rows):
        if i:
            axd.axhline(i - 0.5, color="#EEEFF1", lw=0.3, zorder=0)
        for j in range(len(cols)):
            v = MX.iat[i, j]
            if not v:
                continue
            c = RCOL[p]
            s = max(SMAX * v / VMAX, 1.8)
            axd.scatter(j, i, s=s, color=c, lw=0.3, edgecolors=edge_for(c), zorder=3)
            r_mm = np.sqrt(s) / 2 * 25.4 / 72
            axd.text(j + (r_mm + 0.35) / CWD, i, str(v), ha="left", va="center", fontsize=FT, zorder=4)
    axd.set_xticks(range(len(cols)), [COND[c] for c in cols], rotation=45, ha="right",
                   rotation_mode="anchor", fontsize=FT)
    axd.set_yticks(range(len(rows)), [PHENO[p] for p in rows], fontsize=FT)
    axd.tick_params(length=0, pad=1.5)
    for sp in axd.spines.values():
        sp.set_visible(True); sp.set_linewidth(LW); sp.set_color(ts.RULE)
    if TAIL:
        axd.axvline(len(cols) - len(TAIL) - 0.5, color=ts.MUTED, lw=0.4, ls=(0, (2, 1.5)))
    axd.set_xlabel("Selection pressure", fontsize=FA, labelpad=1.5)
    axd.set_ylabel("Measured phenotype", fontsize=FA, labelpad=2.0)

    adt = P.axm(LAX, plot_top - TOPBAR, CWD * len(cols), TOPBAR)       # assays per column
    adt.bar(range(len(cols)), gc.loc[cols], 0.5, color=SLATE, lw=0)
    for xi, v in enumerate(gc.loc[cols]):
        adt.text(xi, v + 1.5, str(v), ha="center", va="bottom", fontsize=FT)
    adt.set_xlim(-0.5, len(cols) - 0.5); adt.set_ylim(0, 60)
    adt.set_xticks([]); adt.set_yticks([0, 50]); style_axes(adt)
    adt.spines["bottom"].set_visible(False)
    adt.set_ylabel("Assays", fontsize=FA, labelpad=1.5)

    adr = P.axm(L1 - RBW, DY0, RBW, CHD * len(rows))                    # assays per row
    adr.barh(range(len(rows)), gp.loc[rows], 0.5, color=[RCOL[p] for p in rows],
             edgecolor=[edge_for(RCOL[p]) for p in rows], lw=0.3)
    for yi, v in enumerate(gp.loc[rows]):
        adr.text(v + 2.0, yi, str(v), va="center", fontsize=FT)
    adr.set_ylim(len(rows) - 0.5, -0.5); adr.set_xlim(0, 80)
    adr.set_yticks([]); adr.set_xticks([0, 60]); style_axes(adr)
    adr.spines["left"].set_visible(True)
    adr.set_xlabel("Assays", fontsize=FA, labelpad=1.5)
    P.letter(LET_L, r3_top, "d")


# ═══════════════════ e: proliferation vs persistence knockout scores (right column, row 3)
def panel_e(P, d, plot_top, plot_h, r3_top):
    E = d["E"]
    neg = E[E.category == "enhancer"]                    # knockout raises both
    pos = E[E.category == "required"]                    # knockout lowers both
    EW = 50.0
    axe = P.axm(RAX, plot_top - plot_h, EW, plot_h)
    XL, YL = (-0.55, 0.55), (-0.62, 0.62)
    for (qx, qy) in ((0, 0), (XL[0], YL[0])):            # shade the two concordant quadrants
        axe.add_patch(Rectangle((qx, qy), abs(XL[0]) if qx < 0 else XL[1],
                                abs(YL[0]) if qy < 0 else YL[1], fc=LYELLOW, alpha=0.35, ec="none",
                                zorder=0))
    axe.scatter(E.x_proliferation, E.y_persistence, s=0.3, color=POINT_GREY, lw=0, zorder=1,
                rasterized=True)
    axe.axhline(0, color=ts.RULE, lw=0.4, zorder=1.5)
    axe.axvline(0, color=ts.RULE, lw=0.4, zorder=1.5)
    axe.scatter(neg.x_proliferation, neg.y_persistence, s=11, marker="o", color=VERM,
                edgecolors="white", lw=0.35, zorder=4)
    axe.scatter(pos.x_proliferation, pos.y_persistence, s=10, marker="s", color=DBLUE,
                edgecolors="white", lw=0.35, zorder=4)
    axe.text(0.02, YL[1] - 0.02, "Knockout raises both", fontsize=FT, ha="left", va="top",
             color=ts.INK, zorder=3)
    axe.text(-0.02, YL[0] + 0.02, "Knockout lowers both", fontsize=FT, ha="right", va="bottom",
             color=ts.INK, zorder=3)
    # hand-placed gene labels (data units): x, y, alignment
    LAB = {"PTPN2": (0.575, 0.59, "left"), "SOCS1": (0.575, 0.50, "left"),
           "ZC3H12A": (0.575, 0.41, "left"), "TET2": (0.33, 0.28, "center"),
           "NR4A1": (0.19, 0.065, "center"), "RASA2": (0.575, 0.15, "left"),
           "CBLB": (0.575, 0.05, "left"),
           "FOXO1": (-0.277, 0.0, "center"), "IL2RA": (-0.354, -0.26, "center"),
           "BACH2": (-0.10, -0.28, "center"), "BATF": (-0.415, -0.447, "left")}
    assert set(LAB) == set(neg.gene) | set(pos.gene)
    for _, r in pd.concat([neg, pos]).iterrows():
        tx, ty, ha = LAB[r.gene]
        px, py = r.x_proliferation, r.y_persistence
        if ha == "left":
            ex, ey = tx - 0.01, ty
        else:
            ex, ey = tx, ty + (-0.025 if ty > py else 0.03)
        axe.plot([px, ex], [py, ey], color=ts.MUTED, lw=0.35, zorder=3, clip_on=False)
        axe.text(tx, ty, r.gene, fontsize=FT, style="italic", ha=ha,
                 va="center" if ha != "center" else ("bottom" if ty > py else "top"),
                 color=ts.INK, zorder=5, clip_on=False)
    axe.set_xlim(*XL); axe.set_ylim(*YL)
    ticks = [-0.5, -0.25, 0, 0.25, 0.5]
    axe.set_xticks(ticks, ["−0.5", "", "0", "", "0.5"])
    axe.set_yticks(ticks, ["−0.5", "", "0", "", "0.5"])
    style_axes(axe)
    axe.set_xlabel("Proliferation (knockout raises →)", fontsize=FA, labelpad=1.5)
    axe.set_ylabel("Persistence (knockout raises →)", fontsize=FA, labelpad=1.0)
    ENTRIES = [("o", VERM, r"Example established negative regulators — knockout raises both "
                          r"(e.g. $\it{PTPN2}$, $\it{SOCS1}$)"),
               ("s", DBLUE, r"Example established positive regulators — knockout lowers both "
                            r"(e.g. $\it{BATF}$, $\it{IL2RA}$)"),
               ("o", POINT_GREY, "All genes scored on both axes")]
    yy, LX = plot_top - plot_h - 10.0, R0 + 1.2
    for mk, c, txt in ENTRIES:
        P.base.scatter([LX], [yy], s=9 if c != POINT_GREY else 4, marker=mk, color=c, lw=0)
        P.T(LX + 1.4, yy, txt, FT, va="center")
        yy -= 2.7
    P.letter(LET_R, r3_top, "e")


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    plt.rcParams.update({"axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW,
                         "xtick.labelsize": FT, "ytick.labelsize": FT})
    d = load()
    P = Page()
    a_bot = panel_a(P, d)
    b_bot, bx1 = panel_b(P, d)
    row2_bot = panel_c(P, d, min(a_bot, b_bot) - GAP_ROW, bx1)
    r3_top = row2_bot - GAP_ROW
    plot_top, plot_h = r3_top - 3.0, 44.0                # d (bars + matrix) and e share top/height
    panel_d(P, d, plot_top, plot_h, r3_top)
    panel_e(P, d, plot_top, plot_h, r3_top)
    plt.rcParams["savefig.bbox"] = "standard"
    plt.rcParams["savefig.dpi"] = 500
    paths = ts.save(P.fig, Path(out_dir) / "Figure1")
    plt.close(P.fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE / "out"), help="output directory")
    print(*main(ap.parse_args().out), sep="\n")
