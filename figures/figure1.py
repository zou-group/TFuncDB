"""Figure 1c — the structure of TFuncDB, illustrated.

Redraws panel c of the published Figure 1 from figures/source_data/figure1/. Panels a and b (the T cell Curator
workflow and its agents) are artwork, not results, and are not part of this repository. Nothing is read from
outside the repository.

  c  left to right: a gene x assay slice of the database (standardized effect heatmap, eight assays plus the
     highlighted Schmidt 2022 CRISPRa IL-2 assay), the effect key, and the record card of the highlighted VAV1
     effect, one line per schema block; a connector joins the highlighted cell to the card

Source data (regenerate with figures/maintainer/figure1_source_data.py, maintainer only):
  headline.json, panel_a_matrix.csv, panel_a_record.json

Usage:  python figures/figure1.py [--out DIR]       (default DIR = figures/out)
Writes Figure1.pdf / .svg / .png (180 x 29 mm strip, PNG at 450 dpi).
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
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

SRC = HERE / "source_data" / "figure1"
FT, FA = 6.0, 6.5                    # ticks/labels, axis titles (pt)
LW = 0.5                             # frames (pt)
W, H = 180.0, 29.0                   # the panel-c strip of the published page (mm)

MOD = {"CRISPRn": "CRISPR knockout", "CRISPRi": "CRISPR interference",
       "CRISPRa": "CRISPR activation", "knock-in": "Knock-in", "overexpression": "Overexpression"}
COND = {"marker_sorting": "Marker\nsorting", "tumor_challenge": "Tumor\nchallenge",
        "proliferation": "Proliferation\nselection", "chronic_stimulation": "Chronic\nstimulation",
        "infection": "Infection", "suppressive_condition": "Immuno-\nsuppression",
        "trafficking": "In vivo\ntrafficking", "activation": "Activation",
        "cytokine_polarization": "Cytokine\npolarization", "none": "No\nselection",
        "unspecified": "Not\nspecified"}
SPECIES = {"NCBITaxon:9606": "human", "NCBITaxon:10090": "mouse", "NCBITaxon:10116": "rat"}
HARVEST_REF = {"restimulation": "after restimulation", "stimulation": "after stimulation",
               "library_introduction": "after library introduction"}
STIM = {"ImmunoCult Human CD3/CD28/CD2 T Cell Activator": "CD3/CD28/CD2 restimulation"}
# schema fields per block (66 in total) and how many of them the card shows
SHOWN = {"Target": 3, "Cellular system": 5, "Intervention": 4, "Assay": 3, "Phenotype": 3, "Effect": 3,
         "Screen": 4}
N_SCHEMA = {"Target": 5, "Cellular system": 12, "Intervention": 10, "Assay": 9, "Phenotype": 5,
            "Effect": 6, "Screen": 19}


def load():
    """All plotted values come from these files."""
    return dict(HL=json.load(open(SRC / "headline.json")),
                PA=pd.read_csv(SRC / "panel_a_matrix.csv", index_col=0),
                REC=json.load(open(SRC / "panel_a_record.json")))


def text_mm(s, pt, style="normal"):
    """Rendered width of a string in mm (used to fit labels)."""
    fp = FontProperties(family=plt.rcParams["font.family"], style=style)
    return TextPath((0, 0), s, size=pt, prop=fp).get_extents().width * 25.4 / 72


def draw(fig, base, d):
    HL, PA, REC = d["HL"], d["PA"], d["REC"]
    assert REC["n_assays"] == HL["fai"]

    def T(x, y, s, size=FT, **kw):
        kw.setdefault("color", ts.INK)
        return base.text(x, y, s, fontsize=size, **kw)

    # ── heatmap (left) ─────────────────────────────────────────────────────────────────────
    VCLIP = 3.0
    CMAP = ts.diverging()                                    # red = positive = gene promotes
    genes, labs = list(PA.index), list(PA.columns)
    n_main = len(labs) - 1
    slot = list(range(n_main)) + [n_main + 1]
    AX0, ACW, ARH = 16.0, 4.2, 2.75
    ATOP = H - 4.6
    ABOT = ATOP - ARH * len(genes)
    for i, g in enumerate(genes):
        yb = ATOP - (i + 1) * ARH
        for j in range(len(labs)):
            v = PA.iat[i, j]
            fc = ts.ABSENT if np.isnan(v) else CMAP((np.clip(v, -VCLIP, VCLIP) + VCLIP) / (2 * VCLIP))
            base.add_patch(Rectangle((AX0 + slot[j] * ACW, yb), ACW, ARH, fc=fc, ec="white", lw=0.5))
        T(AX0 - 0.8, yb + ARH / 2, g, FT, ha="right", va="center", style="italic")
    xg = AX0 + (n_main + 0.5) * ACW
    for dy in (-0.9, 0.0, 0.9):
        base.add_patch(plt.Circle((xg, (ATOP + ABOT) / 2 + dy), 0.22, fc=ts.MUTED, ec="none"))
    XA0, XA1 = AX0, AX0 + (slot[-1] + 1) * ACW
    YB = ATOP + 0.9
    base.plot([XA0 + 0.15, XA0 + 0.15, XA1 - 0.15, XA1 - 0.15], [YB, YB + 0.7, YB + 0.7, YB],
              color=ts.INK, lw=LW, solid_joinstyle="miter")
    T((XA0 + XA1) / 2, YB + 1.2, "Assays", FA, ha="center", va="bottom")
    xh = AX0 + slot[-1] * ACW
    base.add_patch(Rectangle((xh, ABOT), ACW, ATOP - ABOT, fc="none", ec=ts.INK, lw=LW, zorder=5))
    gi = genes.index(REC["gene"])
    assert gi == len(genes) - 1
    y_vav = ATOP - (gi + 0.5) * ARH
    base.add_patch(Rectangle((xh, ATOP - (gi + 1) * ARH), ACW, ARH, fc="none", ec=ts.INK, lw=1.0,
                             zorder=6))

    # ── effect key (between heatmap and card, above the connector) ────────────────────────
    KX0 = XA1 + 4.5
    KB1 = ATOP - 1.0
    KB0 = KB1 - 11.0
    T(KX0, KB1 + 1.8, "Effect", FA, va="center")
    akey = fig.add_axes([KX0 / W, KB0 / H, 1.4 / W, (KB1 - KB0) / H])
    akey.imshow(np.linspace(0, 1, 256)[:, None], cmap=CMAP, aspect="auto", origin="lower",
                extent=(0, 1, 0, 1))
    akey.axis("off")
    for yy, num, word in ((KB1 - 0.3, f"+{VCLIP:.0f}", "Promotes"), ((KB0 + KB1) / 2, "0", ""),
                          (KB0 + 0.3, f"−{VCLIP:.0f}", "Restrains")):
        T(KX0 + 2.1, yy, num, FT, va="center")
        if word:
            T(KX0 + 5.3, yy, word, FT, va="center", color=ts.MUTED)
    YNS = KB0 - 3.4
    base.add_patch(Rectangle((KX0, YNS - 0.7), 2.2, 1.4, fc=ts.ABSENT, ec=ts.RULE, lw=0.3))
    T(KX0 + 2.9, YNS, "Not screened", FT, va="center")
    KEY_R = KX0 + max(5.3 + text_mm("Restrains", FT), 2.9 + text_mm("Not screened", FT))
    assert YNS - 0.7 > y_vav + 1.0                            # connector runs below the key

    # ── record card (right) ───────────────────────────────────────────────────────────────
    fdr_txt = "FDR < 0.001" if REC["fdr"] < 1e-3 else f"FDR {REC['fdr']:.3f}"
    hv = REC["harvest"]
    hv = hv[:-1] + " h" if hv.endswith("h") else hv[:-1] + " d"
    SEP = " · "
    assert sum(N_SCHEMA.values()) == 66 and all(SHOWN[b] < N_SCHEMA[b] for b in SHOWN)
    CARD = [("Target", REC["gene"], SEP.join(["", REC["gene_id"], REC["target_type"]])),
            ("Cellular system", None, SEP.join([f"{REC['cell_name']} ({REC['cell_type_id']})",
                                                SPECIES[REC["organism"]], REC["cell_class"],
                                                REC["airr_class"]])),
            ("Intervention", None, SEP.join([f"{MOD[REC['intervention_mode']]} ({REC['nuclease']})",
                                             REC["delivery"], REC["library_mode"]])),
            ("Assay", None, SEP.join([STIM[REC["stimulation"]],
                                      f"harvest {hv} {HARVEST_REF[REC['harvest_ref']]}".replace(
                                          " after restimulation", ""),
                                      COND[REC["selection_category"]].replace("\n", " ").lower()])),
            ("Phenotype", None, SEP.join([REC["phenotype_name"],
                                          REC["phenotype_category"].replace("_", " "),
                                          REC["phenotype_method"].replace("_", " ")])),
            ("Effect", None, SEP.join([f"log2 fold change +{REC['logfc']:.2f}",
                                       fdr_txt, REC["test"]])),
            ("Screen", None, SEP.join([f"{REC['author']} {REC['year']}", REC["doi"],
                                       f"{REC['n_targets']:,} genes"]))]
    assert abs(REC["logfc"] - REC["signed_score"]) < 1e-9
    HEAD, PADB = 3.5, 0.5
    ROWH = (2.95 * 7 + 4.0 + 0.8 - HEAD - PADB) / 8
    CX1 = W - 0.5
    CW = 85.5
    CX0 = CX1 - CW
    VX = CX0 + 23.5
    CB = y_vav - 2.6                                         # connector meets the footer row
    CT = CB + PADB + ROWH * (len(CARD) + 1) + HEAD
    assert CT < H - 0.3 and CB > 0.3, (CB, CT)
    assert KEY_R + 3.0 < CX0, (KEY_R, CX0)
    assert CB + 1.4 < y_vav < CT - 1.4                       # connector meets the card's straight edge
    base.add_patch(FancyBboxPatch((CX0, CB), CX1 - CX0, CT - CB, fc="white", ec=ts.INK, lw=LW,
                                  boxstyle="round,pad=0,rounding_size=1.2", zorder=2))
    base.plot([xh + ACW, CX0], [y_vav, y_vav], color=ts.INK, lw=LW, zorder=3)
    T(CX0 + 2.0, CT - HEAD / 2, "Schema block", FT, va="center", color=ts.MUTED, zorder=4)
    T(VX, CT - HEAD / 2, f"{REC['author']} {REC['year']}  ·  {REC['intervention_mode']}  ·  "
      f"{REC['phenotype_name']}", FA, va="center", zorder=4)
    base.plot([CX0 + 2.0, CX1 - 2.0], [CT - HEAD] * 2, color=ts.RULE, lw=0.4, zorder=4)
    for k, (blk, italic, val) in enumerate(CARD):
        yc = CT - HEAD - (k + 0.5) * ROWH
        T(CX0 + 2.0, yc, blk, FT, va="center", color=ts.MUTED, zorder=4)
        x = VX
        if italic:
            T(x, yc, italic, FT, va="center", style="italic", zorder=4)
            x += text_mm(italic, FT, "italic") + 0.35
        val = val + " …"
        T(x, yc, val, FT, va="center", zorder=4)
        assert CX0 + 2.0 + text_mm(blk, FT) < VX - 1.0, blk
        assert x + text_mm(val, FT) < CX1 - 1.5, blk
        last = k == len(CARD) - 1
        base.plot([CX0 + 2.0, CX1 - 2.0], [yc - ROWH / 2] * 2, color=ts.RULE if last else "#E6E8EB",
                  lw=0.4 if last else 0.3, zorder=4)
    n_shown, n_all = sum(SHOWN.values()), sum(N_SCHEMA.values())
    yc = CT - HEAD - (len(CARD) + 0.5) * ROWH
    T(CX0 + 2.0, yc, f"{n_shown} of {n_all} schema fields shown; … = further fields in the block, not shown",
      FT, va="center", color=ts.MUTED, zorder=4)
    base.text(1.5, H - 2.9, "c", fontsize=8, fontweight="bold", va="baseline", ha="left", color=ts.INK)


def main(out_dir: Path | str = HERE / "out") -> list[Path]:
    plt.rcParams["savefig.bbox"] = "standard"      # exact 180 x 29 mm page
    plt.rcParams["savefig.dpi"] = 450
    fig = plt.figure(figsize=(W * ts.MM, H * ts.MM))
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W); base.set_ylim(0, H); base.axis("off")
    draw(fig, base, load())
    problems = ts.nature_check(fig)
    paths = ts.save(fig, Path(out_dir) / "Figure1")
    plt.close(fig)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output directory")
    print(*main(ap.parse_args().out), sep="\n")
