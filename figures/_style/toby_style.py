"""toby_style — Toby's figure house style (RdBu palette + Helvetica-metric font).

Zero setup. From any Python:

    from _style import toby_style as ts   # vendored copy, see figures/_style/
    ts.apply()                                   # fonts + rcParams, idempotent
    fig, ax = ts.figure(width="double", height_mm=60)
    ax.plot(x, y, color=ts.CRIMSON)
    ts.panel_letter(fig, "a")
    ts.save(fig, "/path/out/figure1a")           # writes .pdf .svg .png

Fonts ship inside this folder (TeX Gyre Heros, GUST Font License), so nothing
depends on TeX Live or a system font install. Falls back to DejaVu Sans with a
warning if the bundled files are missing.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_hex, to_rgba

HERE = Path(__file__).resolve().parent

# ════════════════════════════════════════════════════════════════════ palette
# The reference card (references/color_schema.jpg) — ColorBrewer RdBu, 8 steps.
CRIMSON = "#B2182B"   # 1 深绯红 deep crimson      — main line / primary series
BRICK = "#D6604D"     # 2 砖红   brick red        — emphasis
PEACH = "#F4A582"     # 3 蜜桃橙 peach orange     — secondary emphasis
APRICOT = "#FDDBC7"   # 4 浅杏粉 light apricot    — band / interval fill
MIST = "#D1E5F0"      # 5 雾蓝灰 mist blue-grey   — cool contrast fill
SKY = "#92C5DE"       # 6 天青蓝 sky blue         — gradient transition
LAKE = "#4393C3"      # 7 湖蓝   lake blue        — dark contrast
DEEP = "#2166AC"      # 8 深海蓝 deep sea blue    — background / anchor

RDBU8 = [CRIMSON, BRICK, PEACH, APRICOT, MIST, SKY, LAKE, DEEP]

# Canonical RdBu-11 extensions — same family, use when 8 is not enough.
MAROON = "#67001F"    # darkest red
NAVY = "#053061"      # darkest blue (preferred 7th categorical; never use grey)
WHITE_MID = "#F7F7F7" # diverging midpoint

# Neutrals — NOT categorical colours. Grey as a category reads as "missing".
ABSENT = "#EDEDEF"    # missing / not reported / NA cells
INK = "#1A1A1A"       # body text
MUTED = "#55585C"     # de-emphasised text (optional fields, secondary labels)
RULE = "#AFAFAF"      # thin frames, separators

ROLES = {
    "main": CRIMSON, "emphasis": BRICK, "secondary": PEACH, "band_warm": APRICOT,
    "band_cool": MIST, "transition": SKY, "contrast": LAKE, "anchor": DEEP,
}

# ── categorical selection: strong colours first, pale fills only when forced
_CAT_ORDER = {
    1: [DEEP],
    2: [CRIMSON, DEEP],
    3: [CRIMSON, PEACH, DEEP],
    4: [CRIMSON, PEACH, SKY, DEEP],
    5: [CRIMSON, BRICK, PEACH, LAKE, DEEP],
    6: [CRIMSON, BRICK, PEACH, SKY, LAKE, DEEP],
    7: [CRIMSON, BRICK, PEACH, SKY, LAKE, DEEP, NAVY],
    8: RDBU8,
    9: [MAROON] + RDBU8,
    10: [MAROON] + RDBU8 + [NAVY],
}


def categorical(n: int) -> list[str]:
    """n distinguishable colours along the red→blue ramp (ordered, so the
    sequence itself can encode order — e.g. experimental stage, dose, time).

    Skips the two pale swatches (APRICOT, MIST) until n >= 8 because their
    tints vanish and they read as fills, not categories.
    """
    if n < 1:
        raise ValueError("n >= 1")
    if n > 10:
        raise ValueError("more than 10 categories: aggregate, facet, or use a "
                         "continuous colormap instead")
    return list(_CAT_ORDER[n])


def tint(colour: str, f: float = 0.52) -> tuple:
    """Blend toward white by fraction f (0 = unchanged, 1 = white).
    Used for the 'optional / secondary / CI band' variant of a category colour.
    """
    r, g, b, a = to_rgba(colour)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f, a)


def shade(colour: str, f: float = 0.3) -> tuple:
    """Blend toward black by fraction f (for outlines / medians on a fill)."""
    r, g, b, a = to_rgba(colour)
    return (r * (1 - f), g * (1 - f), b * (1 - f), a)


# ── continuous colormaps
def diverging(positive_red: bool = True, extended: bool = True):
    """Red–white–blue diverging map. Default: positive = red, negative = blue.
    State the sign convention in the colourbar label; the reference card is
    itself inconsistent (panel D red=+1, panel 04 red=−1).
    """
    neg = [NAVY, DEEP, LAKE, SKY, MIST] if extended else [DEEP, LAKE, SKY, MIST]
    pos = [APRICOT, PEACH, BRICK, CRIMSON, MAROON] if extended else [APRICOT, PEACH, BRICK, CRIMSON]
    stops = neg + [WHITE_MID] + pos
    if not positive_red:
        stops = stops[::-1]
    return LinearSegmentedColormap.from_list("toby_rdbu", stops, N=256)


def sequential(hue: str = "blue"):
    """Single-hue sequential map from near-white to the darkest step."""
    stops = {"blue": ["#F7FBFF", MIST, SKY, LAKE, DEEP, NAVY],
             "red": ["#FFF5F0", APRICOT, PEACH, BRICK, CRIMSON, MAROON]}[hue]
    return LinearSegmentedColormap.from_list(f"toby_{hue}", stops, N=256)


# ════════════════════════════════════════════════════════════════════ fonts
FONT = "TeX Gyre Heros"
_FONT_FILES = ["texgyreheros-regular.otf", "texgyreheros-bold.otf",
               "texgyreheros-italic.otf", "texgyreheros-bolditalic.otf"]


def _register_fonts() -> str:
    for d in (HERE / "fonts",):
        found = [d / f for f in _FONT_FILES if (d / f).exists()]
        if found:
            for p in found:
                fm.fontManager.addfont(str(p))
            return FONT
    warnings.warn("TeX Gyre Heros not found; falling back to DejaVu Sans. "
                  "Expected texgyreheros-*.otf in figures/_style/fonts/.")
    return "DejaVu Sans"


# ════════════════════════════════════════════════════════════════ sizes (pt)
SIZE = {
    "panel_letter": 8.0,   # Nature: 8 pt, bold, upright, lower-case (a, b, c)
    "axis_label": 6.5,     # sentence case, units in parentheses
    "tick": 6.0,
    "legend": 6.0,
    "annotation": 6.0,
    "dense_label": 5.0,    # floor for tight row labels
    "min_print": 5.0,      # Nature: all other text 5–7 pt
    "max_print": 7.0,
}

MM = 1 / 25.4
# Nature: 90 mm single column, 180 mm double column, 170 mm full-page depth.
WIDTH_MM = {"single": 90, "onehalf": 120, "double": 180, "max": 180}
MAX_HEIGHT_MM = 170

_APPLIED = {"font": None}


def apply(font_scale: float = 1.0) -> str:
    """Register fonts and set rcParams. Safe to call repeatedly."""
    font = _APPLIED["font"] or _register_fonts()
    _APPLIED["font"] = font
    s = font_scale
    mpl.rcParams.update({
        "font.family": font,
        "font.size": SIZE["tick"] * s,
        "axes.labelsize": SIZE["axis_label"] * s,
        "axes.titlesize": SIZE["axis_label"] * s,
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "xtick.labelsize": SIZE["tick"] * s,
        "ytick.labelsize": SIZE["tick"] * s,
        "legend.fontsize": SIZE["legend"] * s,
        "legend.title_fontsize": SIZE["legend"] * s,
        "legend.frameon": False,
        "legend.handlelength": 1.0,
        "legend.handleheight": 0.8,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.labelpad": 2.5,
        "axes.prop_cycle": mpl.cycler(color=categorical(6)),
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.0,
        "ytick.major.size": 2.0,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 1.2,
        "ytick.minor.size": 1.2,
        "xtick.major.pad": 1.5,
        "ytick.major.pad": 1.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "patch.linewidth": 0.0,
        "errorbar.capsize": 1.5,
        "boxplot.flierprops.markersize": 1.5,
        "pdf.fonttype": 42,          # editable text in Illustrator
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 500,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.dpi": 150,
        "axes.formatter.use_mathtext": True,
        # math ($h_{t+1}$, $W_Q$) set in the same sans face as the text
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold",
        "mathtext.sf": font,
        "mathtext.cal": font,   # avoid a cursive fallback lookup
        "mathtext.default": "it",
    })
    return font


def figure(width: str | float = "double", height_mm: float = 60, axes: bool = True, **kw):
    """Figure sized in millimetres. width: 'single' | 'onehalf' | 'double' | mm.
    Returns (fig, ax); ax is None when axes=False (place axes yourself)."""
    import matplotlib.pyplot as plt
    apply()
    w = WIDTH_MM[width] if isinstance(width, str) else float(width)
    fig = plt.figure(figsize=(w * MM, height_mm * MM), **kw)
    return fig, (fig.add_subplot(111) if axes else None)


def panel_letter(fig, letter: str, x: float = 0.008, y: float = 0.995, **kw):
    """Bold lowercase panel letter at the figure's top-left corner."""
    kw = {"ha": "left", "va": "top", **kw}      # va="baseline" to align with SVG panels
    return fig.text(x, y, letter.lower(), fontsize=SIZE["panel_letter"],
                    fontweight="bold", color=INK, **kw)


def thousands(ax, axis: str = "y"):
    """Comma thousands separators (4,000; 16,384) as in Nature house style."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def direct_label(ax, x, y, text, colour, dx_pt: float = 2.0, key_pt: float = 6.0, **kw):
    """Label a series at its end: a short coloured keyline, then BLACK text.
    Nature asks for keylines to black labels rather than coloured text."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Affine2D, ScaledTranslation, offset_copy
    fig = ax.figure
    # segment drawn in points, anchored at the data point (works on log axes too)
    tf = (Affine2D().scale(1 / 72.0) + fig.dpi_scale_trans
          + ScaledTranslation(x, y, ax.transData))
    ax.add_line(Line2D([dx_pt, dx_pt + key_pt], [0, 0], transform=tf, color=colour,
                       lw=1.2, solid_capstyle="butt", clip_on=False))
    t = offset_copy(ax.transData, fig=fig, x=dx_pt + key_pt + 1.5, y=0, units="points")
    return ax.text(x, y, text, color=INK, va="center", ha="left",
                   fontsize=SIZE["annotation"], transform=t, clip_on=False, **kw)


def nature_check(fig, panel_letters: str = "abcdefghijklmnopqrstuvwxyz") -> list[str]:
    """Audit a finished figure against Nature's figure specifications.

    Checks: size within 180 x 170 mm; text 5-7 pt (panel letters 8 pt bold);
    no coloured text (black/grey only); TrueType-42 embedding. Returns the list of
    problems and prints them; an empty list means the figure passes.
    """
    import matplotlib.pyplot as plt  # noqa: F401
    from matplotlib.colors import to_rgb
    problems: list[str] = []
    w_mm, h_mm = (d * 25.4 for d in fig.get_size_inches())
    if w_mm > WIDTH_MM["max"] + 0.5:
        problems.append(f"width {w_mm:.0f} mm > 180 mm")
    if h_mm > MAX_HEIGHT_MM + 0.5:
        problems.append(f"height {h_mm:.0f} mm > 170 mm full-page depth")
    if mpl.rcParams["pdf.fonttype"] != 42:
        problems.append("pdf.fonttype must be 42 (editable, not outlined)")
    fig.canvas.draw()
    neutral = {to_rgb(c) for c in ("black", INK, MUTED, "#000000", "white")}
    for t in fig.findobj(lambda o: isinstance(o, mpl.text.Text)):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        size = t.get_fontsize()
        is_letter = len(s) == 1 and s in panel_letters and t.get_fontweight() in ("bold", 700)
        if is_letter:
            if abs(size - SIZE["panel_letter"]) > 0.05:
                problems.append(f"panel letter '{s}' is {size} pt (Nature: 8 pt bold)")
            continue
        if size < SIZE["min_print"] - 0.01 or size > SIZE["max_print"] + 0.01:
            problems.append(f"'{s[:30]}' is {size:.1f} pt (Nature: 5-7 pt)")
        rgb = to_rgb(t.get_color())
        grey = max(rgb) - min(rgb) < 0.06
        if rgb not in neutral and not grey:
            problems.append(f"'{s[:30]}' uses coloured text {t.get_color()} "
                            "(use black text + coloured keyline/box)")
    seen, uniq = set(), []
    for p in problems:
        if p not in seen:
            seen.add(p); uniq.append(p)
    print("nature_check:", "PASS" if not uniq else f"{len(uniq)} issue(s)")
    for p in uniq[:40]:
        print("  -", p)
    return uniq


def max_label_pt(n_rows: int, axes_height_mm: float) -> float:
    """Largest font (pt) that fits one label per row without overlap."""
    return axes_height_mm / n_rows * 72 / 25.4


def check_label_fit(n_rows: int, axes_height_mm: float, font_pt: float) -> None:
    """Warn if row labels will collide or fall below Nature's 5 pt minimum."""
    cap = max_label_pt(n_rows, axes_height_mm)
    if font_pt > cap:
        warnings.warn(f"{font_pt} pt labels overlap: row pitch allows ≤ {cap:.2f} pt. "
                      f"Shrink the font, enlarge the axes, or drop rows.")
    if font_pt < SIZE["min_print"]:
        warnings.warn(f"{font_pt} pt is below the 5 pt print minimum; tell the user.")


def save(fig, stem: str | Path, formats=("pdf", "svg", "png")) -> list[Path]:
    """Write every format; return the paths. Always view the PNG afterwards."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = stem.with_suffix("." + ext)
        fig.savefig(p)
        out.append(p)
    return out


def palette_card(path: str | Path) -> Path:
    """Render the palette as a labelled swatch card (for checking a print)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    apply()
    cols = RDBU8 + [MAROON, NAVY, ABSENT]
    names = ["Crimson", "Brick", "Peach", "Apricot", "Mist", "Sky", "Lake", "Deep",
             "Maroon*", "Navy*", "Absent"]
    fig = plt.figure(figsize=(180 * MM, 22 * MM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, len(cols)); ax.set_ylim(0, 1)
    for i, (c, n) in enumerate(zip(cols, names)):
        ax.add_patch(Rectangle((i + 0.06, 0.42), 0.88, 0.52, fc=c, ec="#D0D0D0", lw=0.4))
        ax.text(i + 0.5, 0.28, n, ha="center", fontsize=6)
        ax.text(i + 0.5, 0.12, to_hex(c).upper(), ha="center", fontsize=5.2, color=MUTED)
    p = Path(path)
    fig.savefig(p)
    plt.close(fig)
    return p


__all__ = [
    "CRIMSON", "BRICK", "PEACH", "APRICOT", "MIST", "SKY", "LAKE", "DEEP", "RDBU8",
    "MAROON", "NAVY", "WHITE_MID", "ABSENT", "INK", "MUTED", "RULE", "ROLES",
    "categorical", "tint", "shade", "diverging", "sequential", "apply", "figure",
    "panel_letter", "thousands", "direct_label", "max_label_pt", "check_label_fit",
    "save", "palette_card", "SIZE", "MM", "WIDTH_MM", "MAX_HEIGHT_MM", "FONT",
    "nature_check",
]
