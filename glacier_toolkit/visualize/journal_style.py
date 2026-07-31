"""Shared figure style for the Science Advances submission.

Every figure script imports from here so journal parameters live in one
place.  AAAS/Science Advances spec (re-verify against the journal's author
page at submission): vector PDF, RGB, Helvetica/Arial, 5-8 pt text, panel
labels as UPPERCASE bold letters, column widths 5.7 / 12.1 / 18.4 cm.

Categorical colors are the Wong (2011, Nature Methods) colorblind-safe
palette, ordered so every adjacent pair passes CVD separation (validated
with the dataviz palette checker); identity is never carried by color
alone — figures direct-label their series.
"""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt

# ── Column widths (AAAS: 1-col 5.7 cm, 2-col 12.1 cm, full 18.4 cm) ────────
CM_PER_IN = 2.54
SINGLE_WIDTH_IN = 5.7 / CM_PER_IN  # 2.24"
MID_WIDTH_IN = 12.1 / CM_PER_IN  # 4.76"
FULL_WIDTH_IN = 18.4 / CM_PER_IN  # 7.24"

# ── Wong colorblind-safe palette, CVD-validated assignment order ───────────
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
SKY = "#56B4E9"
VERMILLION = "#D55E00"
PINK = "#CC79A7"
WONG = [BLUE, ORANGE, GREEN, SKY, VERMILLION, PINK]

# Neutral marks: null distributions, reference bars, de-emphasised series.
GRAY_FILL = "#bdbdbd"
GRAY_EDGE = "#525252"
GRAY_LINE = "#969696"

# Magnitude (sequential) and polarity (diverging) colormaps — both CVD-safe.
SEQUENTIAL_CMAP = "cividis"
DIVERGING_CMAP = "RdBu_r"

PANEL_LABEL_SIZE = 8


def apply_style() -> None:
    """Set the journal rcParams.  Call before creating any figure."""
    matplotlib.use("pdf")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            # Helvetica and Arial are not installed on the build machine, so
            # matplotlib silently fell through to DejaVu Sans -- which is not
            # the journal's face and is metrically unrelated to it. Nimbus Sans
            # and Liberation Sans are metric-compatible clones of Helvetica and
            # Arial respectively and are both present; they are listed ahead of
            # DejaVu so the fallback is a correct substitution rather than an
            # arbitrary one. Verify the embedded face with `pdffonts` after
            # regenerating any figure.
            # Liberation Sans is listed ahead of Nimbus Sans deliberately.
            # Both are metric-compatible, but Nimbus Sans is an OTF/CFF face,
            # and with pdf.fonttype 42 matplotlib embeds it in a /FontFile2
            # stream declared CIDFontType2 -- a type/stream mismatch that
            # poppler warns about and a journal preflight may reject.
            # Liberation Sans is TrueType and embeds cleanly.
            "font.sans-serif": [
                "Helvetica",
                "Arial",
                "Liberation Sans",
                "Nimbus Sans",
                "DejaVu Sans",
            ],
            # Without this, every $...$ label silently re-embeds DejaVu from
            # matplotlib's default mathtext set, whatever font.sans-serif says.
            # That is why every figure in the previous submission carried
            # DejaVu despite the family being set correctly.
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "legend.frameon": False,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.format": "pdf",
            "pdf.fonttype": 42,  # TrueType: text stays editable vector
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, *, x: float = -0.15, y: float = 1.02) -> None:
    """UPPERCASE bold panel letter (AAAS style), outside the axes frame."""
    ax.text(
        x,
        y,
        letter.upper(),
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def savefig(fig: plt.Figure, path: str) -> None:
    """Vector-PDF save with tight bounding box."""
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
