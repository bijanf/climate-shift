"""WP6 — Holocene envelope synthesis.

This is a literature synthesis, not a re-analysis.  For each region we
analysed, we encode three binary indicators drawn from published
Holocene paleo-reconstructions:

    below_holocene_min :  modern (post-2000) regional ice area is
                          smaller than the smallest reconstructed
                          Holocene minimum.
    below_preindustrial:  modern area is smaller than the
                          pre-industrial / Little-Ice-Age maximum.
    rate_unprecedented :  the modern decadal area-loss rate exceeds
                          the maximum reconstructed Holocene rate.

Status values:  '+1' = supported by published reconstruction;
                ' 0' = uncertain / no published record;
               '-1' = explicitly refuted by published record.

References per region are stored as bibtex keys so they propagate to
the manuscript bibliography.

Output:
    glacier_outputs/paper/wp6_holocene_envelope.csv
    glacier_outputs/paper/fig_holocene_envelope.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
OUT_CSV = ROOT / "wp6_holocene_envelope.csv"
OUT_PDF = ROOT / "fig_holocene_envelope.pdf"
OUT_PNG = ROOT / "fig_holocene_envelope.png"

TIPPING = "#D55E00"
CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
NEUTRAL = "#888888"
TEXT = "#111111"
TEXT_DIM = "#444444"

# Hand-curated literature synthesis — values reflect published HEADLINE
# claims, not reconstructed quantitative envelopes.  See refs[].
REGIONS = [
    # display name             below_holo_min  below_preind  rate_unprec  refs
    ("Tropical Andes", +1, +1, +1, ["cuminsrussell2024", "solomina2016"]),
    ("European Alps", 0, +1, +1, ["solomina2015", "marzeion2014"]),
    ("Greenland Periphery", +1, +1, +1, ["briner2020"]),
    ("Arctic Canada (N+S)", +1, +1, +1, ["miller2013", "solomina2016"]),
    ("Svalbard", +1, +1, +1, ["farnsworth2022"]),
    ("Alaska", +1, +1, +1, ["wiles2008", "solomina2016"]),
    ("Southern Andes", 0, +1, +1, ["daviesglasser2012"]),
    ("Caucasus", 0, +1, +1, ["solomina2016"]),
    ("Scandinavia", -1, +1, 0, ["nesje2008"]),
    ("Iceland", 0, +1, 0, ["geirsdottir2009"]),
    ("Himalaya / HMA", 0, 0, +1, ["owen2009"]),
    ("Central Asia / Tien Shan", 0, 0, +1, ["aizen2007"]),
]

COLS = [
    ("below_holocene_min", "modern <\nHolocene min"),
    ("below_preindustrial", "modern <\npre-industrial"),
    ("rate_unprecedented", "rate\nunprecedented"),
]

# Marzeion 2020 *Nature* headline rate, quoted for the figure caption /
# inset annotation.  Units: gigatonnes / year, 2000–2019 average.
MARZEION_2020_RATE_GT_YR = 267.0  # ± 16
MARZEION_2020_ACCEL = 2.0  # 2x rate since 2000 vs 1990s


def apply_theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": TEXT,
            "axes.edgecolor": TEXT_DIM,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
        }
    )


def main() -> None:
    apply_theme()

    # ── Write synthesis CSV ───────────────────────────────────────
    rows = []
    for r in REGIONS:
        rows.append(
            {
                "region": r[0],
                "below_holocene_min": r[1],
                "below_preindustrial": r[2],
                "rate_unprecedented": r[3],
                "refs": ";".join(r[4]),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")
    print(df.to_string(index=False))

    # ── Figure: status matrix + global rate inset ─────────────────
    n_reg = len(REGIONS)
    fig = plt.figure(figsize=(8.5, 0.45 * n_reg + 1.6), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    plt.subplots_adjust(left=0.30, right=0.78, top=0.86, bottom=0.16)

    y = np.arange(n_reg)
    n_cols = len(COLS)
    x_centres = np.arange(n_cols) * 1.8

    # Three column headers — wrap text by using newline in the label
    for ci, (_, label) in enumerate(COLS):
        ax.text(
            x_centres[ci],
            n_reg + 0.0,
            label,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=TEXT,
            fontweight="bold",
        )

    # Markers per cell.  +1 = filled vermillion ●, 0 = open gray ○,
    # -1 = gray × (explicitly outside).
    for ri, region in enumerate(REGIONS):
        for ci, (col_key, _) in enumerate(COLS):
            val = region[1 + ci]
            x = x_centres[ci]
            yy = n_reg - 1 - ri  # reverse so first listed is on top
            if val == +1:
                ax.scatter(
                    x,
                    yy,
                    marker="o",
                    s=140,
                    c=TIPPING,
                    edgecolors="white",
                    linewidths=1.2,
                    zorder=3,
                )
            elif val == 0:
                ax.scatter(
                    x,
                    yy,
                    marker="o",
                    s=140,
                    facecolors="none",
                    edgecolors=NEUTRAL,
                    linewidths=1.2,
                    zorder=3,
                )
            else:  # -1
                ax.scatter(
                    x,
                    yy,
                    marker="X",
                    s=110,
                    c=NEUTRAL,
                    edgecolors="white",
                    linewidths=1.2,
                    zorder=3,
                )

    # Region labels on the left
    ax.set_yticks(np.arange(n_reg))
    ax.set_yticklabels([r[0] for r in REGIONS][::-1], fontsize=9.0)
    ax.set_ylim(-0.6, n_reg + 0.4)
    ax.set_xticks(x_centres)
    ax.set_xticklabels([""] * n_cols)
    ax.set_xlim(-0.7, x_centres[-1] + 1.5)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.tick_params(axis="x", length=0)
    for spine in ("top", "right", "bottom", "left"):
        ax.spines[spine].set_visible(False)

    # Horizontal guide lines
    for yy in range(n_reg):
        ax.plot([-0.6, x_centres[-1] + 0.6], [yy, yy], color="#EEEEEE", lw=0.3, zorder=1)

    # Annotation column on the right: top reference
    for ri, region in enumerate(REGIONS):
        yy = n_reg - 1 - ri
        first_ref = region[4][0]
        # Render as a short citation tag for the figure
        tag = (
            first_ref.replace("solomina", "Solomina ")
            .replace("cuminsrussell", "Cumins-Russell ")
            .replace("briner", "Briner ")
            .replace("miller", "Miller ")
            .replace("farnsworth", "Farnsworth ")
            .replace("wiles", "Wiles ")
            .replace("daviesglasser", "Davies & Glasser ")
            .replace("nesje", "Nesje ")
            .replace("geirsdottir", "Geirsdóttir ")
            .replace("owen", "Owen ")
            .replace("aizen", "Aizen ")
            .replace("marzeion", "Marzeion ")
        )
        tag = (
            tag.replace("2014", " 2014")
            .replace("2015", " 2015")
            .replace("2016", " 2016")
            .replace("2020", " 2020")
            .replace("2022", " 2022")
            .replace("2024", " 2024")
            .replace("2013", " 2013")
            .replace("2012", " 2012")
            .replace("2009", " 2009")
            .replace("2008", " 2008")
            .replace("2007", " 2007")
        )
        ax.text(x_centres[-1] + 0.95, yy, tag, fontsize=7.5, color=TEXT_DIM, ha="left", va="center")

    # (No in-figure annotation — the Marzeion 2020 global rate is
    # carried in the figure caption instead, per project convention.)

    # Legend explaining the three marker states
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TIPPING,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=10,
            label="supported by published reconstruction",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=NEUTRAL,
            markeredgewidth=1.2,
            markersize=10,
            label="uncertain / no published record",
        ),
        Line2D(
            [0],
            [0],
            marker="X",
            color="none",
            markerfacecolor=NEUTRAL,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=10,
            label="refuted by published record",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        frameon=False,
        ncol=3,
        fontsize=8,
        labelcolor=TEXT,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=1.8,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
