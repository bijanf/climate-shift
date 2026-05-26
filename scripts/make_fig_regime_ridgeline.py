"""Fig 3 — Pettitt regime-shift year per region as a horizontal violin plot.

Earlier iterations used a ridgeline plot, which is visually striking
but leaves the y-axis interpretation ambiguous: the y-axis is
categorical (region name) yet the ridge *height* encodes density,
mixing two units into one axis.  The violin form below removes that
ambiguity: every region occupies a fixed-width band on the y-axis, and
within that band the violin width encodes the (normalised) density of
regime-shift years — a standard, unambiguous chart type.

Encoding
--------
    x-axis : Pettitt regime-shift year (1990–2022)
    y-axis : region (categorical), one band per region
    violin : symmetric kernel density of the per-glacier shift year
    line   : regional median
    colour : Wong blue (classical-dynamics) / orange (buffered)

Run:    python3 scripts/make_fig_regime_ridgeline.py
Output: glacier_outputs/paper/fig_regime_ridgeline.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_PDF = ROOT / "fig_regime_ridgeline.pdf"
OUT_PNG = ROOT / "fig_regime_ridgeline.png"

# Wong palette
CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TEXT = "#111111"
TEXT_DIM = "#444444"
GRID = "#DDDDDD"

REGION_DISPLAY = {
    "Greenland Periphery": ("Greenland Periph.", "classical"),
    "Arctic Canada South": ("Arctic Canada S", "classical"),
    "Arctic Canada North": ("Arctic Canada N", "classical"),
    "Southern Andes": ("Southern Andes", "classical"),
    "Central Europe": ("European Alps", "classical"),
    "Alaska": ("Alaska", "classical"),
    "Svalbard": ("Svalbard", "classical"),
    "Central Asia": ("Central Asia", "buffered"),
    "Low Latitudes": ("Tropical Andes", "buffered"),
    "Scandinavia": ("Scandinavia", "buffered"),
    "Caucasus and Middle East": ("Caucasus", "buffered"),
    "South Asia East": ("Himalaya", "buffered"),
}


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
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_DIM,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
            "xtick.major.size": 2.5,
            "ytick.major.size": 0,
        }
    )


def main():
    apply_theme()

    df = pd.read_csv(RES)
    df = df[(df.regime_shift_year > 1985) & (df.regime_shift_p < 0.10)]
    df = df[df.glacier_region.isin(REGION_DISPLAY)]

    regions = []
    for r, (name, regime) in REGION_DISPLAY.items():
        years = df[df.glacier_region == r].regime_shift_year.values
        if len(years) < 30:
            continue
        regions.append(
            dict(
                key=r,
                name=name,
                regime=regime,
                n=len(years),
                years=years,
                median=float(np.median(years)),
            )
        )
    # Earliest median at the bottom, latest at the top
    regions.sort(key=lambda x: x["median"])
    n = len(regions)

    fig = plt.figure(figsize=(9.0, 0.55 * n + 1.4), dpi=160)
    ax = fig.add_subplot(1, 1, 1)

    # Coordinated 2001-2003 cliff shading
    ax.axvspan(2001, 2003, color="#888", alpha=0.10, zorder=0)

    grid_x = np.linspace(1990, 2022, 600)
    half_width = 0.42  # half-height of each violin band on y
    for i, reg in enumerate(regions):
        y0 = i
        kde = stats.gaussian_kde(reg["years"], bw_method=0.30)
        density = kde(grid_x)
        density = density / density.max() * half_width
        c = CLASSICAL if reg["regime"] == "classical" else BUFFERED
        # Symmetric violin around the region's y-baseline
        ax.fill_between(
            grid_x, y0 - density, y0 + density, facecolor=c, alpha=0.55, edgecolor="none", zorder=3
        )
        ax.plot(
            grid_x,
            y0 - density,
            color=c,
            lw=0.8,
            linestyle="-" if reg["regime"] == "classical" else (0, (5, 2)),
            zorder=4,
        )
        ax.plot(
            grid_x,
            y0 + density,
            color=c,
            lw=0.8,
            linestyle="-" if reg["regime"] == "classical" else (0, (5, 2)),
            zorder=4,
        )
        # Region baseline (faint)
        ax.plot([1990, 2022], [y0, y0], color="#EEEEEE", lw=0.4, zorder=2)
        # Median marker — short vertical bar at the median year
        ax.plot(
            [reg["median"], reg["median"]],
            [y0 - half_width * 0.92, y0 + half_width * 0.92],
            color=c,
            lw=1.6,
            zorder=8,
            solid_capstyle="butt",
        )

    # ── Axes ──────────────────────────────────────────────────────
    ax.set_yticks(list(range(n)))
    ax.set_yticklabels(
        [f"{r['name']}   ({r['n']:,})" for r in regions],
        fontsize=9,
    )
    ax.set_ylim(-0.6, n - 1 + 0.6)
    ax.set_xlim(1990, 2022)
    ax.set_xlabel("Pettitt regime-shift year", fontsize=10)
    ax.set_ylabel("region   (n glaciers with significant shift)", fontsize=10)
    ax.tick_params(axis="y", pad=4)

    # ── Legend strip above the axes ───────────────────────────────
    legend_handles = [
        Patch(
            facecolor=CLASSICAL, edgecolor=CLASSICAL, alpha=0.55, label="classical-dynamics region"
        ),
        Patch(
            facecolor=BUFFERED, edgecolor=BUFFERED, alpha=0.55, label="dynamically-buffered region"
        ),
        Line2D(
            [0],
            [0],
            marker="|",
            color="#444",
            markersize=14,
            lw=0,
            markeredgewidth=1.7,
            label="regional median",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.005),
        frameon=False,
        fontsize=8.5,
        ncol=3,
        handlelength=1.6,
        handletextpad=0.6,
        columnspacing=2.0,
    )

    plt.subplots_adjust(left=0.18, right=0.985, top=0.93, bottom=0.10)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
