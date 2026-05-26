"""Two-panel figure: Holocene departure of mountain glaciers.

Panel A — Robinson world map. One marker per RGI mountain-glacier region
at its centroid. Status (Exit / Counter-example / Partial / Uncertain)
encoded by colour and (for Exit) marker area scales as sqrt(total mass,
Gt) so Alaska reads largest and the Tropical Andes smallest.

Panel B — three-criterion dot plot, mirroring the wp6 envelope table but
re-grouped by status. Filled vermillion circle = yes, open circle =
uncertain, cross = explicitly refuted.

No in-figure titles, source citations, or status-group labels — they
belong in the LaTeX caption, which this script prints to stdout on a
clean run.

Sibling of wp6_holocene_envelope.py; does not modify it.
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("pdf")

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
WP25_CSV = ROOT / "wp25_per_region_mass_loss.csv"
OUT_PDF = ROOT / "fig_holocene_departure.pdf"

VERMILLION = "#d62728"
EXIT_BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
LIGHT_BLUE = "#aec7e8"
LIGHT_GREY = "#d3d3d3"
LAND = "#EEEEEE"
OCEAN = "#FFFFFF"
COASTLINE = "#9CA3AF"
GRID_DARK = "#6B7280"

# (region, lat, lon, A, B, C, status) — order is display order in panel B
# A/B/C values: "yes" | "uncertain" | "refuted"
REGIONS = [
    ("Greenland Periphery", 72.0, -40.0, "yes", "yes", "yes", "Exit"),
    ("Arctic Canada North", 80.0, -90.0, "yes", "yes", "yes", "Exit"),
    ("Arctic Canada South", 70.0, -90.0, "yes", "yes", "yes", "Exit"),
    ("Alaska", 63.0, -150.0, "yes", "yes", "yes", "Exit"),
    ("Svalbard", 78.0, 15.0, "yes", "yes", "yes", "Exit"),
    ("Tropical Andes", -10.0, -75.0, "yes", "yes", "yes", "Exit"),
    ("Scandinavia", 65.0, 15.0, "refuted", "yes", "yes", "Counter-example"),
    ("European Alps", 46.0, 8.0, "uncertain", "yes", "yes", "Partial"),
    ("Caucasus", 43.0, 42.0, "uncertain", "yes", "yes", "Partial"),
    ("Southern Andes", -40.0, -70.0, "uncertain", "yes", "yes", "Partial"),
    ("Central Asia", 40.0, 75.0, "uncertain", "uncertain", "yes", "Uncertain"),
    ("High Mountain Asia", 30.0, 85.0, "uncertain", "uncertain", "yes", "Uncertain"),
]

# Map display name → wp25 region name (None = not in wp25)
WP25_NAME = {
    "Greenland Periphery": "Greenland Periphery",
    "Arctic Canada North": "Arctic Canada North",
    "Arctic Canada South": "Arctic Canada South",
    "Alaska": "Alaska",
    "Svalbard": "Svalbard",
    "Tropical Andes": "Low Latitudes",
    "Scandinavia": "Scandinavia",
    "European Alps": "Central Europe",
    "Caucasus": "Caucasus and Middle East",
    "Southern Andes": "Southern Andes",
    "Central Asia": "Central Asia",
    "High Mountain Asia": None,
}


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.format": "pdf",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_mass_lookup() -> dict[str, float]:
    """Return display-name → total_mass_loss_gt from wp25 CSV (proxy for
    region mass scale). Missing regions absent from the dict."""
    df = pd.read_csv(WP25_CSV)
    by_wp25 = dict(zip(df["glacier_region"], df["total_mass_loss_gt"]))
    out: dict[str, float] = {}
    for display, wp25 in WP25_NAME.items():
        if wp25 is not None and wp25 in by_wp25:
            out[display] = float(by_wp25[wp25])
    return out


def draw_panel_a(ax, mass_gt: dict[str, float]) -> None:
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        linewidth=0.4,
        edgecolor=COASTLINE,
        zorder=2,
    )
    ax.spines["geo"].set_edgecolor(GRID_DARK)
    ax.spines["geo"].set_linewidth(0.5)

    for name, lat, lon, _a, _b, _c, status in REGIONS:
        if status == "Exit":
            gt = mass_gt.get(name, 100.0)
            # Smaller baseline + gentler scaling so the Arctic cluster
            # (Greenland / Arctic Canada N+S / Svalbard) stays legible.
            size = 25.0 + 6.5 * sqrt(gt)
            ax.scatter(
                lon,
                lat,
                s=size,
                c=EXIT_BLUE,
                marker="o",
                edgecolors="white",
                linewidths=0.45,
                alpha=0.92,
                zorder=4,
                transform=ccrs.PlateCarree(),
            )
        elif status == "Counter-example":
            ax.scatter(
                lon,
                lat,
                s=70,
                c=ORANGE,
                marker="D",
                edgecolors="white",
                linewidths=0.6,
                zorder=5,
                transform=ccrs.PlateCarree(),
            )
        elif status == "Partial":
            ax.scatter(
                lon,
                lat,
                s=55,
                c=LIGHT_BLUE,
                marker="o",
                edgecolors="white",
                linewidths=0.4,
                zorder=4,
                transform=ccrs.PlateCarree(),
            )
        else:  # Uncertain
            ax.scatter(
                lon,
                lat,
                s=55,
                c=LIGHT_GREY,
                marker="o",
                edgecolors="#888888",
                linewidths=0.5,
                zorder=4,
                transform=ccrs.PlateCarree(),
            )

    # Status legend (categorical). Short labels; full descriptions are
    # carried in the LaTeX caption. Each legend marker uses
    # markersize=sqrt(scatter_s) so it exactly matches the map marker
    # for that category (the Exit entry shows the smallest Exit size;
    # the 37 Gt / 1345 Gt entries below span the actual size range).
    status_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=EXIT_BLUE,
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=sqrt(25.0 + 6.5 * sqrt(37.0)),
            label="Exit",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=ORANGE,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=sqrt(70.0),
            label="Counter-example",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=LIGHT_BLUE,
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=sqrt(55.0),
            label="Partial",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=LIGHT_GREY,
            markeredgecolor="#888888",
            markeredgewidth=0.5,
            markersize=sqrt(55.0),
            label="Uncertain",
        ),
    ]
    # Size-key entries appended to the same legend (Exit markers only —
    # area ∝ sqrt(mass)). Two reference dots: smallest (Tropical Andes,
    # 37 Gt) and largest (Alaska, 1345 Gt). scatter(s) is area in pt²;
    # Line2D(markersize) is linear size in pt — so markersize=sqrt(s)
    # gives an exact size match between map markers and legend dots.
    small_size = 25.0 + 6.5 * sqrt(37.0)  # ≈ 64.5 pt²  → 8.0 pt
    large_size = 25.0 + 6.5 * sqrt(1345.0)  # ≈ 263.4 pt² → 16.2 pt
    size_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=EXIT_BLUE,
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=sqrt(small_size),
            label="37 Gt",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=EXIT_BLUE,
            markeredgecolor="white",
            markeredgewidth=0.45,
            markersize=sqrt(large_size),
            label="1345 Gt",
        ),
    ]

    # Two stacked legends below the map: 4-entry categorical strip on
    # top, 2-entry size-key strip below it with wider handle slots so
    # the 16 pt "1345 Gt" marker doesn't crash into the label.
    leg1 = ax.legend(
        handles=status_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=6,
        handlelength=1.0,
        handletextpad=0.4,
        labelspacing=0.3,
        columnspacing=1.6,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=size_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=False,
        fontsize=6,
        handlelength=3.0,
        handletextpad=0.6,
        labelspacing=0.3,
        columnspacing=2.0,
    )

    ax.text(
        0.0,
        1.0,
        "a",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        fontweight="bold",
    )


def draw_panel_b(ax) -> None:
    cols = [
        ("A", "Area\n< Holocene min"),
        ("B", "Area\n< LIA max"),
        ("C", "Rate\n> Holocene max"),
    ]
    n_reg = len(REGIONS)
    # Top-to-bottom display: REGIONS[0] at top, REGIONS[-1] at bottom.
    # We use y = n_reg - 1 - row_index so row 0 sits at y = n_reg - 1.
    y_positions = [n_reg - 1 - i for i in range(n_reg)]

    # Background bands per status group
    status_colour = {
        "Exit": EXIT_BLUE,
        "Counter-example": ORANGE,
        "Partial": LIGHT_BLUE,
        "Uncertain": LIGHT_GREY,
    }
    # find contiguous y-ranges per status
    seen = []
    for i, row in enumerate(REGIONS):
        status = row[6]
        seen.append((y_positions[i], status))
    # group by status (REGIONS already ordered by status)
    bands = []
    cur_status = seen[0][1]
    y_hi = seen[0][0]
    y_lo = seen[0][0]
    for y, status in seen[1:]:
        if status == cur_status:
            y_lo = y
        else:
            bands.append((cur_status, y_lo - 0.5, y_hi + 0.5))
            cur_status = status
            y_hi = y
            y_lo = y
    bands.append((cur_status, y_lo - 0.5, y_hi + 0.5))

    for status, ymin, ymax in bands:
        ax.axhspan(ymin, ymax, facecolor=status_colour[status], alpha=0.13, zorder=0)

    # Thin separator lines between status groups
    for status, ymin, ymax in bands[:-1]:
        ax.axhline(ymin, color="#bbbbbb", lw=0.3, zorder=1)

    x_centres = [0.0, 1.0, 2.0]
    for i, row in enumerate(REGIONS):
        name = row[0]
        values = row[3:6]
        y = y_positions[i]
        for ci, val in enumerate(values):
            x = x_centres[ci]
            if val == "yes":
                ax.scatter(x, y, marker="o", s=80, c=VERMILLION, edgecolors="none", zorder=3)
            elif val == "uncertain":
                ax.scatter(
                    x,
                    y,
                    marker="o",
                    s=80,
                    facecolors="white",
                    edgecolors=VERMILLION,
                    linewidths=1.0,
                    zorder=3,
                )
            else:  # refuted
                ax.scatter(x, y, marker="x", s=80, c=VERMILLION, linewidths=1.4, zorder=3)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in REGIONS])
    ax.set_ylim(-0.7, n_reg - 0.3)
    ax.set_xticks(x_centres)
    ax.set_xticklabels([label for _, label in cols], rotation=0)
    ax.set_xlim(-0.6, 2.6)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.tick_params(axis="x", length=0, pad=4)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.4)
    ax.spines["bottom"].set_color(GRID_DARK)

    # Panel-B marker legend
    handles_b = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=VERMILLION,
            markeredgecolor="none",
            markersize=7,
            label="yes",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor=VERMILLION,
            markeredgewidth=1.0,
            markersize=7,
            label="uncertain",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            color="none",
            markerfacecolor=VERMILLION,
            markeredgecolor=VERMILLION,
            markeredgewidth=1.4,
            markersize=7,
            label="refuted",
        ),
    ]
    ax.legend(
        handles=handles_b,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.04),
        ncol=3,
        frameon=False,
        fontsize=6,
        handlelength=1.0,
        handletextpad=0.3,
        columnspacing=1.6,
    )

    # Use figure-relative coordinates so the panel letter is guaranteed
    # to land inside the visible canvas regardless of axes-coord wspace.
    fig = ax.figure
    pos = ax.get_position()
    fig.text(
        pos.x0 - 0.02,
        pos.y1 + 0.005,
        "b",
        ha="left",
        va="bottom",
        fontsize=8,
        fontweight="bold",
    )


def latex_caption() -> str:
    return (
        r"\textbf{Holocene departure of mountain-glacier regions.} "
        r"\textbf{(a)} Robinson world map: six regions (Greenland Periphery, "
        r"Arctic Canada North, Arctic Canada South, Alaska, Svalbard, "
        r"Tropical Andes) satisfy all three Holocene-departure criteria "
        r"(dark blue, area $\propto$ \,$\sqrt{\text{total ice mass}}$). "
        r"Scandinavia is a counter-example (orange diamond): the smallest "
        r"early-Holocene ice extent in published reconstructions was smaller "
        r"than today \citep{nesje2008}. European Alps, Caucasus and Southern "
        r"Andes are partial (light blue, criterion A uncertain). Central "
        r"Asia and High Mountain Asia (light grey) are sparsely "
        r"reconstructed. \textbf{(b)} Per-region status on the three "
        r"criteria: \textit{A}, modern ice area smaller than the smallest "
        r"reconstructed Holocene minimum; \textit{B}, modern area smaller "
        r"than the pre-industrial / Little-Ice-Age maximum; \textit{C}, "
        r"modern decadal area-loss rate exceeds any reconstructed Holocene "
        r"rate. Filled vermillion circle = yes; open circle = uncertain / "
        r"no published record; cross = explicitly refuted. Sources: "
        r"\citet{briner2020,miller2013,farnsworth2022,wiles2008,"
        r"cuminsrussell2024,solomina2016}."
    )


def main() -> None:
    apply_theme()
    mass_gt = load_mass_lookup()

    fig = plt.figure(figsize=(7.09, 5.1))
    gs = fig.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.45, 1.0],
        left=0.02,
        right=0.985,
        top=0.95,
        bottom=0.20,
        wspace=0.30,
    )
    ax_map = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_dots = fig.add_subplot(gs[0, 1])

    draw_panel_a(ax_map, mass_gt)
    draw_panel_b(ax_dots)

    fig.savefig(OUT_PDF)
    print(f"saved {OUT_PDF}")
    print()
    print("---- LaTeX caption (paste verbatim) ----")
    print(latex_caption())


if __name__ == "__main__":
    main()
