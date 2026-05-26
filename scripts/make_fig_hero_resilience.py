"""Fig 1 — regional zooms of cryospheric resilience loss.

Replaces the global Robinson hero with an 8-panel regional zoom array
plus a 9th cell carrying the shared legend.  At regional scale each
glacier marker is large enough to read, the gray non-significant dots
sit on a pale cream basemap that contrasts with the marker colour, and
no land is wasted on areas (Africa, Australia, mid-Pacific, ocean)
that hold no glaciers.

Encoding (same as before, redundant shape + colour, Wong palette):
    ▲ vermillion  τ > 0,  p < 0.05    approaching tipping
    ○ gray        p ≥ 0.05             non-significant
    ▼ sky blue    τ < 0,  p < 0.05    stable / recovering

Panels (3 × 3 grid, regions sorted classical → buffered):
    a Greenland Periphery
    b Arctic Canada (N + S)
    c Alaska
    d Iceland / Svalbard / Scandinavia
    e European Alps + Caucasus
    f Karakoram / Pamir / Tibet / Himalaya  (RGI 13/14/15)
    g Tropical Andes
    h Patagonia / Southern Andes
    i legend cell

Run:    python3 scripts/make_fig_hero_resilience.py
Output: glacier_outputs/paper/fig_hero_resilience.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_PDF = ROOT / "fig_hero_resilience.pdf"
OUT_PNG = ROOT / "fig_hero_resilience.png"

# Wong 2011 palette
TIPPING = "#D55E00"  # vermillion
STABLE = "#56B4E9"  # sky blue
AMBIG = "#666666"  # neutral dark gray (visible on cream land)
LAND = "#F2EBD7"  # pale cream — distinct from any marker colour
OCEAN = "#FFFFFF"
COAST = "#7A7A7A"
GRID = "#D8D8D8"
TEXT = "#111111"
TEXT_DIM = "#444444"

# Region bounding boxes: (label, lat_min, lat_max, lon_min, lon_max).
# Panels are paired by aspect ratio so each row of the 4×2 grid contains
# panels of similar shape — no aspect-auto distortion needed.
PANELS = [
    # Row 1 — wide Arctic peripheries
    ("Greenland Periphery", 59, 84, -56, -10),
    ("Arctic Canada (N + S)", 60, 84, -130, -55),
    # Row 2 — wide sub-Arctic
    ("Alaska", 56, 68, -163, -129),
    ("Iceland / Svalbard / Scandinavia", 58, 82, -25, 34),
    # Row 3 — mid-latitude classical vs HMA buffered
    ("European Alps", 43, 48, 5, 16),
    ("Karakoram / Pamir / Himalaya", 27, 40, 67, 100),
    # Row 4 — tall Andes
    ("Tropical Andes", -19, 3, -80, -65),
    ("Patagonia / Southern Andes", -56, -38, -78, -65),
]


def apply_theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.0,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": TEXT_DIM,
            "axes.linewidth": 0.5,
            "text.color": TEXT,
        }
    )


def classify(tau, p, p_thresh=0.05):
    if not (np.isfinite(tau) and np.isfinite(p)):
        return "ambig"
    if p < p_thresh:
        return "rising" if tau > 0 else "falling"
    return "ambig"


def draw_region_panel(ax, df_panel, lat_min, lat_max, lon_min, lon_max):
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    # Use cartopy's natural (geographic) aspect — the previous
    # set_aspect("auto") fix saved whitespace but mangled the basemap;
    # better to live with a little whitespace than distort the geography.
    ax.set_rasterization_zorder(3)
    ax.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=1)
    ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=COAST, linewidth=0.4, zorder=4)
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        edgecolor=COAST,
        linewidth=0.25,
        linestyle=(0, (3, 2)),
        zorder=4,
    )
    gl = ax.gridlines(
        linewidth=0.25,
        color=GRID,
        alpha=0.7,
        linestyle=(0, (1, 3)),
        draw_labels=True,
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.0, "color": TEXT_DIM}
    gl.ylabel_style = {"size": 6.0, "color": TEXT_DIM}

    # Markers rendered without borders.  Earlier versions used a thin
    # white edge for visual separation between adjacent markers, but in
    # dense regions the white halos accumulate where triangles overlap
    # and produce a frosted look.  Edgecolor "none" + lower alpha gives
    # better density legibility.
    for cls, marker, color, alpha, zord in [
        ("ambig", "o", AMBIG, 0.55, 5),
        ("falling", "v", STABLE, 0.85, 6),
        ("rising", "^", TIPPING, 0.85, 7),
    ]:
        sub = df_panel[df_panel["class"] == cls]
        if sub.empty:
            continue
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=sub["_size"],
            c=color,
            marker=marker,
            alpha=alpha,
            linewidths=0,
            edgecolors="none",
            transform=ccrs.PlateCarree(),
            zorder=zord,
            rasterized=True,
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor(TEXT_DIM)
        spine.set_linewidth(0.5)


def main():
    apply_theme()

    df = pd.read_csv(RES)
    df = df.dropna(subset=["lat", "lon", "ar1_kendall_tau"]).reset_index(drop=True)
    df["class"] = [classify(t, p) for t, p in zip(df.ar1_kendall_tau, df.ar1_kendall_p)]
    base_area = df["ice_area_1990"].fillna(df["rgi_area_km2"]).fillna(0.4).clip(lower=0.1)
    # Sized for a portrait full-page Nature-style hero figure: each panel
    # gets enough page real estate that markers can be ~ 5–14 pt across
    # on the printed page (i.e. visible to tired eyes).
    df["_size"] = np.clip(np.sqrt(base_area.values) * 2.6, 14.0, 150.0)

    n_total = len(df)
    n_rise = int((df["class"] == "rising").sum())
    n_amb = int((df["class"] == "ambig").sum())
    n_fall = int((df["class"] == "falling").sum())
    print(f"n total      : {n_total:,}")
    print(f"  rising AR1 : {n_rise:,} ({100 * n_rise / n_total:.1f}%)")
    print(f"  ambiguous  : {n_amb:,} ({100 * n_amb / n_total:.1f}%)")
    print(f"  falling AR1: {n_fall:,} ({100 * n_fall / n_total:.1f}%)")

    # Portrait full-page Nature Communications hero figure.
    # 4-row × 2-col layout with custom row heights so each pair of panels
    # in a row shares a similar aspect: row 1 and 2 hold wide Arctic
    # panels; row 3 holds the narrow Alps next to wide HMA (Alps cell is
    # given a much smaller width via the per-row sub-gridspec); row 4
    # holds the tall Andes panels in tall cells.
    fig = plt.figure(figsize=(7.5, 9.6), dpi=200)
    outer = fig.add_gridspec(
        4,
        1,
        height_ratios=[1.0, 1.0, 1.0, 1.7],
        hspace=0.30,
        left=0.06,
        right=0.985,
        top=0.985,
        bottom=0.110,
    )
    # Row sub-gridspecs (so each row can choose its own col widths)
    row1 = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.18)
    row2 = outer[1].subgridspec(1, 2, width_ratios=[1.4, 1.4], wspace=0.18)
    row3 = outer[2].subgridspec(1, 2, width_ratios=[0.55, 1.7], wspace=0.18)
    row4 = outer[3].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.20)
    row_slots = [
        row1[0, 0],
        row1[0, 1],
        row2[0, 0],
        row2[0, 1],
        row3[0, 0],
        row3[0, 1],
        row4[0, 0],
        row4[0, 1],
    ]

    panel_letters = ["a", "b", "c", "d", "e", "f", "g", "h"]
    for i, (label, lat_min, lat_max, lon_min, lon_max) in enumerate(PANELS):
        ax = fig.add_subplot(row_slots[i], projection=ccrs.PlateCarree())
        sub = df[
            (df.lat >= lat_min) & (df.lat <= lat_max) & (df.lon >= lon_min) & (df.lon <= lon_max)
        ]
        n_panel = len(sub)
        print(f"  {panel_letters[i]} {label:<40s}  n={n_panel:,}")
        draw_region_panel(ax, sub, lat_min, lat_max, lon_min, lon_max)
        ax.text(
            -0.02,
            1.04,
            panel_letters[i],
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold",
            ha="left",
            va="bottom",
            color=TEXT,
        )

    # ── Shared legend strip across the bottom of the figure ──────
    cat_handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=TIPPING,
            markeredgecolor="none",
            markersize=12,
            label="rising AR1  (approaching tipping)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=AMBIG,
            markeredgecolor="none",
            markersize=12,
            label="non-significant",
        ),
        Line2D(
            [0],
            [0],
            marker="v",
            color="none",
            markerfacecolor=STABLE,
            markeredgecolor="none",
            markersize=12,
            label="falling AR1  (stable / recovering)",
        ),
    ]
    # Two-row legend strip — categorical row spans full width, size row
    # sits above it.  Previous single-row layout overlapped the two
    # legends because the categorical labels are long.
    leg_cat = fig.legend(
        handles=cat_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        frameon=False,
        ncol=3,
        fontsize=8.5,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=2.6,
        labelcolor=TEXT,
    )

    # Size legend on its own row, just above the categorical strip
    size_refs = [(0.1, "0.1 km²"), (10, "10 km²"), (1000, "1000 km²")]
    size_handles = []
    for area_km2, lbl in size_refs:
        s = float(np.clip(np.sqrt(area_km2) * 2.6, 14.0, 150.0))
        size_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#7A7A7A",
                markeredgecolor="none",
                markersize=np.sqrt(s) * 1.6,
                label=lbl,
            )
        )
    fig.legend(
        handles=size_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.040),
        frameon=False,
        ncol=3,
        fontsize=8,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=2.0,
        labelcolor=TEXT_DIM,
        title="ice area (1990)",
        title_fontsize=8.5,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
