"""Big regional zoom maps for the remaining RGI regions.

Six-panel composite covering the regions not shown in Fig 2 (which is
Alps + HMA): Alaska, Greenland Periphery, Arctic Canada, Iceland +
Svalbard, Patagonia, and the Tropical Andes. Same units, palette, and
shaded-relief base as Fig 2 so the figures read as a single story.

Run:   python3 scripts/make_fig_zooms_regional.py
Output:
    glacier_outputs/paper/fig_zooms_regional.pdf
    glacier_outputs/paper/fig_zooms_regional.png
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.io.img_tiles import GoogleTiles
from matplotlib.gridspec import GridSpec

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")

BG = "#FFFFFF"
LAND = "#EEEEEE"
OCEAN = "#FFFFFF"
COASTLINE = "#9CA3AF"
GRID_DARK = "#D1D5DB"
TEXT = "#111827"
TEXT_MUTED = "#374151"

RETREAT_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "glacier_retreat",
    [
        "#A6D8F0",
        "#FFE08A",
        "#F4A261",
        "#E76F51",
        "#9D0208",
    ],
    N=256,
)


class ArcGISReliefTiles(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}"
        )


class ArcGISTopoTiles(GoogleTiles):
    def _image_url(self, tile):
        x, y, z = tile
        return (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Terrain_Base/MapServer/tile/{z}/{y}/{x}"
        )


# (label, lon_min, lon_max, lat_min, lat_max, tile-zoom, marker scale, clip)
REGIONS = [
    ("Alaska",                  -163, -130,  56,  68,  4, 2.6, (5, 38)),
    ("Greenland Periphery",      -56,  -10,  59,  84,  4, 2.2, (4, 30)),
    ("Arctic Canada (N + S)",    -98,  -55,  60,  84,  4, 2.4, (4, 32)),
    ("Iceland + Svalbard",       -27,   34,  62,  82,  4, 2.8, (5, 40)),
    ("Patagonia / S. Andes",     -78,  -65, -56, -38,  5, 3.0, (5, 50)),
    ("Tropical Andes",           -80,  -65, -19,   1,  5, 3.2, (5, 50)),
]


def apply_theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.5,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_MUTED,
            "axes.linewidth": 0.5,
        }
    )


def load_glaciers() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "global_results_combined.csv")
    df = df.dropna(subset=["lat", "lon", "ice_area_1990"])
    base = df["ice_area_1990"].clip(lower=0.01)
    direct = 1.0 - df["ice_area_2024"] / base
    fallback = (-df["retreat_rate_km2_per_year"] * 34) / base
    df["cumulative_frac_loss"] = direct.where(
        df["ice_area_2024"].notna(), fallback
    ).clip(lower=-0.10, upper=1.20)
    return df


def panel(fig, gs_slot, df, region_def, panel_letter, norm, cmap):
    label, lon_min, lon_max, lat_min, lat_max, zoom, size_scale, size_clip = region_def
    ax = fig.add_subplot(gs_slot, projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.set_rasterization_zorder(3)

    try:
        relief = ArcGISReliefTiles(desired_tile_form="RGB", cache=True)
        ax.add_image(relief, zoom, regrid_shape=1600, interpolation="bilinear")
        topo = ArcGISTopoTiles(desired_tile_form="RGBA", cache=True)
        ax.add_image(topo, zoom, regrid_shape=1600, alpha=0.40,
                     interpolation="bilinear")
    except Exception as exc:
        print(f"    {label}: relief tiles unavailable ({exc}); flat fill")
        ax.add_feature(cfeature.OCEAN, facecolor=OCEAN, edgecolor="none", zorder=0)
        ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)

    ax.add_feature(
        cfeature.COASTLINE.with_scale("50m"),
        linewidth=0.45,
        edgecolor="#3F4654",
        zorder=2,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        linewidth=0.3,
        edgecolor="#5F6671",
        linestyle=(0, (3, 2)),
        zorder=2,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_MUTED)
        spine.set_linewidth(0.5)

    sub = df[
        (df["lon"] >= lon_min)
        & (df["lon"] <= lon_max)
        & (df["lat"] >= lat_min)
        & (df["lat"] <= lat_max)
    ].sort_values("cumulative_frac_loss", ascending=True)

    area = sub["db_area_km2"].fillna(0.5).clip(lower=0.1).values
    sizes = np.clip(np.sqrt(area) * size_scale, size_clip[0], size_clip[1])

    sc = ax.scatter(
        sub["lon"].values,
        sub["lat"].values,
        c=sub["cumulative_frac_loss"].values,
        cmap=cmap,
        norm=norm,
        s=sizes,
        alpha=0.92,
        edgecolors="none",
        transform=ccrs.PlateCarree(),
        zorder=5,
        rasterized=True,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.25,
        color=GRID_DARK,
        alpha=0.55,
        linestyle=(0, (1, 2)),
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 6.5, "color": TEXT_MUTED}
    gl.ylabel_style = {"size": 6.5, "color": TEXT_MUTED}

    ax.text(
        -0.02,
        1.03,
        panel_letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="bottom",
    )
    ax.text(
        0.01,
        0.97,
        f"{label}\nn = {len(sub):,}",
        transform=ax.transAxes,
        fontsize=7.5,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRID_DARK, lw=0.4, alpha=0.92),
        zorder=10,
    )
    return ax, sc


def main():
    apply_theme()
    df = load_glaciers()
    norm = mcolors.Normalize(vmin=0.0, vmax=0.50, clip=False)

    fig = plt.figure(figsize=(8.6, 11.5), dpi=150)
    gs = GridSpec(
        3,
        2,
        figure=fig,
        hspace=0.30,
        wspace=0.18,
        left=0.06,
        right=0.95,
        top=0.965,
        bottom=0.075,
    )

    letters = ["a", "b", "c", "d", "e", "f"]
    last_sc = None
    for i, region in enumerate(REGIONS):
        row, col = i // 2, i % 2
        _, sc = panel(fig, gs[row, col], df, region, letters[i], norm, RETREAT_CMAP)
        last_sc = sc

    # Shared horizontal colorbar at the bottom
    cb_ax = fig.add_axes([0.20, 0.030, 0.62, 0.013])
    cb = fig.colorbar(last_sc, cax=cb_ax, orientation="horizontal", extend="max")
    cb.outline.set_edgecolor(GRID_DARK)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=7.5, colors=TEXT_MUTED, length=2)
    ticks = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t*100:.0f}%" for t in ticks])
    cb.set_label(
        "Cumulative 1990–2024 area loss (% of 1990 area; arrow indicates > 50%)",
        fontsize=8,
        color=TEXT_MUTED,
        labelpad=4,
    )

    out_pdf = ROOT / "fig_zooms_regional.pdf"
    out_png = ROOT / "fig_zooms_regional.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor=BG)
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor=BG)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
