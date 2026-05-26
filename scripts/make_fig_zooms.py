"""Big regional zoom maps over the Alps and High Mountain Asia / Tibet.

Two-panel composite for the Nature Communications manuscript: a small
square zoom over the European Alps (region 11; sign-flipped coupling
$\\rho = +0.11$) and a wide zoom over the Pamir / Karakoram / Tibetan
Plateau / Himalaya complex (regions 13, 14, 15; the strongest classical
SAF signal in the dataset). Each marker is one glacier, coloured by the
cumulative 1990 → 2024 area loss so the units match Fig.~1a and
Fig.~3.

Run:   python3 scripts/make_fig_zooms.py
Output:
    glacier_outputs/paper/fig_zooms_alps_tibet.pdf
    glacier_outputs/paper/fig_zooms_alps_tibet.png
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


class ArcGISReliefTiles(GoogleTiles):
    """ArcGIS Online World Shaded Relief tiles — free, no API key."""

    def _image_url(self, tile):
        x, y, z = tile
        return (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Shaded_Relief/MapServer/tile/{z}/{y}/{x}"
        )


class ArcGISTopoTiles(GoogleTiles):
    """ArcGIS Online World Terrain Base — adds soft hypsometric tints."""

    def _image_url(self, tile):
        x, y, z = tile
        return (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            f"World_Terrain_Base/MapServer/tile/{z}/{y}/{x}"
        )

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")

# Matches make_fig_hero palette so the two figures are visually consistent
BG = "#FFFFFF"
LAND = "#EEEEEE"
OCEAN = "#FFFFFF"
COASTLINE = "#9CA3AF"
BORDER = "#B6BBC4"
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

# (label, lon_min, lon_max, lat_min, lat_max)
ALPS = ("European Alps", 5.0, 15.0, 43.6, 47.6)
HMA = ("High Mountain Asia (Pamir, Karakoram, Tibet, Himalaya)",
       65.0, 105.0, 26.0, 44.0)


def apply_theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 9,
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


def panel(fig, gs_slot, df, region_def, panel_letter, norm, cmap,
          size_scale, size_clip, zoom):
    label, lon_min, lon_max, lat_min, lat_max = region_def
    ax = fig.add_subplot(gs_slot, projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.set_rasterization_zorder(3)

    # ── Shaded-relief topo background ──
    # ArcGIS World Shaded Relief gives subtle grayscale hillshade; lay a thin
    # World Terrain Base on top at low alpha for a faint hypsometric tint.
    # If the tile fetch fails (no internet, server hiccup), fall back to a
    # plain land/ocean fill so the figure still renders.
    try:
        relief = ArcGISReliefTiles(desired_tile_form="RGB", cache=True)
        ax.add_image(relief, zoom, regrid_shape=2400, interpolation="bilinear")
        topo = ArcGISTopoTiles(desired_tile_form="RGBA", cache=True)
        ax.add_image(topo, zoom, regrid_shape=2400, alpha=0.40,
                     interpolation="bilinear")
    except Exception as exc:
        print(f"    relief tiles unavailable ({exc}); using flat land fill")
        ax.add_feature(cfeature.LAND, facecolor=LAND, edgecolor="none", zorder=1)

    # Mask out water bodies (ocean + inland lakes + rivers) with a flat
    # white fill so only land topography is visible.
    ax.add_feature(cfeature.OCEAN, facecolor=BG, edgecolor="none", zorder=2)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=BG,
                   edgecolor="none", zorder=2)
    ax.add_feature(cfeature.RIVERS.with_scale("50m"), edgecolor="none",
                   facecolor="none", zorder=2)

    # Coastlines + country borders overlaid on the relief
    ax.add_feature(
        cfeature.COASTLINE.with_scale("50m"),
        linewidth=0.5,
        edgecolor="#3F4654",
        zorder=3,
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("50m"),
        linewidth=0.4,
        edgecolor="#5F6671",
        linestyle=(0, (3, 2)),
        zorder=3,
    )
    for spine in ax.spines.values():
        spine.set_edgecolor(TEXT_MUTED)
        spine.set_linewidth(0.6)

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

    # Gridlines (lat/lon every 5°)
    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.3,
        color=GRID_DARK,
        alpha=0.6,
        linestyle=(0, (1, 2)),
        x_inline=False,
        y_inline=False,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 7.0, "color": TEXT_MUTED}
    gl.ylabel_style = {"size": 7.0, "color": TEXT_MUTED}

    # No in-figure label box — region name and n move to the caption.
    return ax, sc


def main():
    apply_theme()
    df = load_glaciers()

    # Same color norm as Fig 1a so the two figures speak the same units
    norm = mcolors.Normalize(vmin=0.0, vmax=0.50, clip=False)

    fig = plt.figure(figsize=(9.0, 5.0), dpi=150)
    # Single big HMA panel.  Alps zoom removed at the user's request.
    gs = GridSpec(
        1,
        1,
        figure=fig,
        left=0.055,
        right=0.96,
        top=0.97,
        bottom=0.20,
    )

    # HMA panel ~40°×18° at zoom 5 (~20 km per pixel)
    _, sc_hma = panel(fig, gs[0, 0], df, HMA, "", norm, RETREAT_CMAP,
                      size_scale=2.6, size_clip=(5, 42), zoom=5)

    # Horizontal colorbar below the panel
    cb_ax = fig.add_axes([0.18, 0.075, 0.66, 0.028])
    cb = fig.colorbar(sc_hma, cax=cb_ax, orientation="horizontal", extend="max")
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

    out_pdf = ROOT / "fig_zooms_alps_tibet.pdf"
    out_png = ROOT / "fig_zooms_alps_tibet.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor=BG)
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor=BG)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    print(f"Alps glaciers in extent:        {df.query('5<=lon<=15 and 43.6<=lat<=47.6').shape[0]:,}")
    print(f"HMA glaciers in extent:         {df.query('65<=lon<=105 and 26<=lat<=44').shape[0]:,}")


if __name__ == "__main__":
    main()
