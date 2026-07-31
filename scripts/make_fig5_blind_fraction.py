"""Figure 5 — the blind fraction: where area monitoring misses mass loss.

A glacier is counted as *blind* when its 1985-2024 area trend is
statistically indistinguishable from zero (trend p >= 0.05, i.e. inside
the record's detection limit) while its 2000-2020 geodetic specific mass
balance exceeds 0.25 m w.e./yr in magnitude.

Panels (Science Advances full width, 18.4 cm):
    A   1-degree cells (>= 10 matched glaciers): fraction of blind
        glaciers per cell, Equal-Earth, same projection as Fig. 1A.
    B   Per-region mean fraction of opposite-sign significant
        neighbours (wp26, self-glacier excluded) against the
        spatial-shuffle null band and the 0.5 chance reference.
    C   Per-region blind fraction, ordered bars (regions with >= 50
        matched glaciers).

Output: paper/figures/fig5_blind_fraction.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique
from glacier_toolkit.visualize.journal_style import (
    BLUE,
    FULL_WIDTH_IN,
    GRAY_EDGE,
    GRAY_FILL,
    SEQUENTIAL_CMAP,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
WP26_JSON = PAPER / "wp26_neighbor_concordance.json"
OUT_PDF = ROOT / "paper/figures/fig5_blind_fraction.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig5_blind_fraction.caption_numbers.json"

MB_THRESHOLD = 0.25  # m w.e./yr
ALPHA = 0.05
MIN_CELL_N = 10
MIN_REGION_N = 50


def load_blind() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    assert_unique(df, keys=("glac_id", "period"), context="fig5 matched")
    df = df.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"])
    df["blind"] = (df["retreat_p"] >= ALPHA) & (df["dmdtda"].abs() > MB_THRESHOLD)
    return df


def draw_map(ax, df: pd.DataFrame) -> pd.DataFrame:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#ececec", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor="#8a8a8a")

    cells = (
        df.assign(
            lat_c=np.floor(df["lat"]) + 0.5,
            lon_c=np.floor(df["lon"]) + 0.5,
        )
        .groupby(["lat_c", "lon_c"])["blind"]
        .agg(frac="mean", n="size")
        .reset_index()
    )
    cells = cells[cells["n"] >= MIN_CELL_N]
    sc = ax.scatter(
        cells["lon_c"],
        cells["lat_c"],
        c=cells["frac"],
        s=4.5,
        marker="s",
        cmap=SEQUENTIAL_CMAP,
        vmin=0.0,
        vmax=0.8,
        linewidths=0,
        transform=ccrs.PlateCarree(),
        rasterized=True,
        zorder=3,
    )
    ax.spines["geo"].set_linewidth(0.4)
    cbar = plt.colorbar(sc, ax=ax, orientation="vertical", fraction=0.025, pad=0.02)
    cbar.set_label("Blind fraction per 1° cell")
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(width=0.4, length=2.0)
    return cells


def draw_concordance(ax) -> dict:
    j = json.loads(WP26_JSON.read_text())
    per = pd.DataFrame(j["per_region"]).sort_values("mean_frac_opposite")
    ys = np.arange(len(per))
    ax.axvspan(
        j["spatial_shuffle_null_q05"], j["spatial_shuffle_null_q95"],
        color=GRAY_FILL, alpha=0.6, lw=0, zorder=1,
    )
    ax.axvline(j["chance_reference"], color=GRAY_EDGE, lw=0.6,
               ls=(0, (3, 2)), zorder=2)
    ax.axvline(j["global_mean_fraction_opposite_sign"], color=VERMILLION,
               lw=0.9, zorder=2)
    ax.barh(ys, per["mean_frac_opposite"], height=0.62, color=BLUE,
            linewidth=0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [r.replace("Arctic Canada", "Arctic Can.") for r in per["glacier_region"]]
    )
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("Fraction of opposite-sign neighbours")
    ax.tick_params(axis="y", length=0)
    return {
        "global_discordance": j["global_mean_fraction_opposite_sign"],
        "null_mean": j["spatial_shuffle_null_mean"],
        "p_lower_one_sided": j["empirical_p_lower_one_sided"],
    }


def draw_blind_bars(ax, df: pd.DataFrame) -> pd.DataFrame:
    per = (
        df.groupby("glacier_region")["blind"]
        .agg(frac="mean", n="size")
        .reset_index()
    )
    per = per[per["n"] >= MIN_REGION_N].sort_values("frac")
    ys = np.arange(len(per))
    global_frac = float(df["blind"].mean())
    ax.axvline(global_frac, color=VERMILLION, lw=0.9, zorder=2)
    ax.barh(ys, per["frac"], height=0.62, color=BLUE, linewidth=0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [r.replace("Arctic Canada", "Arctic Can.") for r in per["glacier_region"]]
    )
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Blind fraction")
    ax.tick_params(axis="y", length=0)
    return per


def main() -> int:
    import cartopy.crs as ccrs

    df = load_blind()
    global_blind = float(df["blind"].mean())
    print(f"matched: {len(df):,}  blind: {int(df['blind'].sum()):,} "
          f"({100 * global_blind:.1f}%)")

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.6))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.5, 1.0], hspace=0.28, wspace=0.85,
        left=0.13, right=0.97, top=0.97, bottom=0.09,
    )
    ax_map = fig.add_subplot(gs[0, :], projection=ccrs.EqualEarth())
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    cells = draw_map(ax_map, df)
    conc_meta = draw_concordance(ax_b)
    per = draw_blind_bars(ax_c, df)

    panel_label(ax_map, "A", x=0.0, y=1.0)
    panel_label(ax_b, "B", x=-0.52)
    panel_label(ax_c, "C", x=-0.52)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print(f"wrote {OUT_PDF}")

    numbers = {
        "n_matched": int(len(df)),
        "n_blind": int(df["blind"].sum()),
        "blind_fraction_global": global_blind,
        "mb_threshold": MB_THRESHOLD,
        "alpha": ALPHA,
        "n_cells": int(len(cells)),
        "per_region_blind": {
            r["glacier_region"]: [float(r["frac"]), int(r["n"])]
            for _, r in per.iterrows()
        },
        **conc_meta,
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
