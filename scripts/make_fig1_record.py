"""Figure 1 — the 40-year, ~48k-glacier satellite area record.

Panels (Science Advances full width, 18.4 cm):
    A   Equal-Earth world map, one dot per glacier: colour = fractional
        area loss 1990-2024, size proportional to sqrt(db_area_km2).
    B   Ensemble median A(t)/A(1985) with 16-84% band (global, blue)
        over per-region medians (grey), from the canonical home-shard
        area series only.
    C   Contributing glaciers per year, coloured by the primary Landsat
        sensor epoch (L5 to 1998, L7 1999-2012, L8 2013-2021, L9 2022-).
        Makes the L7 SLC-off epoch visible without a caveat sentence.
    D   Global histogram of fractional loss with 1- and 2-component
        Gaussian-mixture overlays: a right-skewed continuum, not two
        regimes.

All headline numbers go in the caption, not the figure. Point clouds are
rasterised at 300 dpi inside an otherwise vector PDF.

Output: paper/figures/fig1_record.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique, shard_members
from glacier_toolkit.visualize.journal_style import (
    BLUE,
    FULL_WIDTH_IN,
    GRAY_EDGE,
    GRAY_LINE,
    ORANGE,
    SEQUENTIAL_CMAP,
    SKY,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
COMBINED = PAPER / "global_results_combined.csv"
OUT_PDF = ROOT / "paper/figures/fig1_record.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig1_record.caption_numbers.json"

SENSOR_EPOCHS = [
    ("L5", 1985, 1998, BLUE),
    ("L7", 1999, 2012, ORANGE),
    ("L8", 2013, 2021, SKY),
    ("L9", 2022, 2024, VERMILLION),
]


def sensor_for_year(year: int) -> str:
    for name, y0, y1, _ in SENSOR_EPOCHS:
        if y0 <= year <= y1:
            return name
    raise ValueError(f"year {year} outside sensor epochs")


def load_combined() -> pd.DataFrame:
    df = pd.read_csv(COMBINED, low_memory=False)
    assert_unique(df, context="fig1 combined")
    df = df.dropna(subset=["lat", "lon", "ice_area_1990", "ice_area_2024", "db_area_km2"])
    df = df[(df.ice_area_1990 > 0) & (df.ice_area_2024 >= 0)].copy()
    raw = 1.0 - df.ice_area_2024 / df.ice_area_1990
    df["frac_loss_raw"] = raw  # unclipped: negative = apparent growth
    df["frac_loss"] = raw.clip(0.0, 1.0)
    return df[(raw >= -0.5) & (raw <= 1.01)]


def load_canonical_area_series() -> pd.DataFrame:
    """Annual (glac_id, year, ice_area_km2), each glacier from its home shard."""
    parts = []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        tail = f.stem.split("_")[-1]
        if not tail.isdigit():
            continue
        members = shard_members(int(tail))
        if not members:
            continue
        df = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"], low_memory=False)
        parts.append(df.loc[df["glac_id"].isin(members)])
    out = pd.concat(parts, ignore_index=True)
    return out.loc[out["ice_area_km2"].notna() & (out["ice_area_km2"] > 0)]


def normalise_to_baseline(areas: pd.DataFrame) -> pd.DataFrame:
    base = (
        areas.loc[areas["year"].isin((1985, 1986, 1987))]
        .groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "A0", "count": "n_base"})
    )
    base = base.loc[base["n_base"] >= 2]
    df = areas.merge(base[["A0"]], left_on="glac_id", right_index=True, how="inner")
    df["A_norm"] = df["ice_area_km2"] / df["A0"]
    return df


def draw_map(ax, df: pd.DataFrame) -> None:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#ececec", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor="#8a8a8a")

    size = np.sqrt(df["db_area_km2"].to_numpy()) * 0.6
    sc = ax.scatter(
        df["lon"],
        df["lat"],
        c=df["frac_loss"],
        s=np.clip(size, 0.15, 12.0),
        cmap=SEQUENTIAL_CMAP,
        vmin=0.0,
        vmax=1.0,
        linewidths=0,
        alpha=0.75,
        transform=ccrs.PlateCarree(),
        rasterized=True,
        zorder=3,
    )
    ax.spines["geo"].set_linewidth(0.4)
    cbar = plt.colorbar(sc, ax=ax, orientation="vertical", fraction=0.025, pad=0.02)
    cbar.set_label("Fractional area loss, 1990–2024")
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(width=0.4, length=2.0)


def draw_ensemble(ax, norm: pd.DataFrame, combined: pd.DataFrame) -> None:
    norm = norm.merge(
        combined[["glac_id", "glacier_region"]], on="glac_id", how="left"
    )
    for _, sub in norm.groupby("glacier_region"):
        g = sub.groupby("year")["A_norm"].agg(med="median", n="size")
        g = g.loc[g["n"] >= 50]  # suppress noisy small-sample years
        ax.plot(g.index, g["med"], color=GRAY_LINE, lw=0.4, alpha=0.7, zorder=2)

    g = (
        norm.groupby("year")["A_norm"]
        .agg(
            med="median",
            q16=lambda s: s.quantile(0.16),
            q84=lambda s: s.quantile(0.84),
        )
        .reset_index()
    )
    ax.fill_between(g["year"], g["q16"], g["q84"], color=BLUE, alpha=0.18, lw=0, zorder=3)
    ax.plot(g["year"], g["med"], color=BLUE, lw=1.2, zorder=4)
    ax.axhline(1.0, color=GRAY_EDGE, lw=0.5, ls=(0, (3, 2)), alpha=0.6)
    ax.set_xlim(1985, 2024)
    ax.set_ylim(0.4, 1.25)
    ax.set_xlabel("Year")
    ax.set_ylabel(r"$A(t)\,/\,A_{1985}$")


def draw_sensors(ax, areas: pd.DataFrame) -> None:
    counts = areas.groupby("year")["glac_id"].nunique()
    years = counts.index.to_numpy()
    epoch_color = {n: c for n, _, _, c in SENSOR_EPOCHS}
    colors = [epoch_color[sensor_for_year(int(y))] for y in years]
    vals = counts.to_numpy() / 1000.0
    ax.bar(years, vals, width=0.85, color=colors, linewidth=0)
    top = float(vals.max()) * 1.12
    ax.set_ylim(0, top)
    for name, y0, y1, color in SENSOR_EPOCHS:
        mid = (max(y0, 1985) + min(y1, 2024)) / 2.0
        ax.text(mid, top * 0.97, name, ha="center", va="top",
                fontsize=6, color=color, fontweight="bold")
    ax.set_xlim(1984, 2025)
    ax.set_xlabel("Year")
    ax.set_ylabel("Glaciers observed (thousands)")


def draw_histogram(ax, frac_loss_raw: np.ndarray) -> dict:
    """Unclipped fractional loss on a log density axis: the tail is a
    continuum with no forbidden zone, and the GMM overlays coincide."""
    x = frac_loss_raw[np.isfinite(frac_loss_raw)]
    X = x.reshape(-1, 1)
    g1 = GaussianMixture(n_components=1, random_state=0).fit(X)
    g2 = GaussianMixture(n_components=2, random_state=0, n_init=8, max_iter=600).fit(X)
    lo, hi = -0.4, 1.0
    grid = np.linspace(lo, hi, 400)

    ax.hist(
        x,
        bins=np.linspace(lo, hi, 71),
        density=True,
        color="#e0e0e0",
        edgecolor="white",
        linewidth=0.3,
        zorder=1,
    )
    ax.plot(
        grid,
        np.exp(g1.score_samples(grid.reshape(-1, 1))),
        color=VERMILLION,
        lw=1.0,
        zorder=4,
        label="1-component GMM",
    )
    ax.plot(
        grid,
        np.exp(g2.score_samples(grid.reshape(-1, 1))),
        color=BLUE,
        lw=1.0,
        ls="--",
        zorder=5,
        label="2-component GMM",
    )
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 30)
    ax.set_xlim(lo, hi)
    ax.set_xlabel("Fractional area change, 1990–2024")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right")
    return {"dBIC": float(g2.bic(X) - g1.bic(X)), "n": int(len(x))}


def main() -> int:
    import cartopy.crs as ccrs

    combined = load_combined()
    print(f"combined: {len(combined):,} glaciers with endpoint areas")

    print("loading canonical area series (16 shards)...")
    areas = load_canonical_area_series()
    norm = normalise_to_baseline(areas)
    print(
        f"  {areas['glac_id'].nunique():,} glaciers in series; "
        f"{norm['glac_id'].nunique():,} with 1985-87 baseline"
    )

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.4))
    gs = fig.add_gridspec(
        2, 3, height_ratios=[1.55, 1.0], hspace=0.32, wspace=0.42,
        left=0.06, right=0.97, top=0.97, bottom=0.09,
    )
    ax_map = fig.add_subplot(gs[0, :], projection=ccrs.EqualEarth())
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 2])

    draw_map(ax_map, combined)
    draw_ensemble(ax_b, norm, combined)
    draw_sensors(ax_c, areas)
    stats = draw_histogram(ax_d, combined["frac_loss_raw"].to_numpy())

    panel_label(ax_map, "A", x=0.0, y=1.0)
    panel_label(ax_b, "B", x=-0.28)
    panel_label(ax_c, "C", x=-0.28)
    panel_label(ax_d, "D", x=-0.28)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print(f"wrote {OUT_PDF}")

    numbers = {
        "n_map": int(len(combined)),
        "n_series_glaciers": int(norm["glac_id"].nunique()),
        "median_frac_loss": float(combined["frac_loss"].median()),
        "gmm_dBIC_2_minus_1": stats["dBIC"],
        "n_regions": int(combined["glacier_region"].nunique()),
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}: {numbers}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
