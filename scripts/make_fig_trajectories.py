"""Per-region glacier-area trajectories, 1985--2024.

Ten-panel small-multiple intended to replace the per-glacier Hugonnet
cross-validation scatter as Figure 3 (or wherever appropriate) in the
manuscript.  For each RGI region with annual area data, we plot the
distribution of normalised glacier areas at each year as a fan of
quantiles (5/25/50/75/95) plus the regional median in bold.  Each
glacier is normalised to its own 1985 (or earliest available) ice area
so the y-axis reads as ``fraction of 1985 footprint''.

Source files: glacier_outputs/paper/global_areas_region_NN.csv
  (long-format: glac_id, year, ice_area_km2, ...).

Output:
  glacier_outputs/paper/fig_trajectories.pdf  (vector)
  glacier_outputs/paper/fig_trajectories.png  (300 dpi)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")

REGIONS = [
    ( 1, "Alaska"),
    ( 3, "Arctic Canada N"),
    ( 4, "Arctic Canada S"),
    ( 5, "Greenland Periphery"),
    ( 6, "Iceland"),
    ( 7, "Svalbard"),
    ( 8, "Scandinavia"),
    (11, "European Alps"),
    (12, "Caucasus"),
    (13, "Pamir / Tien Shan"),
    (14, "Karakoram"),
    (15, "Himalaya"),
    (16, "Tropical Andes"),
    (17, "Patagonia"),
    (18, "New Zealand"),
]

# Light, Nature-style palette
BG = "#FFFFFF"
TEXT = "#111827"
TEXT_MUTED = "#374151"
TEXT_DIM = "#6B7280"
GRID = "#E5E7EB"

# Per-region accent colour for the median line. Cool greens for cold-coupling
# regions; warm oranges for sign-flipped regions; matches narrative.
REGION_COLORS = {
    1:  "#1B7A8C",   # Alaska - classical (placeholder; will be updated by ρ sign)
    3:  "#1B7A8C",   # Arctic Canada N - classical
    4:  "#1B7A8C",   # Arctic Canada S - classical
    5:  "#1B7A8C",   # Greenland Periphery - classical
    6:  "#1B7A8C",   # Iceland - classical
    7:  "#1B7A8C",   # Svalbard - classical
    8:  "#6B7280",   # Scandinavia - null
    11: "#E76F51",   # European Alps - sign flipped
    12: "#1B7A8C",   # Caucasus - classical
    13: "#1B7A8C",   # Pamir / Tien Shan - classical
    14: "#1B7A8C",   # Karakoram - classical (heaviest)
    15: "#0F4C5C",   # Himalaya - strongest classical
    16: "#E76F51",   # Tropical Andes - sign flipped
    17: "#6B7280",   # Patagonia - null
    18: "#E76F51",   # New Zealand - sign flipped
}


def apply_theme():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8,
            "axes.facecolor": BG,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT_MUTED,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
        }
    )


def load_region_areas(region_id: int) -> pd.DataFrame | None:
    path = ROOT / f"global_areas_region_{region_id:02d}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, usecols=["glac_id", "year", "ice_area_km2", "db_area"])
    df = df.dropna(subset=["glac_id", "year", "ice_area_km2"])
    df = df[df["ice_area_km2"] > 0]
    df = df[(df["year"] >= 1985) & (df["year"] <= 2024)]
    return df


def normalise_to_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with an extra ``frac`` column = ice_area / 1985 area.

    The 1985 (or earliest available) area is used as the per-glacier baseline.
    Glaciers whose baseline area is missing are dropped.  The coverage filter
    used elsewhere (>30 % of RGI ref) is applied first to remove cloud-
    contaminated years that would otherwise create spurious 30 % drops.
    """
    df = df.copy()
    df["coverage_ok"] = df["ice_area_km2"] >= 0.30 * df["db_area"]
    df = df[df["coverage_ok"]]
    df = df.drop(columns=["coverage_ok"])

    baseline = (
        df.sort_values("year").groupby("glac_id").first()["ice_area_km2"].rename("baseline")
    )
    df = df.merge(baseline, on="glac_id")
    df["frac"] = df["ice_area_km2"] / df["baseline"]

    # Clip pathological values (e.g., growth > +20% probably reflects cloud
    # mis-classification rather than real glacier growth).
    df = df[(df["frac"] >= 0.30) & (df["frac"] <= 1.20)]
    return df


def annual_quantiles(df: pd.DataFrame) -> pd.DataFrame:
    qs = (
        df.groupby("year")["frac"]
        .quantile([0.05, 0.25, 0.50, 0.75, 0.95])
        .unstack()
        .rename(columns={0.05: "p05", 0.25: "p25", 0.50: "p50", 0.75: "p75", 0.95: "p95"})
        .reset_index()
        .sort_values("year")
    )
    counts = df.groupby("year")["glac_id"].nunique().rename("n")
    return qs.merge(counts, on="year")


def panel(ax, region_id: int, name: str, df: pd.DataFrame):
    color = REGION_COLORS[region_id]
    qs = annual_quantiles(df)

    # Quantile bands (raw)
    ax.fill_between(qs["year"], qs["p05"], qs["p95"], color=color, alpha=0.10, lw=0)
    ax.fill_between(qs["year"], qs["p25"], qs["p75"], color=color, alpha=0.22, lw=0)

    # 3-year rolling-median bold line (preserves trend, suppresses
    # year-to-year Landsat snowline noise).
    smoothed = qs["p50"].rolling(window=3, center=True, min_periods=1).mean()
    ax.plot(qs["year"], smoothed, color=color, lw=1.7, zorder=5, solid_capstyle="round")

    # Reference line at 1.0 (no change)
    ax.axhline(1.0, color=GRID, lw=0.6, zorder=1)

    # Region label and n
    n_total = df["glac_id"].nunique()
    ax.text(
        0.035,
        0.93,
        f"{name}   n = {n_total:,}",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=TEXT,
        ha="left",
        va="top",
    )

    # Median end-point delta (smoothed)
    delta_pct = 100 * (smoothed.iloc[-1] - smoothed.iloc[0])
    ax.text(
        0.965,
        0.085,
        f"{delta_pct:+.0f}%",
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=color,
        ha="right",
        va="bottom",
    )

    ax.set_xlim(1985, 2024)
    ax.set_ylim(0.55, 1.10)
    ax.set_xticks([1985, 2000, 2020])
    ax.set_yticks([0.6, 0.8, 1.0])
    ax.tick_params(axis="both", which="both", length=2, pad=1.5, labelsize=7)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)


def main():
    apply_theme()

    fig = plt.figure(figsize=(7.4, 9.0), dpi=150)
    gs = GridSpec(
        5,
        3,
        figure=fig,
        hspace=0.32,
        wspace=0.14,
        left=0.07,
        right=0.98,
        top=0.97,
        bottom=0.05,
    )

    rows_have_data = []
    for i, (rid, name) in enumerate(REGIONS):
        raw = load_region_areas(rid)
        if raw is None or raw.empty:
            continue
        df = normalise_to_baseline(raw)
        if df.empty:
            continue
        ax = fig.add_subplot(gs[i // 3, i % 3])
        panel(ax, rid, name, df)
        rows_have_data.append(i)

        # Hide x labels except for bottom row
        if i // 3 < 4:
            ax.set_xticklabels([])
        # Hide y labels for non-leftmost columns
        if i % 3 != 0:
            ax.set_yticklabels([])

    # Shared y-axis label (left)
    fig.text(
        0.012,
        0.52,
        "Ice area  (fraction of 1985)",
        rotation=90,
        ha="left",
        va="center",
        fontsize=9,
        color=TEXT,
    )

    out_pdf = ROOT / "fig_trajectories.pdf"
    out_png = ROOT / "fig_trajectories.png"
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300, facecolor=BG)
    fig.savefig(out_png, bbox_inches="tight", dpi=300, facecolor=BG)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")
    print(f"Panels rendered: {len(rows_have_data)}")


if __name__ == "__main__":
    main()
