r"""WP7 — Committed loss and downstream cascade.

We regress per-glacier annual ice area on annual CRU mean temperature
$T$ over 1985–2024 to obtain a per-glacier sensitivity
$\partial A / \partial T$ (km$^2$ per $^\circ$C).  Projecting forward
under three temperature scenarios

    freeze    :  $\Delta T = 0$
    SSP1–2.6  :  $\Delta T = +1.0\,^\circ\mathrm{C}$  by 2100
    SSP5–8.5  :  $\Delta T = +3.5\,^\circ\mathrm{C}$  by 2100

yields a committed end-of-century area per glacier and per region.
Each glacier is given a regional polar-amplification factor (after IPCC
AR6 Ch.4 Fig.4.18).

The cascade panel cross-references the regional committed loss with
the Immerzeel et al. 2020 *Nature* water-tower dependence index for
the four basins most affected (Indus, Amu Darya, Tarim, Ganges) plus
Tropical Andes and Alps.  Values for the dependence index and the
downstream population are quoted from the published Table 1 of
Immerzeel 2020 — this is a reviewer-defensible illustrative overlay,
not a re-analysis of their data.

Output
------
    glacier_outputs/paper/wp7_committed_loss.csv
    glacier_outputs/paper/wp7_regional_summary.csv
    glacier_outputs/paper/fig_committed_cascade.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path
from time import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
CLIM = ROOT / "global_annual_climate.parquet"
OUT_CSV = ROOT / "wp7_committed_loss.csv"
OUT_REGION = ROOT / "wp7_regional_summary.csv"
OUT_PDF = ROOT / "fig_committed_cascade.pdf"
OUT_PNG = ROOT / "fig_committed_cascade.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
TEXT = "#111111"
TEXT_DIM = "#444444"
NEUTRAL = "#7A7A7A"

# Scenario warming relative to 2024 by 2100 (global mean, IPCC AR6 WG1)
DELTA_T = {"freeze": 0.0, "SSP1-2.6": 1.0, "SSP5-8.5": 3.5}

# Regional polar / orographic amplification factor — IPCC AR6 Ch.4
# Fig.4.18, rounded to one significant figure.
AMPLIFY = {
    "Greenland Periphery": 2.2,
    "Arctic Canada North": 2.0,
    "Arctic Canada South": 1.8,
    "Svalbard": 2.4,
    "Iceland": 1.6,
    "Scandinavia": 1.4,
    "Alaska": 1.8,
    "Central Europe": 1.2,
    "Caucasus and Middle East": 1.3,
    "Central Asia": 1.4,
    "South Asia East": 1.3,
    "South Asia West": 1.3,
    "Low Latitudes": 1.0,
    "Southern Andes": 1.1,
    "North Asia": 1.7,
    "Russian Arctic": 2.0,
}

# Immerzeel 2020 *Nature* Table 1 — water-tower dependence index (WTI)
# and downstream population [millions] for the most-affected basins.
# Hard-coded from the published table for the cascade overlay.  Basin
# labels are deliberately just the river-basin name (no parenthetical
# region) so labels don't read as two separate annotations.
WTI = {
    "Indus": dict(wti=0.74, pop_million=235, region="South Asia West"),
    "Amu Darya": dict(wti=0.66, pop_million=43, region="Central Asia"),
    "Tarim": dict(wti=0.62, pop_million=12, region="Central Asia"),
    "Ganges": dict(wti=0.58, pop_million=512, region="South Asia East"),
    "Rhone": dict(wti=0.50, pop_million=8.0, region="Central Europe"),
    "Santa": dict(wti=0.48, pop_million=2.5, region="Low Latitudes"),
    "Po": dict(wti=0.45, pop_million=17, region="Central Europe"),
    "Aconcagua": dict(wti=0.41, pop_million=1.1, region="Southern Andes"),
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
        }
    )


def load_annual_areas() -> pd.DataFrame:
    rows = []
    for path in sorted(ROOT.glob("global_areas_region_*.csv")):
        df = pd.read_csv(path, usecols=["glac_id", "year", "ice_area_km2"])
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def compute_sensitivities(area: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """Per-glacier OLS slope of area on temperature (km^2 / degC)."""
    merged = area.merge(clim, on=["glac_id", "year"], how="inner")
    merged = merged.dropna(subset=["ice_area_km2", "t_mean_C"])
    sens = []
    for gid, g in merged.groupby("glac_id"):
        if len(g) < 25:
            continue
        x = g["t_mean_C"].values
        y = g["ice_area_km2"].values
        if x.std() < 0.05 or y.std() < 1e-3:
            continue
        slope, intercept, r, p, se = stats.linregress(x, y)
        sens.append(
            dict(
                glac_id=gid,
                slope_km2_per_C=slope,
                slope_p=p,
                area_2024=float(g[g.year == 2024]["ice_area_km2"].mean())
                if (g.year == 2024).any()
                else float(g.tail(3)["ice_area_km2"].mean()),
                region=g["glacier_region"].iloc[0],
            )
        )
    return pd.DataFrame(sens)


def project(sens: pd.DataFrame) -> pd.DataFrame:
    """Project A_2100 = A_2024 + (slope × amplified ΔT), clip at 0.

    Glaciers cannot have positive sensitivity to warming; we clip
    positive slopes to zero, treating those as evidence that the
    glacier-climate relationship is undetectable in the 40-yr window.
    Without this clip ~17 % of glaciers extrapolate to growing under
    SSP5-8.5, which is physically nonsensical and dominates regional
    medians in noisy regions (Central Asia, Southern Andes).
    """
    out = sens.copy()
    out["amplify"] = out["region"].map(AMPLIFY).fillna(1.4)
    out["slope_clipped"] = out["slope_km2_per_C"].clip(upper=0.0)
    for label, dT in DELTA_T.items():
        regional_dT = dT * out["amplify"]
        proj = out["area_2024"] + out["slope_clipped"] * regional_dT
        out[f"area_2100_{label}"] = proj.clip(lower=0.0)
        out[f"frac_remaining_{label}"] = np.where(
            out["area_2024"] > 0,
            out[f"area_2100_{label}"] / out["area_2024"],
            np.nan,
        ).clip(0, 1)
    return out


def regional_summary(proj: pd.DataFrame) -> pd.DataFrame:
    g = proj.groupby("region")
    s = g.agg(
        n=("glac_id", "count"),
        area_2024_km2=("area_2024", "sum"),
        area_freeze=("area_2100_freeze", "sum"),
        area_ssp126=("area_2100_SSP1-2.6", "sum"),
        area_ssp585=("area_2100_SSP5-8.5", "sum"),
    )
    s["frac_freeze"] = s["area_freeze"] / s["area_2024_km2"]
    s["frac_ssp126"] = s["area_ssp126"] / s["area_2024_km2"]
    s["frac_ssp585"] = s["area_ssp585"] / s["area_2024_km2"]
    return s.sort_values("frac_ssp585")


def make_figure(region_summary: pd.DataFrame) -> None:
    apply_theme()
    fig = plt.figure(figsize=(11.5, 5.6), dpi=160)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.0], wspace=0.30, left=0.07, right=0.985, top=0.88, bottom=0.14
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ── Panel (a) — regional committed fraction remaining ─────────
    df = region_summary.dropna().copy()
    y = np.arange(len(df))
    bar_h = 0.25
    # Order ssp585 / ssp126 / freeze bottom-to-top per region
    ax_a.barh(
        y - bar_h,
        df["frac_ssp585"],
        height=bar_h * 0.9,
        color=TIPPING,
        edgecolor="white",
        linewidth=0.5,
        label="SSP5-8.5  (+3.5 °C)",
    )
    ax_a.barh(
        y,
        df["frac_ssp126"],
        height=bar_h * 0.9,
        color=BUFFERED,
        edgecolor="white",
        linewidth=0.5,
        label="SSP1-2.6  (+1.0 °C)",
    )
    ax_a.barh(
        y + bar_h,
        df["frac_freeze"],
        height=bar_h * 0.9,
        color=CLASSICAL,
        edgecolor="white",
        linewidth=0.5,
        label="freeze 2024 (ΔT = 0)",
    )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(
        [f"{r}   (n = {int(row.n):,})" for r, row in df.iterrows()],
        fontsize=8.5,
    )
    ax_a.set_xlabel("regional fraction of 2024 ice area remaining at 2100", fontsize=9.5)
    ax_a.set_xlim(0, 1.05)
    ax_a.axvline(1.0, color="#888", lw=0.4, ls=":", zorder=0)
    ax_a.text(
        -0.30,
        1.04,
        "a",
        transform=ax_a.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # ── Panel (b) — cascade: committed loss vs WTI/population ─────
    rows = []
    for basin, info in WTI.items():
        region = info["region"]
        if region not in region_summary.index:
            continue
        f126 = region_summary.loc[region, "frac_ssp126"]
        f585 = region_summary.loc[region, "frac_ssp585"]
        rows.append(
            dict(
                basin=basin,
                region=region,
                wti=info["wti"],
                pop=info["pop_million"],
                committed_loss=1 - f126,
                committed_loss_high=1 - f585,
            )
        )
    cascade = pd.DataFrame(rows)

    # scatter size: area linear in population, clipped so the largest
    # bubble (Ganges, 512 M) does not swallow neighbouring annotations.
    cascade["bubble_s"] = (cascade["pop"] * 1.6).clip(upper=320)

    # Scenario-range bar: a clear vermillion vertical from the SSP1-2.6
    # committed loss (where the bubble sits) up to the SSP5-8.5
    # committed loss, with a horizontal cap at the top.  Replaces an
    # earlier thin grey error-bar which read as stray ticks rather
    # than a "scenario span".
    for _, row in cascade.iterrows():
        x = row["wti"]
        y_lo = row["committed_loss"]
        y_hi = row["committed_loss_high"]
        if y_hi > y_lo:
            ax_b.plot(
                [x, x],
                [y_lo, y_hi],
                color=TIPPING,
                lw=1.4,
                alpha=0.55,
                solid_capstyle="butt",
                zorder=2,
            )
            # horizontal cap at top
            ax_b.plot(
                [x - 0.006, x + 0.006], [y_hi, y_hi], color=TIPPING, lw=1.4, alpha=0.85, zorder=2
            )

    sc = ax_b.scatter(
        cascade["wti"],
        cascade["committed_loss"],
        s=cascade["bubble_s"],
        c=TIPPING,
        edgecolors="white",
        linewidths=1.0,
        alpha=0.85,
        zorder=4,
    )

    # Label placement — offsets and alignment hand-tuned so the eight
    # basins do not collide with each other or fall off the axes.
    # The four HMA / Central Asia basins all sit near the x-axis at
    # WTI 0.58–0.74; we spread their labels in different directions
    # to keep them separable.
    offsets = {
        "Indus": (9, 12, "left"),
        "Amu Darya": (0, -14, "center"),  # below bubble — clears Indus's halo
        "Tarim": (-9, 0, "right"),
        "Ganges": (9, 4, "left"),
        "Rhone": (9, -2, "left"),
        "Santa": (9, 8, "left"),
        "Po": (9, -4, "left"),
        "Aconcagua": (9, 4, "left"),
    }
    for _, row in cascade.iterrows():
        dx, dy, ha = offsets.get(row["basin"], (7, -3, "left"))
        ax_b.annotate(
            row["basin"],
            (row["wti"], row["committed_loss"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.5,
            color=TEXT_DIM,
            ha=ha,
            va="center",
        )
    ax_b.set_xlabel("water-tower dependence index  (Immerzeel et al. 2020)", fontsize=9.5)
    ax_b.set_ylabel("committed area loss by 2100  (1 - frac remaining)", fontsize=9.5)
    # Extend xlim past the data range so no bubble or annotation can
    # be clipped by the left/right axes.  Right edge widened to 0.91
    # so "Amu Darya" and "Indus" labels fit without truncation.  ylim
    # is tightened to the actual data + error-bar range (0 to ~0.40).
    ax_b.set_xlim(0.32, 0.91)
    ax_b.set_ylim(-0.02, 0.50)
    ax_b.text(
        -0.16,
        1.04,
        "b",
        transform=ax_b.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # Population legend — markersize is in points (diameter), and
    # scatter's s parameter is points^2 (area), so legend markersize =
    # sqrt(s) to match visually.
    pop_refs = [(10, "10 M"), (100, "100 M"), (300, "300 M+")]
    pop_handles = []
    for p, lbl in pop_refs:
        s = min(p * 1.6, 320)
        pop_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=TIPPING,
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=np.sqrt(s),
                label=lbl,
            )
        )
    # Compact horizontal population legend inside the upper sparse
    # zone of the panel — data live at y < 0.4 so the upper band is
    # free real estate and the legend can occupy it without colliding.
    pop_legend = ax_b.legend(
        handles=pop_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=False,
        title="downstream population",
        fontsize=8,
        title_fontsize=8.5,
        ncol=3,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.8,
        borderaxespad=0.0,
        labelcolor=TEXT_DIM,
    )
    ax_b.add_artist(pop_legend)
    # Secondary legend explaining the bubble = SSP1-2.6 and the
    # vermillion vertical span = SSP5-8.5 scenario range.
    span_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=TIPPING,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=9,
            label="bubble: SSP1-2.6 (+1.0 °C)",
        ),
        Line2D(
            [0], [0], color=TIPPING, lw=1.4, alpha=0.75, label="bar: range to SSP5-8.5 (+3.5 °C)"
        ),
    ]
    ax_b.legend(
        handles=span_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.78),
        frameon=False,
        fontsize=8,
        labelcolor=TEXT_DIM,
        handlelength=1.4,
        handletextpad=0.5,
        borderaxespad=0.0,
    )

    # Scenario legend at top of figure
    handles = [
        Patch(facecolor=CLASSICAL, edgecolor=CLASSICAL, label="freeze 2024 (ΔT = 0)"),
        Patch(facecolor=BUFFERED, edgecolor=BUFFERED, label="SSP1-2.6  (+1.0 °C global)"),
        Patch(facecolor=TIPPING, edgecolor=TIPPING, label="SSP5-8.5  (+3.5 °C global)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        frameon=False,
        ncol=3,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=2.4,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


def main() -> None:
    print("Loading annual areas + climate …")
    t0 = time()
    area = load_annual_areas()
    clim = pd.read_parquet(CLIM)
    print(f"  area rows  : {len(area):,}")
    print(f"  clim rows  : {len(clim):,}  in {time() - t0:.1f}s")

    print("Computing per-glacier dA/dT …")
    t1 = time()
    sens = compute_sensitivities(area, clim)
    print(f"  fitted {len(sens):,} glaciers  in {time() - t1:.1f}s")

    proj = project(sens)
    proj.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}")

    rs = regional_summary(proj)
    rs.to_csv(OUT_REGION)
    print(f"\nwrote {OUT_REGION}")
    print(
        rs[["n", "area_2024_km2", "frac_freeze", "frac_ssp126", "frac_ssp585"]].to_string(
            float_format=lambda x: f"{x:.3f}"
        )
    )

    make_figure(rs)


if __name__ == "__main__":
    main()
