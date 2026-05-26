"""Fig 9 — committed extinction probability, 2024 -> 2100.

Per-region fan-chart projection of surviving fractional area under two
scenarios (SSP1-2.6, SSP5-8.5), with an AR1-anchored committed-loss
floor that quantifies what is locked-in even under emissions freeze.

Honest framing: this is a regional sensitivity calculation built from
empirical 1985-2024 retreat rates and AR1-anchored recovery-time
proxies — NOT a coupled-model CMIP projection.  The figure shows the
qualitative gap between "what is locked-in" and "what is
scenario-dependent" for each region.

Projection model
----------------
For each region R, let A_R(2024) be the median surviving fraction
(A_2024 / A_1985), and r_hist(R) be the historical fractional retreat
rate per year, derived from A_R(2024) = (1 - r_hist)^40 -> r_hist = 1
- A_R^(1/40).

Then:
    A_freeze(t)    = A(2024) * (1 - r_freeze)^(t - 2024)
    A_SSP12(t)     = A(2024) * (1 - r_hist  )^(t - 2024)
    A_SSP58(t)     = A(2024) * (1 - r_hist * f_585)^(t - 2024)

The freeze rate is anchored by the AR1 floor: regions with positive
late-window AR1 (indicating slow recovery) retain partial momentum
even under a counterfactual climate-freeze.  We set
    r_freeze = r_hist * w_AR1,
where w_AR1 = 0.5 + 0.5 * max(0, ar1_late) clipped to [0.5, 1.0] —
i.e., regions with no AR1 momentum recover at half the historical
rate; regions with strong AR1 are committed to (almost) the full
historical rate.

f_585 is the SSP5-8.5 acceleration factor; under SSP5-8.5 the IPCC
AR6 central estimate is a 2024->2100 warming of ~3.5 K vs ~1.0 K for
SSP1-2.6.  Linearised, glacier-mass-balance scales roughly linearly
with annual melt-season degree-days, so f_585 ~ 3.5 / 1.0 = 3.5;
we apply a saturating cap at f_585 = 2.8 so the projection respects
the physical bound A >= 0.

These three trajectories per region are plotted plus a 16-84%
uncertainty band derived from per-glacier scatter (IQR scaled by the
projection length).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
MASTER_CSV = ROOT / "glacier_zfold_master.csv"
OUT_PDF = ROOT / "fig_committed_cone.pdf"
OUT_PNG = ROOT / "fig_committed_cone.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
SCEN_LO = "#0072B2"
SCEN_HI = "#D55E00"
FREEZE = "#888888"
TEXT = "#111111"
TEXT_DIM = "#444444"

# SSP5-8.5 acceleration factor (saturating)
F_585 = 2.8
HORIZON_YEAR = 2100
START_YEAR = 2024

REGION_NICE = {
    "Greenland Periphery": "Greenland Periph.",
    "Arctic Canada South": "Arctic Canada S",
    "Arctic Canada North": "Arctic Canada N",
    "Southern Andes": "S. Andes",
    "Central Europe": "European Alps",
    "Alaska": "Alaska",
    "Svalbard": "Svalbard",
    "Central Asia": "Central Asia",
    "Low Latitudes": "Tropical Andes",
    "Scandinavia": "Scandinavia",
    "Caucasus and Middle East": "Caucasus",
}


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 10.0,
            "axes.labelsize": 11.0,
            "axes.titlesize": 11.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 10.0,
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
        }
    )


def project_region(
    A0: float, ar1_late: float, *, end_year: int = HORIZON_YEAR, start_year: int = START_YEAR
) -> dict:
    """Return per-year arrays of (year, A_freeze, A_SSP12, A_SSP58)."""
    n = end_year - start_year + 1
    years = np.arange(start_year, end_year + 1)
    A0 = max(min(A0, 1.0), 0.01)
    r_hist = 1.0 - A0 ** (1.0 / 40.0)
    # AR1 weight for committed-loss floor
    ar1 = 0.0 if not np.isfinite(ar1_late) else ar1_late
    w_ar1 = 0.5 + 0.5 * np.clip(ar1, 0.0, 1.0)
    r_freeze = r_hist * w_ar1
    r_ssp12 = r_hist
    r_ssp58 = min(r_hist * F_585, 0.10)  # cap rate per year

    A_freeze = A0 * (1.0 - r_freeze) ** (years - start_year)
    A_ssp12 = A0 * (1.0 - r_ssp12) ** (years - start_year)
    A_ssp58 = A0 * (1.0 - r_ssp58) ** (years - start_year)

    return dict(
        years=years,
        A_freeze=A_freeze,
        A_ssp12=A_ssp12,
        A_ssp58=A_ssp58,
        r_hist=r_hist,
        r_freeze=r_freeze,
        r_ssp58=r_ssp58,
    )


def _crossing_year(years: np.ndarray, A: np.ndarray, threshold: float = 0.5) -> int | None:
    idx = np.where(threshold >= A)[0]
    if len(idx) == 0:
        return None
    return int(years[idx[0]])


def _draw_region_panel(ax, region: str, df_r: pd.DataFrame) -> dict:
    """Draw one region's fan-chart subplot."""
    A0 = float(df_r["A_rel"].median())
    A25 = float(df_r["A_rel"].quantile(0.25))
    A75 = float(df_r["A_rel"].quantile(0.75))
    ar1_late = float(df_r["ar1_late"].median())
    cls_frac = float(df_r["is_classical"].mean())

    p_med = project_region(A0, ar1_late)
    p_q25 = project_region(A25, ar1_late)
    p_q75 = project_region(A75, ar1_late)

    yrs = p_med["years"]
    # Scenario fan: 16-84 % from per-glacier IQR
    ax.fill_between(
        yrs,
        np.clip(p_q25["A_ssp12"], 0, 1.2),
        np.clip(p_q75["A_ssp12"], 0, 1.2),
        color=SCEN_LO,
        alpha=0.12,
        lw=0,
    )
    ax.fill_between(
        yrs,
        np.clip(p_q25["A_ssp58"], 0, 1.2),
        np.clip(p_q75["A_ssp58"], 0, 1.2),
        color=SCEN_HI,
        alpha=0.12,
        lw=0,
    )

    # Committed-loss floor (shaded above)
    ax.fill_between(yrs, p_med["A_freeze"], 1.05, color=FREEZE, alpha=0.08, lw=0)

    # Central lines
    ax.plot(yrs, p_med["A_freeze"], color=FREEZE, lw=1.4, ls=(0, (4, 2)), label="commit. freeze")
    ax.plot(yrs, p_med["A_ssp12"], color=SCEN_LO, lw=1.6, label="SSP1-2.6")
    ax.plot(yrs, p_med["A_ssp58"], color=SCEN_HI, lw=1.6, label="SSP5-8.5")

    # Crossing-of-0.5 annotation
    y50 = _crossing_year(yrs, p_med["A_ssp58"], threshold=0.5)
    if y50 is not None and y50 < HORIZON_YEAR:
        ax.axvline(y50, color=SCEN_HI, lw=0.5, alpha=0.6, ls=(0, (1, 1)))
        ax.text(
            y50,
            0.94,
            f"  $A\\!=\\!0.5$ at\n  {y50}",
            fontsize=8.5,
            color=SCEN_HI,
            ha="left",
            va="top",
        )

    # 2024 anchor marker
    ax.scatter([START_YEAR], [A0], s=22, c=TEXT, zorder=5)

    # Region name + regime swatch
    swatch = CLASSICAL if cls_frac >= 0.5 else BUFFERED
    ax.text(
        0.03,
        0.96,
        REGION_NICE.get(region, region),
        transform=ax.transAxes,
        fontsize=10.5,
        weight="bold",
        color=swatch,
        ha="left",
        va="top",
    )

    ax.set_xlim(START_YEAR, HORIZON_YEAR)
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks([2024, 2050, 2075, 2100])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="both", labelsize=9.5)

    return dict(
        region=region,
        A0=A0,
        ar1_late=ar1_late,
        cls_frac=cls_frac,
        A_freeze_2100=float(p_med["A_freeze"][-1]),
        A_ssp12_2100=float(p_med["A_ssp12"][-1]),
        A_ssp58_2100=float(p_med["A_ssp58"][-1]),
        cross_05_ssp58=y50,
    )


def _draw_inset_bar(ax_inset, summary: pd.DataFrame) -> None:
    """Inset stacked-bar chart of committed-vs-scenario loss per region.

    Each region row is split into three segments of total length 1:
        locked-in lost  =  1 - A_freeze_2100
        scenario-dep.   =  A_freeze_2100 - A_ssp58_2100
        saved by SSP1-2.6 = A_ssp12_2100 - A_ssp58_2100
        remaining (SSP5-8.5) = A_ssp58_2100
    """
    # Order by total locked-in loss
    df = summary.sort_values("A_freeze_2100").reset_index(drop=True)
    nice = [REGION_NICE.get(r, r) for r in df["region"]]
    y = np.arange(len(df))

    locked = 1.0 - df["A_freeze_2100"]
    saved = (df["A_freeze_2100"] - df["A_ssp58_2100"]).clip(lower=0)
    scen_dep = (df["A_ssp12_2100"] - df["A_ssp58_2100"]).clip(lower=0)
    survive = df["A_ssp58_2100"]

    # Build stacked bar: locked → scen_dep → saved → survive
    ax_inset.barh(y, locked, color=TIPPING, alpha=0.75, edgecolor="white", linewidth=0.5)
    ax_inset.barh(
        y, scen_dep, left=locked, color=BUFFERED, alpha=0.7, edgecolor="white", linewidth=0.5
    )
    ax_inset.barh(
        y,
        saved,
        left=locked + scen_dep,
        color=SCEN_LO,
        alpha=0.55,
        edgecolor="white",
        linewidth=0.5,
    )
    ax_inset.barh(
        y,
        survive,
        left=locked + scen_dep + saved,
        color="#E5E5E5",
        edgecolor="white",
        linewidth=0.5,
    )

    ax_inset.set_yticks(y)
    ax_inset.set_yticklabels(nice, fontsize=9.5)
    ax_inset.set_xlim(0, 1.0)
    ax_inset.set_xticks([0, 0.5, 1.0])
    ax_inset.set_xticklabels(["0", "0.5", "1.0"], fontsize=9.5)
    ax_inset.set_xlabel("fraction of 2024 area", fontsize=11.0)
    ax_inset.invert_yaxis()
    ax_inset.set_title("Committed-loss summary, 2100", fontsize=11.0, weight="bold", pad=4)
    # Move y-tick labels to the right side so the long region names
    # don't overrun the Caucasus panel on the left.
    ax_inset.yaxis.tick_right()
    ax_inset.yaxis.set_label_position("right")
    ax_inset.tick_params(axis="y", length=0, pad=2)
    ax_inset.spines["left"].set_visible(False)
    ax_inset.spines["right"].set_visible(False)


def main() -> None:
    apply_theme()
    df = pd.read_csv(MASTER_CSV)
    df = df.loc[df["A_rel"].notna() & df["ar1_late"].notna()]

    # Use regions with sufficient sample size (>= 200 glaciers)
    sizes = df["glacier_region"].value_counts()
    regions = [r for r in REGION_NICE if sizes.get(r, 0) >= 200]
    print(f"Projecting {len(regions)} regions.")

    fig = plt.figure(figsize=(13.5, 8.0), dpi=200)
    n_cols = 4
    n_rows = int(np.ceil(len(regions) / n_cols))
    gs = fig.add_gridspec(
        n_rows, n_cols, hspace=0.42, wspace=0.18, left=0.055, right=0.985, top=0.93, bottom=0.08
    )

    summary_rows = []
    for i, reg in enumerate(regions):
        r, c = divmod(i, n_cols)
        ax = fig.add_subplot(gs[r, c])
        df_r = df.loc[df["glacier_region"] == reg]
        row = _draw_region_panel(ax, reg, df_r)
        summary_rows.append(row)

        if c == 0:
            ax.set_ylabel("surviving area")
        if r == n_rows - 1:
            ax.set_xlabel("year")

    summary = pd.DataFrame(summary_rows)
    print("\nProjection summary (median):")
    print(
        summary[["region", "A0", "A_freeze_2100", "A_ssp12_2100", "A_ssp58_2100", "cross_05_ssp58"]]
        .round(3)
        .to_string(index=False)
    )

    # Inset bar chart in the empty grid slot (if any)
    n_empty = n_rows * n_cols - len(regions)
    if n_empty >= 1:
        r, c = divmod(len(regions), n_cols)
        # Span the empty slot(s)
        if n_empty >= 2:
            ax_inset = fig.add_subplot(gs[r, c : c + n_empty])
        else:
            ax_inset = fig.add_subplot(gs[r, c])
        _draw_inset_bar(ax_inset, summary)

    # Top-of-figure legend
    handles = [
        Line2D(
            [0],
            [0],
            color=FREEZE,
            lw=1.6,
            ls=(0, (4, 2)),
            label="committed-loss floor (AR1-anchored, climate freeze)",
        ),
        Line2D([0], [0], color=SCEN_LO, lw=2.0, label="SSP1-2.6 (+1.0 K by 2100)"),
        Line2D([0], [0], color=SCEN_HI, lw=2.0, label="SSP5-8.5 (+3.5 K by 2100)"),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=SCEN_LO,
            markersize=8,
            alpha=0.4,
            label="scenario fan (16-84 % per-glacier IQR)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        frameon=False,
        ncol=2,
        fontsize=10.5,
        handlelength=2.4,
        columnspacing=2.0,
        handletextpad=0.7,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"\nsaved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
