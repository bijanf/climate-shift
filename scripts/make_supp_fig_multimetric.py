r"""Supplementary Fig — multi-metric early-warning ensemble (Dakos archetype).

Three-panel stacked time-series demonstrating that the Boers-2021 CSD
signal and the Pettitt regime-shift signature land on the same
1985-2024 window, with the AR1 ensemble rising and the change-point
density spiking in 2001-2003 — the convergent multi-signal evidence
that the dichotomy reported in the main text is not an artefact of
any single statistic.

Panels
------
    a   Global ensemble of normalised cumulative area
        $A(t) / A_{1985}$ across $48{,}712$ glaciers, with
        $16$-$84\,\%$ band.
    b   Two-window AR1 ensemble: median and IQR of `ar1_early`
        (centred at 1995) and `ar1_late` (centred at 2015), connected
        per regime.  Confirms the upward AR1 trend within both the
        classical-dynamics and dynamically-buffered populations
        (though smaller in the buffered group).
    c   Empirical CDF of the per-glacier Pettitt-detected change-point
        year, conditional on regime.  The 2001-2003 cliff is shaded.

Justification for supplementary placement: the multi-signal CSD case
is already carried by the existing phase portrait + ridgeline +
forest plot.  This figure is rigour reinforcement, not novel result.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
MASTER_CSV = ROOT / "glacier_zfold_master.csv"
PETTITT_CSV = ROOT / "pettitt_l5_only.csv"
RESILIENCE_CSV = ROOT / "glacier_resilience_metrics.csv"
AREAS_GLOB = "global_areas_region_*.csv"
OUT_PDF = ROOT / "figS_multimetric.pdf"
OUT_PNG = ROOT / "figS_multimetric.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
TEXT = "#111111"
TEXT_DIM = "#444444"


def apply_theme() -> None:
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
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
        }
    )


def _load_ensemble_area() -> pd.DataFrame:
    """Concatenate all regional area CSVs and return per-glacier-per-year area
    normalised to each glacier's 1985 value (median of first 3 finite years)."""
    parts = []
    for f in sorted(ROOT.glob(AREAS_GLOB)):
        parts.append(pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"]))
    df = pd.concat(parts, ignore_index=True)
    df = df.loc[df["ice_area_km2"].notna() & (df["ice_area_km2"] > 0)]
    # Per-glacier 1985-1987 mean as baseline
    baseline_years = (1985, 1986, 1987)
    base = (
        df.loc[df["year"].isin(baseline_years)]
        .groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "A0", "count": "n_base"})
    )
    base = base.loc[base["n_base"] >= 2]
    df = df.merge(base[["A0"]], left_on="glac_id", right_index=True, how="inner")
    df["A_norm"] = df["ice_area_km2"] / df["A0"]
    return df


def _draw_panel_a(ax, df: pd.DataFrame) -> None:
    """Panel a — global ensemble cumulative area loss."""
    g = (
        df.groupby("year")["A_norm"]
        .agg(
            [
                ("med", "median"),
                ("q16", lambda s: s.quantile(0.16)),
                ("q84", lambda s: s.quantile(0.84)),
            ]
        )
        .reset_index()
    )
    ax.fill_between(
        g["year"], g["q16"], g["q84"], color=CLASSICAL, alpha=0.18, lw=0, label=r"16–84% band"
    )
    ax.plot(g["year"], g["med"], color=CLASSICAL, lw=1.8, label="ensemble median")
    ax.axhline(1.0, color=TEXT_DIM, lw=0.6, ls=(0, (3, 2)), alpha=0.5)
    ax.set_xlim(1985, 2024)
    ymin = min(0.30, float(g["q16"].min()) - 0.02)
    ymax = max(1.35, float(g["q84"].max()) + 0.02)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("year")
    ax.set_ylabel(r"$A(t)\,/\,A_{1985}$")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.text(-0.06, 1.03, "a", transform=ax.transAxes, fontsize=12, fontweight="bold")


def _draw_panel_b(ax, master: pd.DataFrame) -> None:
    """Panel b — two-window AR1 ensemble, per regime."""
    # Compute median + IQR of ar1_early and ar1_late, per regime
    bin_years = [1995, 2015]  # window centres
    stats_rows = []
    for regime, sub in master.groupby("is_classical"):
        for col, yr in zip(["ar1_early", "ar1_late"], bin_years):
            x = sub[col].dropna().to_numpy()
            stats_rows.append(
                dict(
                    regime=("classical" if regime else "buffered"),
                    year=yr,
                    med=float(np.median(x)),
                    q16=float(np.quantile(x, 0.16)),
                    q84=float(np.quantile(x, 0.84)),
                    n=len(x),
                )
            )
    s = pd.DataFrame(stats_rows)

    for regime, color in [("classical", CLASSICAL), ("buffered", BUFFERED)]:
        ss = s[s["regime"] == regime].sort_values("year")
        ax.fill_between(ss["year"], ss["q16"], ss["q84"], color=color, alpha=0.18, lw=0)
        ax.plot(
            ss["year"],
            ss["med"],
            color=color,
            lw=2.0,
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=1.4,
            markeredgecolor=color,
            label=regime,
        )
        # Numerical Delta is reported in the caption rather than
        # annotated on the figure.
    ax.axhline(0.0, color=TEXT_DIM, lw=0.6, ls=(0, (3, 2)), alpha=0.5)
    ax.set_xlim(1990, 2020)
    ax.set_xticks(bin_years)
    ax.set_xticklabels(["1995\n(1985–2004)", "2015\n(2005–2024)"])
    ax.set_ylabel(r"lag-1 autocorrelation  AR1")
    ax.set_xlabel("window centre")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.text(-0.06, 1.03, "b", transform=ax.transAxes, fontsize=12, fontweight="bold")


def _draw_panel_c(ax, master: pd.DataFrame) -> None:
    """Panel c — empirical CDF of cp_year_l5 by regime."""
    # Shade the 2001-2003 cliff
    ax.axvspan(2001, 2003, color=TIPPING, alpha=0.12)

    for regime, color in [(True, CLASSICAL), (False, BUFFERED)]:
        sub = master.loc[master["is_classical"] == regime, "cp_year_l5"]
        sub = sub.dropna().to_numpy()
        if len(sub) == 0:
            continue
        ys = np.sort(sub)
        cdf = np.arange(1, len(ys) + 1) / len(ys)
        label = "classical" if regime else "buffered"
        ax.plot(ys, cdf, color=color, lw=2.0, label=label)

    ax.axvline(2002, color=TIPPING, lw=0.8, ls=(0, (3, 2)), alpha=0.7)
    ax.set_xlim(1989, 2022)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Pettitt change-point year  $\hat\tau$")
    ax.set_ylabel("empirical CDF")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    ax.text(-0.06, 1.03, "c", transform=ax.transAxes, fontsize=12, fontweight="bold")


def main() -> None:
    apply_theme()
    master = pd.read_csv(MASTER_CSV)

    print("Loading per-year area ensemble...")
    area = _load_ensemble_area()
    print(f"  {len(area):,} glacier-year records from {area['glac_id'].nunique():,} glaciers.")

    fig = plt.figure(figsize=(10.5, 9.5), dpi=200)
    gs = fig.add_gridspec(3, 1, hspace=0.32, left=0.10, right=0.985, top=0.96, bottom=0.06)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    _draw_panel_a(ax_a, area)
    _draw_panel_b(ax_b, master)
    _draw_panel_c(ax_c, master)

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"\nsaved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
