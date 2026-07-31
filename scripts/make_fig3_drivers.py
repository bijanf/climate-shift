"""RETIRED. This script produced the deleted R3 figure (paper/figures/fig3_drivers.pdf); it is retained only for provenance and is no longer part of the build.

Figure 3 — what drives area change: geometry, not local warming.

Panels (Science Advances full width, 18.4 cm):
    A   Standardised coefficients of the pooled retreat-rate model
        (nc_paper multivariate, standardize=True): log area dwarfs the
        local warming rate; region fixed effects shown as context.
    B   Fractional area change rate (% per yr) vs glacier area, binned
        medians with IQR whiskers (log-area bins).
    C   Fractional area change rate vs local warming rate, identical
        layout and bin count to B — the flat gradient is the contrast.
    D   Attribution ladder for the two tropical/subtropical regions:
        rho(T, retreat) univariate, after geometry+precipitation
        controls, and after adding ERA5 surface-energy-balance trends
        (radiation, humidity). The apparent temperature signal in the
        Low Latitudes disappears under SEB controls.

Output: paper/figures/fig3_drivers.pdf (+ .caption_numbers.json)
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
    GRAY_LINE,
    ORANGE,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
SUMMARY = PAPER / "nc_paper_summary.json"
COMBINED = PAPER / "global_results_combined.csv"
MULTI = PAPER / "multipathway/per_region_multipathway_table.csv"
MULTI_SEB = PAPER / "era5_seb/per_region_multipathway_with_seb_table.csv"
OUT_PDF = ROOT / "paper/figures/fig3_drivers.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig3_drivers.caption_numbers.json"

N_BINS = 10
LADDER_REGIONS = [("Low Latitudes", BLUE), ("Southern Andes", ORANGE)]


def pretty(term: str) -> str:
    if term == "log_area":
        return "log glacier area"
    if term == "warming_rate_c_per_decade":
        return "local warming rate"
    if term.startswith("region_"):
        return term.removeprefix("region_").replace("Arctic Canada", "Arctic Can.")
    if term.startswith("terminus_"):
        return term.removeprefix("terminus_") + " terminus"
    return term


def draw_coefficients(ax) -> dict:
    coefs = json.loads(SUMMARY.read_text())["multivariate"]["coefficients"]
    rows = []
    for term, entry in coefs.items():
        if term == "(intercept)" or "se" not in entry:
            continue
        rows.append(
            {
                "term": term,
                "beta": entry["beta"],
                "se": entry["se"],
                "main": term in ("log_area", "warming_rate_c_per_decade"),
            }
        )
    table = pd.DataFrame(rows).sort_values("beta").reset_index(drop=True)

    ys = np.arange(len(table))
    for _, r in table.iterrows():
        color = VERMILLION if r["term"] == "log_area" else (
            BLUE if r["term"] == "warming_rate_c_per_decade" else GRAY_LINE
        )
        i = table.index[table["term"] == r["term"]][0]
        ax.hlines(i, r["beta"] - 1.96 * r["se"], r["beta"] + 1.96 * r["se"],
                  color=color, lw=0.9 if r["main"] else 0.6, zorder=3)
        ax.plot(r["beta"], i, "o", color=color, ms=3.0 if r["main"] else 2.0,
                mfc="white" if r["main"] else color, mew=0.8, zorder=4)
    ax.axvline(0, color=GRAY_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([pretty(t) for t in table["term"]])
    ax.set_xlabel("Standardised coefficient (retreat-rate model)")
    ax.tick_params(axis="y", length=0)
    beta = {r["term"]: r["beta"] for _, r in table.iterrows()}
    return {
        "beta_log_area": beta.get("log_area"),
        "beta_warming": beta.get("warming_rate_c_per_decade"),
        "ratio": abs(beta.get("log_area", np.nan) / beta.get("warming_rate_c_per_decade", np.nan)),
    }


def binned_medians(x: np.ndarray, y: np.ndarray, n_bins: int):
    edges = np.percentile(x, np.linspace(2, 98, n_bins + 1))
    edges = np.unique(edges)
    out = []
    for i in range(len(edges) - 1):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() >= 50:
            q1, q2, q3 = np.percentile(y[m], [25, 50, 75])
            out.append((np.median(x[m]), q1, q2, q3, int(m.sum())))
    return np.array(out)


def draw_binned(ax, x, y, xlabel, log_x=False, color=BLUE):
    b = binned_medians(np.log10(x) if log_x else x, y, N_BINS)
    cx = 10 ** b[:, 0] if log_x else b[:, 0]
    ax.vlines(cx, b[:, 1], b[:, 3], color=color, lw=0.8, alpha=0.6, zorder=3)
    ax.plot(cx, b[:, 2], "o-", color=color, ms=2.8, lw=1.0, mfc="white",
            mew=0.8, zorder=4)
    if log_x:
        ax.set_xscale("log")
    ax.axhline(0, color=GRAY_EDGE, lw=0.5, ls=(0, (3, 2)), zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Area change rate (% yr$^{-1}$)")
    return b


def draw_ladder(ax) -> dict:
    multi = pd.read_csv(MULTI).set_index("region")
    seb = pd.read_csv(MULTI_SEB).set_index("region")
    stages = ["Univariate", "+ geometry,\nprecipitation", "+ SEB trends\n(radiation, humidity)"]
    meta = {}
    for region, color in LADDER_REGIONS:
        vals = [
            multi.loc[region, "univariate_rho"],
            multi.loc[region, "partial_rho_T_given_controls"],
            seb.loc[region, "partial_rho_T_given_controls"],
        ]
        ax.plot(range(3), vals, "o-", color=color, ms=3.2, lw=1.1,
                mfc="white", mew=0.9, label=region, zorder=4)
        meta[region] = dict(zip(("univariate", "controls", "seb"), map(float, vals)))
    ax.axhline(0, color=GRAY_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(stages)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylabel(r"$\rho$(warming, retreat)")
    ax.legend(loc="upper right")
    return meta


def main() -> int:
    df = pd.read_csv(COMBINED, low_memory=False)
    assert_unique(df, context="fig3 combined")
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    sub = df.dropna(subset=["frac_rate_pct_yr", "db_area_km2", "warming_rate_c_per_decade"])
    sub = sub[np.isfinite(sub["frac_rate_pct_yr"])]
    # Robust y-clip for binning displays only
    ylo, yhi = np.percentile(sub["frac_rate_pct_yr"], [1, 99])
    sub = sub[(sub["frac_rate_pct_yr"] >= ylo) & (sub["frac_rate_pct_yr"] <= yhi)]
    print(f"binned panels: {len(sub):,} glaciers")

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 6.4))
    gs = fig.add_gridspec(
        3, 2, width_ratios=[1.1, 1.0], hspace=0.55, wspace=0.42,
        left=0.17, right=0.98, top=0.97, bottom=0.08,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, 1])

    coef_meta = draw_coefficients(ax_a)
    b_area = draw_binned(
        ax_b, sub["db_area_km2"].to_numpy(), sub["frac_rate_pct_yr"].to_numpy(),
        xlabel="Glacier area (km$^2$)", log_x=True, color=VERMILLION,
    )
    b_warm = draw_binned(
        ax_c, sub["warming_rate_c_per_decade"].to_numpy(),
        sub["frac_rate_pct_yr"].to_numpy(),
        xlabel="Local warming rate (°C decade$^{-1}$)", color=BLUE,
    )
    ladder_meta = draw_ladder(ax_d)
    panel_label(ax_a, "A", x=-0.55)
    panel_label(ax_b, "B", x=-0.26)
    panel_label(ax_c, "C", x=-0.26)
    panel_label(ax_d, "D", x=-0.26)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)

    numbers = {
        **coef_meta,
        "binned_area_gradient": b_area[:, 2].tolist(),
        "binned_warming_gradient": b_warm[:, 2].tolist(),
        "n_binned": int(len(sub)),
        "ladder": ladder_meta,
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_PDF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
