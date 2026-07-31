"""WP8 — Hugonnet cross-validation of per-glacier resilience metrics.

For each of the 17 Hugonnet-matched named glaciers (Columbia, Aletsch,
Vatnajökull, …) we find the corresponding entry in our resilience metrics
table by lat/lon proximity and test:

  Does the per-glacier ΔAR1 (CSD signature) correlate with the
  independent geodetic mass-balance dmdtda anomaly from Hugonnet 2021?

This is a small sample (n = 17) but reviewer-defensible: it rules out
the criticism that the CSD signal is an NDSI / Landsat coverage
artifact.  If a glacier with strong CSD shows independently confirmed
high mass loss in Hugonnet's altimetry+ASTER product, then the AR1
trajectory is dynamically meaningful, not a sensor curiosity.

Output:
    glacier_outputs/paper/wp8_hugonnet_resilience.csv
    glacier_outputs/paper/wp8_hugonnet_validation.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
HUG = ROOT / "hugonnet_validation_table.csv"
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "wp8_hugonnet_resilience.csv"
OUT_PDF = ROOT / "wp8_hugonnet_validation.pdf"
OUT_PNG = ROOT / "wp8_hugonnet_validation.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
TEXT = "#111111"
TEXT_DIM = "#444444"

CLASSICAL_REGIONS = {
    "Greenland Periphery",
    "Arctic Canada South",
    "Arctic Canada North",
    "Southern Andes",
    "Central Europe",
    "Alaska",
    "Svalbard",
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
            "axes.edgecolor": TEXT_DIM,
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def nearest_glacier(lat, lon, df):
    """Return the resilience-metrics row closest to (lat, lon)."""
    d2 = (df["lat"] - lat) ** 2 + (df["lon"] - lon) ** 2
    idx = int(d2.idxmin())
    return df.loc[idx], float(np.sqrt(d2.min()) * 111)  # rough km


def main():
    apply_theme()

    hug = pd.read_csv(HUG)
    assert_unique(hug, context="wp8_validation hugonnet")
    res = pd.read_csv(RES).dropna(subset=["lat", "lon"]).reset_index(drop=True)
    assert_unique(res, context="wp8_validation metrics")
    print(f"Hugonnet glaciers: {len(hug)}")
    print(f"Resilience metrics: {len(res):,}")

    rows = []
    for _, h in hug.iterrows():
        nearest, dist_km = nearest_glacier(h["lat"], h["lon"], res)
        rows.append(
            {
                "name": h["glacier_name"],
                "lat": h["lat"],
                "lon": h["lon"],
                "hugonnet_dmdtda": h["hugonnet_dmdtda_m_we_yr"],
                "hugonnet_err": h["hugonnet_dmdtda_err"],
                "match_dist_km": dist_km,
                "glac_id": nearest["glac_id"],
                "region": nearest["glacier_region"],
                "delta_ar1": nearest["delta_ar1"],
                "delta_rho": nearest["delta_rho"],
                "ar1_tau": nearest["ar1_kendall_tau"],
                "ar1_p": nearest["ar1_kendall_p"],
                "frac_loss": nearest["frac_loss"],
                "is_classical": nearest["glacier_region"] in CLASSICAL_REGIONS,
            }
        )
    matched = pd.DataFrame(rows)
    matched.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}")
    pd.set_option("display.width", 180)
    pd.set_option("display.max_columns", 20)
    print(
        matched[
            [
                "name",
                "region",
                "hugonnet_dmdtda",
                "delta_ar1",
                "ar1_tau",
                "match_dist_km",
                "is_classical",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    # Drop matches > 30 km — those are bad alignments
    valid = matched.dropna(subset=["delta_ar1", "hugonnet_dmdtda"])
    valid = valid[valid["match_dist_km"] < 30]
    print(f"\nValid matches (< 30 km): {len(valid)}")

    # Correlation tests
    if len(valid) >= 8:
        rho_ar1, p_ar1 = stats.spearmanr(valid.delta_ar1, valid.hugonnet_dmdtda)
        rho_tau, p_tau = stats.spearmanr(valid.ar1_tau, valid.hugonnet_dmdtda)
        rho_loss, p_loss = stats.spearmanr(valid.frac_loss, valid.hugonnet_dmdtda)
        print(f"\nSpearman(ΔAR1, Hugonnet dmdtda)      = {rho_ar1:+.3f}  (p = {p_ar1:.3f})")
        print(f"Spearman(τ_AR1,  Hugonnet dmdtda)      = {rho_tau:+.3f}  (p = {p_tau:.3f})")
        print(f"Spearman(frac_loss, Hugonnet dmdtda) = {rho_loss:+.3f}  (p = {p_loss:.3f})")
        print(
            "\nExpected sign: more negative dmdtda (more mass loss) should "
            "associate with more positive ΔAR1 (more CSD), i.e. ρ should be NEGATIVE."
        )

    # ── Figure: two-panel cross-validation ───────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), dpi=160)
    plt.subplots_adjust(left=0.08, right=0.985, top=0.92, bottom=0.16, wspace=0.30)

    for ax, x_col, x_label in [
        (axes[0], "delta_ar1", "ΔAR1 (per-glacier CSD signature)"),
        (axes[1], "ar1_tau", "Kendall τ on rolling AR1   (Boers 2021)"),
    ]:
        for is_classical, marker, color, lbl in [
            (True, "^", CLASSICAL, "classical-dynamics region"),
            (False, "s", BUFFERED, "dynamically-buffered region"),
        ]:
            sub = valid[valid["is_classical"] == is_classical]
            if sub.empty:
                continue
            ax.errorbar(
                sub[x_col],
                sub["hugonnet_dmdtda"],
                yerr=sub["hugonnet_err"].abs(),
                fmt="none",
                ecolor="#bbb",
                elinewidth=0.7,
                capsize=2,
                zorder=3,
            )
            ax.scatter(
                sub[x_col],
                sub["hugonnet_dmdtda"],
                marker=marker,
                s=90,
                c=color,
                edgecolors="white",
                linewidths=1.0,
                label=lbl,
                zorder=4,
            )
        ax.axhline(0, color="#888", lw=0.5)
        ax.axvline(0, color="#888", lw=0.5)
        ax.set_xlabel(x_label, fontsize=9)
        ax.set_ylabel("Hugonnet 2021  dmdt/da   (m w.e. yr⁻¹)", fontsize=9)

        if len(valid) >= 8:
            rho, p = stats.spearmanr(valid[x_col], valid["hugonnet_dmdtda"])
            ax.text(
                0.04,
                0.04,
                f"Spearman = {rho:+.2f}\n p = {p:.3f}\n n = {len(valid)}",
                transform=ax.transAxes,
                fontsize=8,
                color=TEXT_DIM,
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ddd", lw=0.4),
            )

    axes[0].text(
        -0.15,
        1.04,
        "a",
        transform=axes[0].transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    axes[1].text(
        -0.15,
        1.04,
        "b",
        transform=axes[1].transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=CLASSICAL,
            markeredgecolor="white",
            markersize=10,
            label="classical-dynamics region",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=BUFFERED,
            markeredgecolor="white",
            markersize=10,
            label="dynamically-buffered region",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        ncol=2,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=1.2,
        handletextpad=0.5,
        columnspacing=2.0,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"\nsaved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
