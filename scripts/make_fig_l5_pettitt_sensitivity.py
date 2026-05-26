"""Supplementary figure — L5-only Pettitt change-point distribution.

Side-by-side histograms of per-glacier change-point years for
(a) the full record (1985–2024 L5+L7+L8+L9, from
    `glacier_resilience_metrics.csv:regime_shift_year`)
(b) the L5-dominated truncated record (1985–2010, from
    `pettitt_l5_only.csv:cp_year_l5`)

for each of the six classical-dynamics regions.

If the 2001–2003 cluster were a Landsat-7 SLC-failure (May 2003)
artefact, it should *appear at 2003* in the full record and
*disappear or shift to a different year* in the L5-only record.
What we expect from a real cryospheric shift instead is the cluster
to remain in roughly the same place but with reduced localisation
precision because Pettitt loses power to localise breaks in the
final ~30 % of a truncated series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
L5   = ROOT / "pettitt_l5_only.csv"
RES  = ROOT / "glacier_resilience_metrics.csv"
OUT_PDF = ROOT / "fig_l5_pettitt_sensitivity.pdf"
OUT_PNG = ROOT / "fig_l5_pettitt_sensitivity.png"

WONG_FULL = "#0072B2"   # blue   — full record
WONG_L5   = "#E69F00"   # orange — L5-only truncated record
TEXT_DIM  = "#444444"

CLASSICAL_DISPLAY = {
    "Greenland Periphery":      "Greenland Periph.",
    "Arctic Canada South":      "Arctic Canada S",
    "Arctic Canada North":      "Arctic Canada N",
    "Alaska":                   "Alaska",
    "Central Europe":           "European Alps",
    "Svalbard":                 "Svalbard",
}


def apply_theme() -> None:
    plt.rcParams.update({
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
        "xtick.color": TEXT_DIM,
        "ytick.color": TEXT_DIM,
    })


def main() -> None:
    apply_theme()
    l5  = pd.read_csv(L5)
    res = pd.read_csv(RES, usecols=["glac_id", "glacier_region",
                                      "regime_shift_year", "regime_shift_p"])
    df = l5.merge(res, on="glac_id", how="inner", suffixes=("", "_full"))

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.3), dpi=160,
                              sharex=True, sharey=False)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.91,
                         bottom=0.10, wspace=0.22, hspace=0.32)

    bin_edges = np.arange(1985, 2026, 1)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    for ax, (region, display) in zip(axes.flat, CLASSICAL_DISPLAY.items()):
        sub = df[df["glacier_region"] == region]
        # Significance filter for both
        full_sig = sub[sub["regime_shift_p"] < 0.05]
        l5_sig   = sub[sub["cp_p_l5"] < 0.05]

        h_full, _ = np.histogram(full_sig["regime_shift_year"].dropna(),
                                  bins=bin_edges)
        h_l5,   _ = np.histogram(l5_sig["cp_year_l5"].dropna(),
                                  bins=bin_edges)
        # Convert to fraction-of-significant-glaciers (densitised)
        h_full_n = h_full / max(h_full.sum(), 1)
        h_l5_n   = h_l5   / max(h_l5.sum(), 1)

        ax.bar(bin_centres - 0.18, h_full_n, width=0.35, color=WONG_FULL,
                alpha=0.75, edgecolor="none", label="full 1985-2024")
        ax.bar(bin_centres + 0.18, h_l5_n,  width=0.35, color=WONG_L5,
                alpha=0.75, edgecolor="none",
                label=r"L5-only $\leq 2010$")
        # SLC-failure event line
        ax.axvline(2003.4, color="#888", lw=0.6, ls=(0, (3, 2)), zorder=1)
        # 2001-2003 window shading
        ax.axvspan(1999, 2005, color="#eeeeee", zorder=0)

        ax.set_xlim(1985, 2024)
        ax.set_ylabel("fraction of significant glaciers",
                       fontsize=8.5)
        ax.set_title(f"{display}   "
                      f"(n full = {len(full_sig):,},  "
                      f"L5 = {len(l5_sig):,})",
                      fontsize=9.5)
        ax.tick_params(axis="x", which="both", bottom=True)

    # Shared x label
    fig.text(0.5, 0.025, "Pettitt change-point year", ha="center",
              fontsize=10.5, color=TEXT_DIM)

    # Legend at the top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
                bbox_to_anchor=(0.5, 0.995), frameon=False, ncol=2,
                fontsize=9.5, columnspacing=2.6)

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
