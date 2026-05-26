"""Fig 4 — spatial coherence of detrended glacier-area residuals.

Two panels:

    a   Forest plot of regional median ΔCoherence (90 % bootstrap CI),
        ordered low → high.  Shape + Wong colour redundancy.
    b   Cumulative distribution of per-glacier ΔCoherence by region,
        showing how the Alps + Caucasus distribute mostly above zero
        (synchronising) while every other region is shifted left.

Encoding
--------
    classical-dynamics regions  →  Wong blue   #0072B2  filled marker
    dynamically-buffered region →  Wong orange #E69F00  hollow marker
    Significance stars at the right margin (bootstrap p < 0.05 vs 0).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
SRC = ROOT / "wp5_spatial_coherence.csv"
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_PDF = ROOT / "fig_spatial_coherence.pdf"
OUT_PNG = ROOT / "fig_spatial_coherence.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TEXT = "#111111"
TEXT_DIM = "#444444"
GRID = "#DDDDDD"

REGION_MAP = {
    "Greenland Periphery": ("Greenland Periph.", "classical", "^"),
    "Arctic Canada South": ("Arctic Canada S", "classical", ">"),
    "Arctic Canada North": ("Arctic Canada N", "classical", "v"),
    "Southern Andes": ("Southern Andes", "classical", "<"),
    "Central Europe": ("European Alps", "classical", "*"),
    "Alaska": ("Alaska", "classical", "o"),
    "Svalbard": ("Svalbard", "classical", "h"),
    "Central Asia": ("Central Asia", "buffered", "s"),
    "Low Latitudes": ("Tropical Andes", "buffered", "D"),
    "Scandinavia": ("Scandinavia", "buffered", "p"),
    "Caucasus and Middle East": ("Caucasus", "buffered", "P"),
    "South Asia East": ("Himalaya", "buffered", "X"),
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
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
        }
    )


def boot_median_ci(x: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    if n < 4:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(x[idx], axis=1)
    return float(np.median(x)), float(np.quantile(meds, 0.05)), float(np.quantile(meds, 0.95))


def main() -> None:
    apply_theme()

    coh = pd.read_csv(SRC).dropna(subset=["delta_coherence"])
    meta = pd.read_csv(RES, usecols=["glac_id", "glacier_region"])
    coh = coh.merge(meta, on="glac_id", how="left").dropna(subset=["glacier_region"])

    rows = []
    for r, (name, regime, marker) in REGION_MAP.items():
        sub = coh[coh.glacier_region == r]
        if len(sub) < 50:
            continue
        med, lo, hi = boot_median_ci(sub.delta_coherence.values)
        # Sign test: how many > 0 vs n / 2
        n_pos = int((sub.delta_coherence > 0).sum())
        n = len(sub)
        # Two-sided binomial p-value for median ≠ 0
        try:
            p = stats.binomtest(n_pos, n, 0.5).pvalue
        except AttributeError:
            p = stats.binom_test(n_pos, n, 0.5)
        rows.append(
            dict(
                region=r,
                name=name,
                regime=regime,
                marker=marker,
                n=n,
                med=med,
                lo=lo,
                hi=hi,
                p=p,
            )
        )
    forest = pd.DataFrame(rows).sort_values("med").reset_index(drop=True)

    # ── Figure layout ─────────────────────────────────────────────
    fig = plt.figure(figsize=(11.0, 5.0), dpi=160)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.05], wspace=0.40, left=0.08, right=0.985, top=0.90, bottom=0.14
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Panel (a) — forest plot
    y = np.arange(len(forest))
    for yi, row in forest.iterrows():
        c = CLASSICAL if row.regime == "classical" else BUFFERED
        ax_a.plot(
            [row.lo, row.hi], [yi, yi], color=c, lw=1.0, alpha=0.6, solid_capstyle="butt", zorder=3
        )
        ax_a.scatter(
            row.med, yi, marker=row.marker, s=85, c=c, edgecolors="white", linewidths=0.9, zorder=4
        )
    ax_a.axvline(0, color="#888", lw=0.5, zorder=2)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(
        [f"{r['name']}   ({r.n:,})" for _, r in forest.iterrows()],
        fontsize=8.5,
    )
    for yi, row in forest.iterrows():
        tag = "***" if row.p < 1e-3 else ("**" if row.p < 1e-2 else ("*" if row.p < 0.05 else ""))
        if tag:
            ax_a.text(
                1.02,
                yi,
                tag,
                transform=ax_a.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=8.5,
                color=TEXT_DIM,
            )
    ax_a.set_xlabel("ΔCoherence  (late 17 yr  −  early 17 yr)", fontsize=9.5)
    ax_a.set_xlim(-0.35, 0.20)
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

    # Panel (b) — CDF per region
    grid = np.linspace(-0.6, 0.4, 401)
    for _, row in forest.iterrows():
        sub = coh[coh.glacier_region == row.region]
        x = np.sort(sub.delta_coherence.values)
        cdf = np.arange(1, len(x) + 1) / len(x)
        c = CLASSICAL if row.regime == "classical" else BUFFERED
        ls = "-" if row.regime == "classical" else (0, (5, 2))
        # Sample 6 markers evenly along curve
        idx = np.linspace(0, len(x) - 1, 6, dtype=int)
        ax_b.plot(
            x,
            cdf,
            color=c,
            lw=1.1,
            linestyle=ls,
            marker=row.marker,
            markevery=list(idx),
            markerfacecolor=c,
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=6,
            label=row["name"],
            zorder=3,
        )
    ax_b.axvline(0, color="#888", lw=0.5, zorder=2)
    ax_b.set_xlim(-0.6, 0.4)
    ax_b.set_ylim(0, 1)
    ax_b.set_xlabel("ΔCoherence (per glacier)", fontsize=9.5)
    ax_b.set_ylabel("cumulative fraction of glaciers", fontsize=9.5)
    ax_b.text(
        -0.18,
        1.04,
        "b",
        transform=ax_b.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax_b.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=7.5,
        labelcolor=TEXT_DIM,
        handlelength=2.4,
        handletextpad=0.5,
        ncol=1,
    )

    # Shared classical/buffered legend strip at the top
    handles = [
        Patch(
            facecolor=CLASSICAL, edgecolor=CLASSICAL, alpha=0.85, label="classical-dynamics region"
        ),
        Patch(
            facecolor=BUFFERED, edgecolor=BUFFERED, alpha=0.85, label="dynamically-buffered region"
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#888",
            lw=0,
            markersize=6,
            label="median (90 % bootstrap CI)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        frameon=False,
        ncol=3,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=2.4,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
