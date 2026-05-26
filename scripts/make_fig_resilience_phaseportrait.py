"""Fig 2 — the dynamical signature of cryospheric resilience loss.

Nature-Communications redesign.  Three panels share a single visual
language:

    classical-dynamics regions   →  blue   (Wong #0072B2)
    dynamically-buffered regions →  orange (Wong #E69F00)

Each region is also assigned its own marker shape so a colour-blind
reader still resolves the twelve points.  No text labels anywhere
inside the panels; every interpretive cue lives in the caption or the
side legend.

Panels
------
    a   joint phase portrait — every glacier as a hexbin density, with
        regional medians overplotted as shape-coded markers and 1σ
        covariance ellipses.  The approach-to-tipping quadrant
        (ΔAR1 > 0, Δρ < 0) is shaded.
    b   forest plot of the per-region H1 effect size, Spearman
        (ΔAR1, fractional area loss), with bootstrap 95 % CI.
    c   empirical CDF of the per-glacier Pettitt regime-shift year,
        per region; the 2001-2003 NH-wide cliff is shaded.

Run:    python3 scripts/make_fig_resilience_phaseportrait.py
Output: glacier_outputs/paper/fig_resilience_phaseportrait.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_PDF = ROOT / "fig_resilience_phaseportrait.pdf"
OUT_PNG = ROOT / "fig_resilience_phaseportrait.png"

# Wong 2011 palette — colour-blind safe.
CLASSICAL = "#0072B2"  # blue
BUFFERED = "#E69F00"  # orange
TEXT = "#111111"
TEXT_DIM = "#444444"
GRID = "#DDDDDD"

# Region → (display name, regime, marker)
# All twelve markers are unique so colour-blind readers resolve them.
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
            "font.size": 8.5,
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
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
        }
    )


def color_for(regime):
    return CLASSICAL if regime == "classical" else BUFFERED


def bootstrap_spearman_ci(x, y, n_boot=500, ci=0.95, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    rs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        rs[i] = stats.spearmanr(x[idx], y[idx]).correlation
    return (
        float(np.percentile(rs, (1 - ci) / 2 * 100)),
        float(np.percentile(rs, (1 + ci) / 2 * 100)),
    )


def ellipse_1sigma(ax, x, y, color):
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    width, height = 2 * np.sqrt(np.maximum(vals, 0))
    e = mpatches.Ellipse(
        (np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        lw=1.2,
        alpha=0.75,
        zorder=5,
    )
    ax.add_patch(e)


def main():
    apply_theme()
    df_all = pd.read_csv(RES)
    df = df_all[
        df_all.delta_ar1.notna() & df_all.delta_rho.notna() & df_all.frac_loss.between(-0.1, 1.0)
    ]
    print(f"Loaded {len(df):,} glaciers with full resilience metrics")

    # ── Layout ────────────────────────────────────────────────────
    # Use three separate sub-gridspecs so panel b's y-axis tick labels
    # (long region names) get their own breathing room without colliding
    # with panel a's right-hand axis.
    fig = plt.figure(figsize=(13.0, 5.6), dpi=160)
    outer = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.0, 1.25, 1.10],
        wspace=0.90,
        left=0.055,
        right=0.83,
        top=0.95,
        bottom=0.18,
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[0, 2])

    # ── Panel (a) phase portrait — clean regional medians only ────
    # Show only the twelve regional medians as large, distinct,
    # colour-blind-safe markers.  The axis bounds are sized so that the
    # outermost centroid still has a > 1-marker-width margin from the
    # frame (otherwise the symbols get clipped).
    centroids = []
    for r in REGION_MAP:
        g = df[df.glacier_region == r]
        if len(g) < 80:
            continue
        centroids.append((r, g.delta_ar1.median(), g.delta_rho.median()))
    mx_extreme = max(abs(c[1]) for c in centroids)
    my_extreme = max(abs(c[2]) for c in centroids)
    pad = 0.06
    half = max(mx_extreme, my_extreme) + pad
    XLIM = (-half, half)
    YLIM = (-half, half)

    # Light approach-to-tipping quadrant fill
    ax_a.fill_betweenx([YLIM[0], 0], 0, XLIM[1], color=CLASSICAL, alpha=0.06, zorder=1)

    # Crosshair through origin
    ax_a.axhline(0, color="#888", lw=0.5, zorder=2)
    ax_a.axvline(0, color="#888", lw=0.5, zorder=2)

    # Per-region centroid markers
    for r, mx, my in centroids:
        name, regime, marker = REGION_MAP[r]
        c = color_for(regime)
        ax_a.scatter(
            mx,
            my,
            marker=marker,
            s=180,
            c=c,
            edgecolors="white",
            linewidths=1.6,
            zorder=7,
            clip_on=False,
        )

    # Symmetric tick layout, computed so 0 always appears
    tick_step = 0.10 if half > 0.18 else 0.05
    ticks = np.arange(
        -np.floor(half / tick_step) * tick_step,
        np.floor(half / tick_step) * tick_step + 1e-9,
        tick_step,
    )
    ax_a.set_xlim(*XLIM)
    ax_a.set_ylim(*YLIM)
    ax_a.set_xticks(ticks)
    ax_a.set_yticks(ticks)
    ax_a.set_xticklabels([f"{t:.2f}" for t in ticks], fontsize=7.5)
    ax_a.set_yticklabels([f"{t:.2f}" for t in ticks], fontsize=7.5)
    ax_a.set_xlabel("ΔAR1   (critical slowing down)", fontsize=9)
    ax_a.set_ylabel("Δρ   (climate decoupling)", fontsize=9)
    ax_a.text(
        -0.13,
        1.02,
        "a",
        transform=ax_a.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # ── Panel (b) forest plot ─────────────────────────────────────
    rows = []
    for r in REGION_MAP:
        g = df[df.glacier_region == r]
        if len(g) < 50:
            continue
        rho, p = stats.spearmanr(g.delta_ar1, g.frac_loss)
        lo, hi = bootstrap_spearman_ci(g.delta_ar1.values, g.frac_loss.values, seed=42)
        rows.append(
            dict(
                region=r,
                name=REGION_MAP[r][0],
                regime=REGION_MAP[r][1],
                marker=REGION_MAP[r][2],
                n=len(g),
                rho=rho,
                lo=lo,
                hi=hi,
                p=p,
            )
        )
    forest = pd.DataFrame(rows).sort_values("rho").reset_index(drop=True)

    y = np.arange(len(forest))
    for yi, row in forest.iterrows():
        c = color_for(row.regime)
        ax_b.plot(
            [row.lo, row.hi], [yi, yi], color=c, lw=1.0, alpha=0.6, solid_capstyle="butt", zorder=3
        )
        ax_b.scatter(
            row.rho, yi, marker=row.marker, s=85, c=c, edgecolors="white", linewidths=0.9, zorder=4
        )

    ax_b.axvline(0, color="#888", lw=0.5, zorder=2)
    ax_b.set_yticks(y)
    # Name + count combined in the tick label — single column, no clash.
    ax_b.set_yticklabels(
        [f"{row['name']}   ({row.n:,})" for _, row in forest.iterrows()],
        fontsize=8,
    )
    # Significance stars placed at the right margin in axes coords so they
    # never overlap the data points themselves.
    # get_yaxis_transform() blends axes-x with data-y, so use yi directly.
    for yi, row in forest.iterrows():
        tag = "***" if row.p < 1e-3 else ("**" if row.p < 1e-2 else ("*" if row.p < 0.05 else ""))
        if tag:
            ax_b.text(
                1.02,
                yi,
                tag,
                transform=ax_b.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=8.5,
                color=TEXT_DIM,
            )
    ax_b.set_xlabel("Spearman(ΔAR1, fractional loss)", fontsize=9)
    ax_b.set_xlim(-0.20, 0.40)
    ax_b.set_xticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax_b.tick_params(axis="y", length=0, pad=4)
    ax_b.text(
        -0.43,
        1.02,
        "b",
        transform=ax_b.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # ── Panel (c) regime-shift CDF ────────────────────────────────
    # Each region's CDF carries its own marker so the lines are visually
    # distinguishable — six markers sampled along the curve.  Colour
    # encodes regime (classical blue, buffered orange) and linestyle is a
    # third redundant channel (solid vs dashed).
    rs = df_all[(df_all.regime_shift_year > 1985) & (df_all.regime_shift_p < 0.10)]
    handles = []
    for r in REGION_MAP:
        g = rs[rs.glacier_region == r]
        if len(g) < 50:
            continue
        name, regime, marker = REGION_MAP[r]
        c = color_for(regime)
        ls = "-" if regime == "classical" else "--"
        lw = 1.3 if regime == "classical" else 1.0
        yrs = np.sort(g.regime_shift_year.values)
        cdf = np.arange(1, len(yrs) + 1) / len(yrs)
        # Sample 6 evenly-spaced points along the CDF for marker placement
        n_marks = 6
        idx_marks = np.linspace(2, len(yrs) - 1, n_marks).astype(int)
        ax_c.plot(
            yrs,
            cdf,
            color=c,
            lw=lw,
            linestyle=ls,
            alpha=0.85,
            marker=marker,
            markevery=list(idx_marks),
            markersize=5.5,
            markerfacecolor=c,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=4 if regime == "classical" else 3,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                color=c,
                lw=lw,
                linestyle=ls,
                marker=marker,
                markersize=6,
                markerfacecolor=c,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=name,
            )
        )

    ax_c.axvspan(2001, 2003, color="#888", alpha=0.10, zorder=1)
    ax_c.set_xlim(1990, 2020)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("Pettitt regime-shift year", fontsize=9)
    ax_c.set_ylabel("cumulative fraction of glaciers", fontsize=9)
    ax_c.text(
        -0.12,
        1.02,
        "c",
        transform=ax_c.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # Legend outside the axes, to the right of panel c, single column.
    leg = ax_c.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.04, 0.5),
        frameon=False,
        fontsize=7.2,
        handlelength=2.4,
        handletextpad=0.6,
        labelspacing=0.55,
        labelcolor=TEXT,
    )

    # ── Cross-panel classical/buffered key (compact strip, very bottom) ─
    # Far enough below the x-axis labels of panels b/c that no overlap is
    # possible at the standard text size we use.
    swatch_handles = [
        Line2D([0], [0], color=CLASSICAL, lw=2.6, label="classical-dynamics region"),
        Line2D(
            [0], [0], color=BUFFERED, lw=2.6, linestyle="--", label="dynamically-buffered region"
        ),
    ]
    fig.legend(
        handles=swatch_handles,
        loc="lower left",
        bbox_to_anchor=(0.055, 0.0),
        frameon=False,
        ncol=2,
        fontsize=9,
        labelcolor=TEXT,
        handlelength=2.6,
        handletextpad=0.6,
        columnspacing=2.4,
    )

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"saved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
