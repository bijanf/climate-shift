"""Fig 2 — empirical regime-dichotomy signature in (delta_T, A_rel) space.

Places ~20,888 mountain glaciers on the (40-yr warming, surviving
area) plane and shows that the regime classification
(classical-dynamics vs dynamically-buffered) corresponds to two
empirically distinct retreat populations.

Earlier versions of this script overlaid the canonical Z-fold normal
form T(A) = A - A^3/3 from Fig 1c as a guide curve with affine
rescaling of the axes.  That overlay was scientifically dishonest:
the rescaling constants were not data-derived, the marked "fold
edges" had no quantitative correspondence to anything in the
empirical data, and a generalist reader could mistake the schematic
positions for tipping predictions.  The overlay has been removed.
The only curve drawn through the data is now the empirical per-bin
median of A_rel as a function of delta_T (0.2-K bins, n >= 30 per
bin).

Panels
------
    a   2-D scatter of every glacier in (delta_T, A_rel) space.
        Regional centroids are plotted as large labelled markers,
        colored by regime.  An empirical 0.2-K-binned median curve
        (16-84 % envelope shaded) is drawn through the cloud so the
        reader can see the average global response.

    b   Regime-conditional retreat distributions.  Vertical KDE
        columns show the per-glacier A_rel distribution conditional
        on regime (classical n~15,800; buffered n~4,500).  Sample
        sizes and test statistics are reported in the caption.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from glacier_toolkit.analyze.zfold import (
    load_master_table,
)

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
OUT_PDF = ROOT / "fig_zfold_empirical.pdf"
OUT_PNG = ROOT / "fig_zfold_empirical.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
TEXT = "#111111"
TEXT_DIM = "#444444"
GRID = "#DDDDDD"

# Affine mapping from theoretical Z-fold to empirical plane.
T_OFFSET, T_SCALE = 1.05, 0.975


def _A_map(A_theta: np.ndarray) -> np.ndarray:
    """Sigmoid map A_theta -> A_rel in (0, 1) preserving Z-fold topology."""
    return 1.0 / (1.0 + np.exp(-A_theta))


# Region display labels + manual offsets to space out the centroid labels.
# Offsets are in display-space (data units), tuned visually.
# Only the storytelling regions are labelled in-plot.  Unlabelled
# regions still get a centroid marker so the regime split is visible
# globally.
REGION_LABEL = {
    "Svalbard": ("Svalbard", (0.20, 0.18)),
    "Central Asia": ("Central Asia", (0.20, 0.10)),
    "Low Latitudes": ("Tropical Andes", (0.20, -0.04)),
    "Southern Andes": ("S. Andes", (0.20, -0.10)),
    "Caucasus and Middle East": ("Caucasus", (0.20, 0.18)),
    "Central Europe": ("European Alps", (0.20, -0.22)),
    "Greenland Periphery": ("Greenland Periph.", (0.20, -0.10)),
    "Alaska": ("Alaska", (0.20, -0.18)),
}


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


def _draw_empirical_median_curve(ax, df: pd.DataFrame) -> None:
    """Empirically-derived median A_rel as a function of delta_T, with
    16-84 % envelope.  Replaces the affinely-rescaled theoretical
    Z-fold overlay used earlier — that schematic had no empirical
    anchor in the (delta_T, A_rel) plane and is therefore omitted on
    scientific-honesty grounds.  Bins of width 0.20 K from 0.0 to
    2.6 K, with n >= 30 per bin required.
    """
    bins = np.arange(0.0, 2.81, 0.20)
    df2 = df.loc[(df["A_rel"] > 0) & (df["A_rel"] <= 2.0)].copy()
    df2["dT_bin"] = pd.cut(df2["delta_T"], bins=bins)
    g = (
        df2.groupby("dT_bin", observed=True)
        .agg(
            n=("A_rel", "size"),
            med=("A_rel", "median"),
            q16=("A_rel", lambda s: s.quantile(0.16)),
            q84=("A_rel", lambda s: s.quantile(0.84)),
            dT_mid=("delta_T", "median"),
        )
        .reset_index()
    )
    g = g.loc[g["n"] >= 30]
    if len(g) < 3:
        return
    ax.fill_between(g["dT_mid"], g["q16"], g["q84"], color=TEXT_DIM, alpha=0.10, lw=0, zorder=3)
    ax.plot(g["dT_mid"], g["med"], color=TEXT, lw=1.6, ls=(0, (5, 2)), alpha=0.85, zorder=4)


def _draw_panel_a(ax, df: pd.DataFrame) -> None:
    """Panel a — empirical cloud + theoretical Z-fold + regional centroids."""
    # Per-glacier scatter: color by regime, mute alpha so the cloud is light.
    is_after_tip = df["A_rel"] <= 0.15
    color = np.where(is_after_tip, TIPPING, np.where(df["is_classical"], CLASSICAL, BUFFERED))

    ax.scatter(df["delta_T"], df["A_rel"], s=2.0, c=color, alpha=0.08, linewidths=0, zorder=2)

    # Empirically-derived per-bin median curve.  Replaces the
    # affinely-rescaled theoretical Z-fold that an earlier version
    # of this figure overlaid — that schematic had no quantitative
    # correspondence to the empirical axes and so misrepresented
    # the data.
    _draw_empirical_median_curve(ax, df)

    # Regional centroids — median rather than mean to be robust.
    cent = (
        df.groupby("glacier_region")
        .agg(
            dT=("delta_T", "median"),
            Am=("A_rel", "median"),
            A_q25=("A_rel", lambda s: s.quantile(0.25)),
            A_q75=("A_rel", lambda s: s.quantile(0.75)),
            n=("glac_id", "size"),
            cls=("is_classical", "mean"),
        )
        .reset_index()
    )
    # Skip very small regions
    cent = cent.loc[cent["n"] >= 200]

    for _, row in cent.iterrows():
        reg = row["glacier_region"]
        regime_classical = row["cls"] >= 0.5
        c = CLASSICAL if regime_classical else BUFFERED

        # All regions get a centroid marker.  Unlabelled regions are
        # plotted slightly smaller so the storytelling ones stand out.
        labelled = reg in REGION_LABEL
        size = 150 if labelled else 75

        # Error bar (IQR in A_rel direction)
        ax.plot(
            [row["dT"], row["dT"]],
            [row["A_q25"], row["A_q75"]],
            color=c,
            lw=1.1 if labelled else 0.7,
            alpha=0.5,
            zorder=6,
        )
        # Centroid marker
        ax.scatter(row["dT"], row["Am"], s=size, c=c, edgecolors="white", linewidths=1.4, zorder=7)

        if not labelled:
            continue
        label, (dx, dy) = REGION_LABEL[reg]
        lx, ly = row["dT"] + dx, row["Am"] + dy
        ax.plot([row["dT"], lx], [row["Am"], ly], color=c, lw=0.55, alpha=0.7, zorder=6)
        ax.text(
            lx,
            ly,
            label,
            fontsize=8.5,
            color=c,
            weight="bold",
            ha="left" if dx > 0 else "right",
            va="center",
        )

    ax.set_xlim(-0.10, 2.75)
    ax.set_ylim(0.0, 1.32)
    ax.set_xlabel(r"40-yr warming  $\Delta T$  (K)", fontsize=10)
    ax.set_ylabel(r"surviving area  $A_{2024}/A_{1985}$", fontsize=10)
    ax.text(
        -0.05,
        1.03,
        "a",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=CLASSICAL,
            markersize=8,
            alpha=0.85,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label="classical-dynamics region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=BUFFERED,
            markersize=8,
            alpha=0.85,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label="dynamically-buffered region",
        ),
        Line2D([0], [0], color=TEXT, lw=1.6, ls=(0, (5, 2)), label="empirical median (0.2 K bins)"),
    ]
    # Legend lives at the figure-top strip (set by main()); panel a
    # returns its handles so main() can place a single shared legend.
    ax._panel_a_legend_handles = legend


def _draw_panel_b(ax, df: pd.DataFrame) -> dict:
    """Panel b — regime-conditional A_rel KDE columns.

    Extreme outliers (A_rel > 2) are measurement artefacts in tiny
    glaciers near the Landsat detection floor and are clipped before
    KDE; the clipping fraction is reported in stdout.
    """
    raw_cls = df.loc[df["is_classical"], "A_rel"].dropna().to_numpy()
    raw_buf = df.loc[~df["is_classical"], "A_rel"].dropna().to_numpy()
    CLIP = 2.0
    n_clip_cls = int((raw_cls > CLIP).sum())
    n_clip_buf = int((raw_buf > CLIP).sum())
    cls = raw_cls[raw_cls <= CLIP]
    buf = raw_buf[raw_buf <= CLIP]
    if n_clip_cls or n_clip_buf:
        print(
            f"[panel b] clipped A_rel > {CLIP}: "
            f"{n_clip_cls} classical ({n_clip_cls / len(raw_cls):.2%}), "
            f"{n_clip_buf} buffered ({n_clip_buf / len(raw_buf):.2%})"
        )

    y = np.linspace(0.0, 1.50, 280)
    k_cls = stats.gaussian_kde(cls, bw_method=0.18)
    k_buf = stats.gaussian_kde(buf, bw_method=0.18)
    d_cls = k_cls(y)
    d_cls /= d_cls.max()
    d_buf = k_buf(y)
    d_buf /= d_buf.max()

    base_cls, base_buf = 0.20, 0.70
    width = 0.42
    ax.fill_betweenx(y, base_cls, base_cls + width * d_cls, color=CLASSICAL, alpha=0.32, lw=0)
    ax.plot(base_cls + width * d_cls, y, color=CLASSICAL, lw=1.6)
    ax.fill_betweenx(y, base_buf, base_buf + width * d_buf, color=BUFFERED, alpha=0.32, lw=0)
    ax.plot(base_buf + width * d_buf, y, color=BUFFERED, lw=1.6)

    # Median markers
    m_cls = float(np.median(cls))
    m_buf = float(np.median(buf))
    ax.plot(
        [base_cls, base_cls + width * d_cls[np.abs(y - m_cls).argmin()]],
        [m_cls, m_cls],
        color=CLASSICAL,
        lw=2.0,
    )
    ax.plot(
        [base_buf, base_buf + width * d_buf[np.abs(y - m_buf).argmin()]],
        [m_buf, m_buf],
        color=BUFFERED,
        lw=2.0,
    )

    # Quartile (IQR) bars at left edge of each column
    q25_c, q75_c = np.quantile(cls, [0.25, 0.75])
    q25_b, q75_b = np.quantile(buf, [0.25, 0.75])
    ax.plot(
        [base_cls - 0.04, base_cls - 0.04],
        [q25_c, q75_c],
        color=CLASSICAL,
        lw=2.6,
        solid_capstyle="round",
    )
    ax.plot(
        [base_buf - 0.04, base_buf - 0.04],
        [q25_b, q75_b],
        color=BUFFERED,
        lw=2.6,
        solid_capstyle="round",
    )

    # Column headers — short regime labels only; sample sizes and
    # test statistics are reported in the caption per the
    # feedback_figures_no_text convention.
    ax.text(
        base_cls + width / 2,
        1.45,
        "classical-\ndynamics",
        ha="center",
        va="top",
        fontsize=8.5,
        color=CLASSICAL,
        weight="bold",
    )
    ax.text(
        base_buf + width / 2,
        1.45,
        "dynamically-\nbuffered",
        ha="center",
        va="top",
        fontsize=8.5,
        color=BUFFERED,
        weight="bold",
    )

    # Compute statistics for the diagnostics dict — not annotated on
    # the figure; the caption carries the numbers.
    ks = stats.ks_2samp(cls, buf)
    mw = stats.mannwhitneyu(cls, buf, alternative="two-sided")

    ax.set_xlim(0.05, 1.30)
    ax.set_ylim(0.0, 1.55)
    ax.set_xticks([])
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax.set_ylabel(r"surviving area  $A_{2024}/A_{1985}$", fontsize=10)
    ax.text(
        -0.04,
        1.03,
        "b",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    return {
        "n_cls": len(cls),
        "n_buf": len(buf),
        "median_cls": m_cls,
        "median_buf": m_buf,
        "iqr_cls": (float(q25_c), float(q75_c)),
        "iqr_buf": (float(q25_b), float(q75_b)),
        "ks_D": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "mw_U": float(mw.statistic),
        "mw_p": float(mw.pvalue),
    }


def main() -> None:
    apply_theme()
    df = load_master_table()
    print(f"\nLoaded master: {len(df):,} glaciers, {df['glacier_region'].nunique()} regions.")

    fig = plt.figure(figsize=(13.5, 5.6), dpi=200)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.85, 1.0], wspace=0.20, left=0.055, right=0.985, top=0.86, bottom=0.10
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    _draw_panel_a(ax_a, df)
    diag = _draw_panel_b(ax_b, df)

    # Single shared legend across the top of the figure
    fig.legend(
        handles=ax_a._panel_a_legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        ncol=4,
        fontsize=9.0,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=2.2,
    )

    print("\n" + "─" * 60)
    print("REGIME-DICHOTOMY DIAGNOSTICS (for caption)")
    print("─" * 60)
    print(f"  classical-dynamics:  n = {diag['n_cls']:,}")
    print(
        f"    median A_rel = {diag['median_cls']:.3f}, "
        f"IQR = [{diag['iqr_cls'][0]:.3f}, {diag['iqr_cls'][1]:.3f}]"
    )
    print(f"  dynamically-buffered:  n = {diag['n_buf']:,}")
    print(
        f"    median A_rel = {diag['median_buf']:.3f}, "
        f"IQR = [{diag['iqr_buf'][0]:.3f}, {diag['iqr_buf'][1]:.3f}]"
    )
    print(f"  Kolmogorov-Smirnov: D = {diag['ks_D']:.4f}, p = {diag['ks_p']:.2e}")
    print(f"  Mann-Whitney U: U = {diag['mw_U']:.3e}, p = {diag['mw_p']:.2e}")
    print("─" * 60)

    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"\nsaved {OUT_PDF}")
    print(f"saved {OUT_PNG}")


if __name__ == "__main__":
    main()
