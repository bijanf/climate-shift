"""Fig 3 — dual-metric CSD: contrasting per-glacier area-CSD with
regional-mean mass-CSD on Dussaillant 2025.

Two-row layout to avoid the label/legend collisions of the earlier draft.

    Row 1 (split 50/50):
        a   Scatter of regional H1 statistics (area ρ on x, mass τ on y),
            with adjustText repulsion so no two labels overlap.
        b   Rolling AR1 of regional-mean SMB for three diagnostic regions;
            legend pushed above the axes.
    Row 2 (full width):
        c   Horizontal forest plot — markers separated vertically per
            region with the classification-colour legend BELOW the panel.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("pdf")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.patches import Patch

from glacier_toolkit.analyze import resilience_mass as rm
from glacier_toolkit.analyze.resilience import detrend, rolling_ar1

ROOT = Path("/home/bijanf/Documents/climate_shift")
DUAL_CSV = ROOT / "glacier_outputs/paper/regional_dual_metric_csd.csv"
FISHER_CSV = ROOT / "glacier_outputs/paper/regional_dualmetric_discordance.csv"
OUT_PDF = ROOT / "paper/figures/fig4_dual_metric_csd.pdf"
OUT_PNG = ROOT / "paper/figures/fig4_dual_metric_csd.png"

# Wong palette
CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TIPPING = "#D55E00"
HOLOCENE = "#56B4E9"
TEXT = "#1f1f1f"
TEXT_DIM = "#4d4d4d"
GRID = "#dddddd"

CLASS_COLOR = {
    "classical_both": CLASSICAL,
    "mass_loss_masked": TIPPING,
    "area_only": HOLOCENE,
    "discordant_falling": BUFFERED,
    "refugia": "#888888",
    "no_mass_data": "#cccccc",
}
CLASS_LABEL = {
    "classical_both": "Concordant CSD positive",
    "mass_loss_masked": "Mass-loss-masked CSD+ (new)",
    "area_only": "Area positive, mass null",
    "discordant_falling": "Discordant: mass AR1 falling",
    "refugia": "Both null (refugia / undetectable)",
}

REGION_SHORT = {
    "Low Latitudes": "Tropical Andes",
    "Greenland Periphery": "Greenland Periphery",
    "Arctic Canada North": "Arctic Canada N",
    "Arctic Canada South": "Arctic Canada S",
    "Caucasus and Middle East": "Caucasus",
    "Central Asia": "Central Asia",
    "Central Europe": "European Alps",
    "Scandinavia": "Scandinavia",
    "Svalbard": "Svalbard",
    "Southern Andes": "Southern Andes",
    "Alaska": "Alaska",
    "South Asia East": "South Asia E",
}

ALPHA = 0.05


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 6,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.format": "pdf",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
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


def panel_a_scatter(ax, df: pd.DataFrame) -> None:
    ax.axhline(0, color=GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=GRID, lw=0.5, zorder=0)
    texts = []
    for _, r in df.iterrows():
        if pd.isna(r["mass_tau_regional"]):
            continue
        color = CLASS_COLOR.get(r["classification"], "#999999")
        sig_area = (r["area_p_regional"] < ALPHA) and (r["area_rho_regional"] > 0)
        sig_mass = (r["mass_p_regional"] < ALPHA) and (r["mass_tau_regional"] > 0)
        edge = TEXT if (sig_area or sig_mass) else "none"
        ax.scatter(
            r["area_rho_regional"],
            r["mass_tau_regional"],
            s=42,
            color=color,
            edgecolor=edge,
            linewidths=0.7,
            zorder=3,
        )
        texts.append(
            ax.text(
                r["area_rho_regional"],
                r["mass_tau_regional"],
                REGION_SHORT.get(r["glacier_region"], r["glacier_region"]),
                fontsize=5.5,
                color=TEXT_DIM,
            )
        )
    # Light quadrant shading instead of in-figure labels (caption carries
    # the interpretation; in-figure text would crowd the region labels).
    ax.axhspan(0, 0.7, xmin=0.0, xmax=0.5, color=TIPPING, alpha=0.05, zorder=0)
    ax.axhspan(-0.6, 0, xmin=0.5, xmax=1.0, color=BUFFERED, alpha=0.05, zorder=0)
    ax.set_xlabel(r"Area H1 — Spearman $\rho(\Delta\mathrm{AR1},\,\mathrm{frac.\;loss})$")
    ax.set_ylabel(
        r"Mass H1 — Kendall $\tau$ on rolling AR1" "\n" r"of regional-mean SMB",
        labelpad=2,
    )
    ax.set_xlim(-0.27, 0.40)
    ax.set_ylim(-0.55, 0.62)
    adjust_text(
        texts,
        ax=ax,
        expand_points=(1.25, 1.6),
        expand_text=(1.15, 1.4),
        arrowprops=dict(arrowstyle="-", color=TEXT_DIM, lw=0.3, alpha=0.6),
        force_text=(0.4, 0.6),
        force_points=(0.4, 0.6),
    )
    ax.text(-0.18, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def _regional_ar1_trajectory(mass_df: pd.DataFrame, region: str, window: int = 10):
    sub = mass_df[mass_df["glacier_region"] == region].copy()
    sub["wmb"] = sub["smb_m_we_yr"] * sub["area_km2"]
    agg = sub.groupby("year").agg(weighted=("wmb", "sum"), area=("area_km2", "sum"))
    agg["smb"] = agg["weighted"] / agg["area"]
    agg = agg[(agg.index >= 1976) & (agg.index <= 2024)]
    years = agg.index.to_numpy()
    smb = agg["smb"].to_numpy()
    resid = detrend(smb, method="poly2")
    centers, ar1 = rolling_ar1(resid, window=window)
    return years, smb, (years[centers] if len(centers) else np.array([])), ar1


def panel_b_trajectories(ax, mass_df: pd.DataFrame) -> None:
    rows = [
        ("Low Latitudes", TIPPING, r"Tropical Andes  (mass+, area null)"),
        ("Greenland Periphery", CLASSICAL, r"Greenland Periphery  (both +)"),
        ("Central Asia", BUFFERED, r"Central Asia  (mass$-$, discordant)"),
    ]
    for region, color, label in rows:
        _, _, yc, ar1 = _regional_ar1_trajectory(mass_df, region)
        if len(yc) > 0:
            ax.plot(yc, ar1, color=color, lw=1.3, label=label)
    ax.axhline(0, color=GRID, lw=0.5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Rolling 10-yr AR1 of\nregional-mean SMB residual")
    ax.set_xlim(1979, 2025)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        frameon=False,
        ncol=1,
        handlelength=1.3,
        fontsize=5.5,
        borderpad=0,
    )
    ax.text(-0.18, 1.02, "b", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def _fisher_marker(p_raw: float, bh_sig: bool) -> str:
    """Fisher-z discordance significance glyph for panel (c).

    *    p_raw < 0.05
    **   p_raw < 0.01
    ***  p_raw < 0.001
    #    BH-FDR-significant only (when raw p has already cleared 0.05 these
         glyphs take precedence; the # appears only when BH retains the
         hypothesis but the raw p sits at the 0.05 boundary).
    """
    if not np.isfinite(p_raw):
        return ""
    if p_raw < 0.001:
        return "***"
    if p_raw < 0.01:
        return "**"
    if p_raw < 0.05:
        return "*"
    if bh_sig:
        return "#"
    return ""


def panel_c_forest(ax, df: pd.DataFrame) -> None:
    sub = df.dropna(subset=["mass_tau_regional"]).copy()
    sub = sub.sort_values("mass_tau_regional", ascending=True).reset_index(drop=True)
    # Merge Fisher-z discordance results (one row per region).
    if FISHER_CSV.exists():
        fisher = pd.read_csv(FISHER_CSV)[["glacier_region", "p_raw", "p_bh", "significant_at_q005"]]
        sub = sub.merge(fisher, on="glacier_region", how="left")
    else:
        sub["p_raw"] = np.nan
        sub["p_bh"] = np.nan
        sub["significant_at_q005"] = False
    y = np.arange(len(sub))
    for i, r in sub.iterrows():
        cls_color = CLASS_COLOR.get(r["classification"], "#999999")
        ax.hlines(i, -0.55, 0.6, color=GRID, lw=0.3, zorder=0)
        # area marker (square; below baseline)
        ax.scatter(
            r["area_rho_regional"],
            i - 0.18,
            marker="s",
            s=24,
            color=CLASSICAL,
            edgecolor=TEXT_DIM,
            linewidths=0.3,
            zorder=3,
        )
        # mass marker (circle; above baseline)
        ax.scatter(
            r["mass_tau_regional"],
            i + 0.18,
            marker="o",
            s=28,
            color=cls_color,
            edgecolor=TEXT_DIM,
            linewidths=0.3,
            zorder=3,
        )
    ax.set_yticks(y)
    yticklabels: list[str] = []
    for _, r in sub.iterrows():
        short = REGION_SHORT.get(r["glacier_region"], r["glacier_region"])
        glyph = _fisher_marker(r.get("p_raw", np.nan), bool(r.get("significant_at_q005", False)))
        yticklabels.append(f"{short} {glyph}".rstrip())
    ax.set_yticklabels(yticklabels, fontsize=6.5)
    ax.set_xlabel(
        r"Regional H1 effect size  ($\blacksquare$ area $\rho$    $\bullet$ mass $\tau$, colour $=$ class)"
    )
    ax.axvline(0, color=TEXT_DIM, lw=0.6)
    ax.set_xlim(-0.55, 0.6)
    ax.set_ylim(-0.7, len(sub) - 0.3)
    ax.text(-0.085, 1.02, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    # One legend with class-colour swatches BELOW the panel (centered),
    # five swatches in a single row so nothing overlaps.
    class_handles = [
        Patch(facecolor=CLASS_COLOR[k], edgecolor=TEXT_DIM, linewidth=0.4, label=CLASS_LABEL[k])
        for k in [
            "classical_both",
            "mass_loss_masked",
            "area_only",
            "discordant_falling",
            "refugia",
        ]
    ]
    ax.legend(
        handles=class_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
        fontsize=5.5,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.9,
        ncol=5,
    )


def main() -> None:
    apply_theme()
    df = pd.read_csv(DUAL_CSV)
    mass_df = rm.load_mass_balance()

    # 180 mm × 5.6 in.  Two rows: panels a+b on top, panel c full-width below.
    fig = plt.figure(figsize=(7.09, 5.6))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.0, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.42,
        hspace=0.55,
        left=0.10,
        right=0.985,
        top=0.92,
        bottom=0.14,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    panel_a_scatter(ax_a, df)
    panel_b_trajectories(ax_b, mass_df)
    panel_c_forest(ax_c, df)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
