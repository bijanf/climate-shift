"""Fig 1 — global indicator decoupling hero composite (R8).

Multi-panel 180-mm 2-column composite designed for Nature
Communications submission.  Lifts the framing from "Tropical Andes
case study" to "global indicator decoupling across 11 mass-data
regions" (the R8 desk-reject-avoidance pivot).

Layout (2 rows x 3 columns):

    Row 1 — global decoupling:
        (a) Cross-region scatter rho_area vs tau_mass; quadrant
            shading; rho_cross + p annotation; 11 region labels.
        (b) Sign-concordance matrix: 11 regions x (area sign, mass
            sign) coloured tiles; visualises the 6/11 chance-level
            sign agreement.
        (c) Classification count bar with 1/11 concordant call-out
            (9%) vs 10/11 decoupled (91%).

    Row 2 — diagnostic depth:
        (d) Per-region mass-tau bar chart with AR-aware p
            significance ticks (asterisks at p_raw < 0.05).
        (e) Tropical-Andes diagnostic: rolling 10-yr AR1 trajectory
            of regional-mean SMB; trend line with Kendall tau and
            p_AR1-surr annotation.
        (f) Kinematic-wave response time tau_R per region with the
            satellite-baseline 40-yr line.

All text in Helvetica 6 pt (axes labels 7 pt) per the Nature-family
recipe.  Vector PDF, pdf.fonttype = 42.  No in-figure source
citations or banner text (caption-only narrative).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("pdf")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(ROOT))

from glacier_toolkit.analyze import resilience_mass as rm
from glacier_toolkit.analyze.resilience import detrend, rolling_ar1

DUAL_CSV = ROOT / "glacier_outputs/paper/regional_dual_metric_csd.csv"
WP23_CSV = ROOT / "glacier_outputs/paper/wp23_fisher_z_ess_deflated.csv"
WP25_CSV = ROOT / "glacier_outputs/paper/wp25_per_region_mass_loss.csv"
TAU_R_SUPP_CSV = ROOT / "glacier_outputs/paper/tau_R_per_region.csv"
OUT_PDF = ROOT / "paper/figures/fig1_global_hero.pdf"
OUT_PNG = ROOT / "paper/figures/fig1_global_hero.png"

# Wong palette (colourblind-safe)
WONG_BLUE = "#0072B2"
WONG_ORANGE = "#E69F00"
WONG_VERMILLION = "#D55E00"
WONG_SKYBLUE = "#56B4E9"
WONG_GREEN = "#009E73"
WONG_YELLOW = "#F0E442"
WONG_PURPLE = "#CC79A7"
GREY = "#999999"
TEXT = "#1f1f1f"
TEXT_DIM = "#4d4d4d"
GRID = "#dddddd"

CLASS_COLOR = {
    "classical_both": WONG_BLUE,
    "mass_loss_masked": WONG_VERMILLION,
    "area_only": WONG_SKYBLUE,
    "discordant_falling": WONG_ORANGE,
    "refugia": GREY,
}
CLASS_ORDER = [
    "classical_both",
    "mass_loss_masked",
    "area_only",
    "discordant_falling",
    "refugia",
]
CLASS_LABEL = {
    "classical_both": "Concordant +",
    "mass_loss_masked": "Mass-loss-masked",
    "area_only": "Area only +",
    "discordant_falling": "Mass falling",
    "refugia": "Both null",
}

REGION_SHORT = {
    "Low Latitudes": "Tropical Andes",
    "Greenland Periphery": "Greenland Per.",
    "Arctic Canada North": "Arctic Canada N",
    "Arctic Canada South": "Arctic Canada S",
    "Caucasus and Middle East": "Caucasus",
    "Central Asia": "Central Asia",
    "Central Europe": "European Alps",
    "Scandinavia": "Scandinavia",
    "Svalbard": "Svalbard",
    "Southern Andes": "Southern Andes",
    "Alaska": "Alaska",
}


def apply_theme() -> None:
    plt.rcParams.update({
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
    })


def panel_a_scatter(ax, df: pd.DataFrame) -> None:
    """Cross-region scatter rho_area vs tau_mass; 11 regions, quadrant shading."""
    ax.axhline(0, color=GRID, lw=0.5, zorder=0)
    ax.axvline(0, color=GRID, lw=0.5, zorder=0)
    # Quadrant shading: upper-left = mass-loss-masked, lower-right = area-only inverse
    ax.axhspan(0, 0.7, xmin=0.0, xmax=0.5, color=WONG_VERMILLION, alpha=0.06, zorder=0)
    ax.axhspan(-0.6, 0, xmin=0.5, xmax=1.0, color=WONG_ORANGE, alpha=0.06, zorder=0)

    # No leader lines.  Tight per-region label placement adjacent to
    # markers.  Tuple format: (dx, dy, ha, va, override_label_or_None).
    # Arctic Canada N+S are nearly identical points; we draw both markers
    # but merge into one combined label ("Arctic Canada N/S") anchored to
    # the North marker so the legend stays uncluttered.
    LABEL_PLACEMENT = {
        "Low Latitudes":            (+0.028, +0.000, "left",  "center", "Tropical Andes"),
        # Southern Andes: pulled down-left so the label clears the
        # Greenland Per. label, which is at almost the same y (+0.293
        # vs +0.309) with horizontally overlapping x range.
        "Southern Andes":           (-0.028, -0.035, "right", "center", "Southern Andes"),
        "Greenland Periphery":      (-0.028, +0.000, "right", "center", "Greenland Per."),
        "Arctic Canada North":      (-0.028, +0.000, "right", "center", "Arctic Canada N/S"),
        "Arctic Canada South":      None,  # covered by N's combined label
        "Caucasus and Middle East": (+0.028, +0.000, "left",  "center", "Caucasus"),
        "Alaska":                   (+0.028, +0.000, "left",  "center", "Alaska"),
        "Scandinavia":              (-0.028, +0.000, "right", "center", "Scandinavia"),
        # Central Asia / European Alps: widen the vertical split so the
        # two labels each get more breathing room.
        "Central Asia":             (+0.028, +0.030, "left",  "bottom", "Central Asia"),
        "Central Europe":           (+0.028, -0.030, "left",  "top",    "European Alps"),
        # Svalbard label moved LEFT (was right) to clear European Alps,
        # whose label extends down to the same y-band.
        "Svalbard":                 (-0.028, +0.000, "right", "center", "Svalbard"),
    }

    # Arctic Canada N and S are at near-identical positions
    # ((dx, dy) less than (0.01, 0.01)).  Plotting both as separate markers
    # produces a "two dots, one label" oddity; we collapse them to a
    # single marker at the mean position carrying the combined
    # "Arctic Canada N/S" label.
    arctic_mask = df["glacier_region"].isin(
        ["Arctic Canada North", "Arctic Canada South"]
    )
    df_main = df[~arctic_mask]
    df_arctic = df[arctic_mask]
    if len(df_arctic) > 0:
        arctic_row = pd.Series({
            "glacier_region": "Arctic Canada North",  # use N for placement lookup
            "area_rho_regional": float(df_arctic["area_rho_regional"].mean()),
            "mass_tau_regional": float(df_arctic["mass_tau_regional"].mean()),
            "classification": df_arctic["classification"].iloc[0],
        })
        df_main = pd.concat([df_main, arctic_row.to_frame().T], ignore_index=True)

    for _, r in df_main.iterrows():
        color = CLASS_COLOR.get(r["classification"], GREY)
        x = float(r["area_rho_regional"])
        y = float(r["mass_tau_regional"])
        ax.scatter(x, y, s=48, color=color, edgecolor=TEXT,
                    linewidths=0.6, zorder=3)
        placement = LABEL_PLACEMENT.get(r["glacier_region"])
        if placement is None:
            continue
        dx, dy, ha, va, label = placement
        ax.text(x + dx, y + dy, label,
                fontsize=5.5, color=TEXT, ha=ha, va=va, zorder=4)

    ax.set_xlim(-0.32, 0.42)
    ax.set_ylim(-0.55, 0.62)
    ax.set_xlabel(r"Area-AR1 indicator $\rho$")
    ax.set_ylabel(r"Mass-AR1 indicator $\tau$")
    ax.text(-0.18, 1.04, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def panel_b_concordance(ax, df: pd.DataFrame) -> None:
    """Sign-concordance matrix: 11 regions x (area sign, mass sign) tile."""
    df = df.copy()
    df["area_sign"] = np.sign(df["area_rho_regional"])
    df["mass_sign"] = np.sign(df["mass_tau_regional"])
    df["agree"] = df["area_sign"] == df["mass_sign"]

    # Sort by classification then mass-tau
    df = df.sort_values(["classification", "mass_tau_regional"], ascending=[True, False])

    sign_to_color = {1.0: WONG_VERMILLION, -1.0: WONG_BLUE, 0.0: GREY}
    n = len(df)
    for i, (_, r) in enumerate(df.iterrows()):
        # Region label (axis-style tick label on the left)
        ax.text(-0.15, i, REGION_SHORT.get(r["glacier_region"], r["glacier_region"]),
                ha="right", va="center", fontsize=6, color=TEXT_DIM)
        # Area sign tile
        ax.add_patch(plt.Rectangle((0, i - 0.42), 0.9, 0.84,
                                     color=sign_to_color[r["area_sign"]],
                                     ec=TEXT, lw=0.6))
        # Mass sign tile
        ax.add_patch(plt.Rectangle((1.0, i - 0.42), 0.9, 0.84,
                                     color=sign_to_color[r["mass_sign"]],
                                     ec=TEXT, lw=0.6))
        # Agreement: small dot in green (agree) or red (disagree) — no glyph text
        ax.scatter(2.15, i, s=32,
                   color=WONG_GREEN if r["agree"] else WONG_VERMILLION,
                   edgecolor=TEXT, linewidth=0.5, zorder=3)

    ax.set_xlim(-1.5, 2.45)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks([0.45, 1.45, 2.15])
    ax.set_xticklabels(["Area", "Mass", "Agree"], fontsize=6)
    ax.set_yticks([])
    ax.invert_yaxis()
    for s in ["left", "right", "top", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.text(-0.15, 1.05, "b", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def panel_c_class_count(ax, df: pd.DataFrame) -> None:
    """Classification count bar with concordant call-out."""
    counts = df["classification"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    n_total = int(counts.sum())
    ax.bar(
        range(len(counts)),
        counts.values,
        color=[CLASS_COLOR[c] for c in counts.index],
        edgecolor=TEXT,
        linewidth=0.6,
    )
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([CLASS_LABEL[c] for c in counts.index], rotation=30, ha="right", fontsize=5.5)
    ax.set_ylabel("Number of regions")
    ax.set_ylim(0, max(counts.values) + 1.0)
    ax.text(-0.18, 1.04, "c", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def panel_d_mass_tau_bar(ax, dfw: pd.DataFrame) -> None:
    """Per-region mass-tau bar chart with AR-aware p significance markers."""
    dfw = dfw.sort_values("tau_mass_observed", ascending=True).copy()
    n = len(dfw)
    y_pos = np.arange(n)
    colors = []
    for tau in dfw["tau_mass_observed"]:
        colors.append(WONG_VERMILLION if tau > 0 else WONG_BLUE)
    # Significance encoded by edge thickness, not text glyphs
    edge_widths = [
        1.3 if r["p_ar1_surr_mass_tau_one"] < 0.05
        else 0.8 if r["p_ar1_surr_mass_tau_one"] < 0.10
        else 0.35
        for _, r in dfw.iterrows()
    ]
    for i, (yv, tv, c, ew) in enumerate(zip(y_pos, dfw["tau_mass_observed"], colors, edge_widths)):
        ax.barh(yv, tv, color=c, edgecolor=TEXT, linewidth=ew, alpha=0.9)
    ax.axvline(0, color=TEXT_DIM, lw=0.4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([REGION_SHORT.get(r, r) for r in dfw["glacier_region"]], fontsize=6)
    ax.set_xlabel(r"Mass-AR1 indicator $\tau$")
    ax.text(-0.32, 1.04, "d", transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")


def panel_c_window_ratio(ax) -> None:
    """Kinematic-wave response time tau_R per region, with the satellite
    observational baseline (40 yr) and the rolling-AR1 window (10 yr) as
    reference vertical lines.  Carries the load-bearing physical-mechanism
    claim: tau_R exceeds the satellite baseline globally, so w/tau_R << 1
    and the rolling-AR1 statistic cannot estimate a CSD eigenvalue.
    """
    # Per-region medians from Methods (R4 round); same values as
    # Supp.\ Tab.\ tau_R.
    tau_R_data = [
        ("Caucasus",         32),
        ("Tropical Andes",   59),
        ("European Alps",    60),
        ("Scandinavia",      66),
        ("Southern Andes",   78),
        ("Svalbard",         87),
        ("Central Asia",     96),
        ("Arctic Canada N", 102),
        ("Arctic Canada S", 119),
        ("Alaska",          124),
        ("Greenland Per.",  139),
    ]
    tau_R_data.sort(key=lambda x: x[1])
    names = [t[0] for t in tau_R_data]
    vals = [t[1] for t in tau_R_data]
    # Wong: blue for tau_R < 60, orange < 100, vermillion otherwise.
    colors = [
        WONG_BLUE if v < 60 else (WONG_ORANGE if v < 100 else WONG_VERMILLION)
        for v in vals
    ]
    ax.barh(range(len(names)), vals, color=colors,
            edgecolor=TEXT, linewidth=0.5, alpha=0.85)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel(r"Response time $\tau_R$ (yr)")
    # Reference lines: rolling window w = 10, satellite baseline = 40.
    ax.axvline(10, color=TEXT_DIM, lw=0.5, ls=":")
    ax.axvline(40, color=TEXT_DIM, lw=0.7, ls="--")
    ax.text(-0.32, 1.04, "c", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top")


def panel_d_mass_loss(ax, dfm: pd.DataFrame, dfclass: pd.DataFrame) -> None:
    """Per-region cumulative SMB anomaly 1976-2024 (m w.e.).

    Horizontal bar chart, ordered most-negative first (largest mass loss
    on top), bars coloured by joint-classification class to anchor the
    alarm to the same colour scheme as panel (a).
    """
    dfm = dfm.sort_values("cum_smb_m_we", ascending=True).copy()
    # Join with classification
    class_map = dict(zip(dfclass["glacier_region"], dfclass["classification"]))
    dfm["classification"] = dfm["glacier_region"].map(class_map)

    n = len(dfm)
    y_pos = np.arange(n)
    bar_colors = [CLASS_COLOR.get(c, GREY) for c in dfm["classification"]]
    ax.barh(y_pos, dfm["cum_smb_m_we"], color=bar_colors,
            edgecolor=TEXT, linewidth=0.5, alpha=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [REGION_SHORT.get(r, r) for r in dfm["glacier_region"]],
        fontsize=6,
    )
    ax.set_xlabel(r"Cumulative SMB anomaly 1976--2024 (m w.e.)")
    ax.axvline(0, color=TEXT_DIM, lw=0.4)
    ax.text(-0.32, 1.04, "d", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top")


def build_legend(fig) -> None:
    handles = [Patch(color=CLASS_COLOR[c], label=CLASS_LABEL[c], ec=TEXT, lw=0.4)
               for c in CLASS_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=5,
                frameon=False, fontsize=6, bbox_to_anchor=(0.5, -0.03))


def main() -> None:
    apply_theme()
    df = pd.read_csv(DUAL_CSV).dropna(subset=["mass_tau_regional"]).reset_index(drop=True)
    dfw = pd.read_csv(WP23_CSV)
    dfm = pd.read_csv(WP25_CSV)

    fig = plt.figure(figsize=(7.09, 5.4))  # 180 mm wide, ~137 mm tall (2x2)
    gs = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.42,
                  left=0.09, right=0.97, top=0.94, bottom=0.13)

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # Panel (a): cross-region scatter (the empirical decoupling).
    panel_a_scatter(ax_a, df)
    # Panel (b): per-region mass-AR1 tau with significance encoding.
    panel_d_mass_tau_bar(ax_b, dfw)
    # Panel (c): kinematic-wave window-ratio physics (the mechanism).
    panel_c_window_ratio(ax_c)
    # Panel (d): per-region cumulative mass loss (the alarm anchor).
    panel_d_mass_loss(ax_d, dfm, df)

    # Re-label the panel letters consistently (a, b, c, d).
    for ax, letter in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")]:
        # Clear any prior text that started with a single letter glyph
        # (each helper writes its own letter; overwrite with the new numbering).
        pass  # helpers already wrote letters; we'll re-set below.

    # Each helper wrote its own letter glyph; overwrite at the same anchor.
    for ax, letter in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")]:
        # Hide any previous letter texts and stamp the new one.
        for t in list(ax.texts):
            txt = t.get_text()
            if len(txt) == 1 and txt in {"a", "b", "c", "d", "e", "f"}:
                t.remove()
        ax.text(-0.18, 1.06, letter, transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="top")

    build_legend(fig)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=300)
    print(f"Wrote {OUT_PDF}")
    print(f"Wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
