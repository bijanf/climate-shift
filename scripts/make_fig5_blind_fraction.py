"""Figure 5 — material mass change without a resolvable area signal.

A glacier is counted *unresolved* when its 1985-2024 area trend is
statistically indistinguishable from zero (trend p >= 0.05) while its
2000-2020 geodetic specific mass balance exceeds 0.25 m w.e./yr in
magnitude.  The audit (Stage A, T1) established that this is a property
of the measurement, not of the glaciers, so the manuscript says
"unresolved" and never "blind"; the labels here follow the manuscript.

Panels (Science Advances full width, 18.4 cm):
    A   1-degree cells with >= 10 matched glaciers: unresolved fraction
        per cell, Equal-Earth, same projection as Fig. 1A.
    B   Unresolved fraction by region (regions with >= 50 matched
        glaciers) with Wilson 95% intervals, against the global value.
    C   The fraction is set by measurement precision: regional
        unresolved fraction against the regional median standard error
        of the fractional area trend (filled, rho = +0.90) and against
        the regional median |mdot| (open, top axis, rho = +0.06), with
        the one-parameter forward-model prediction as a grey line and
        the observed-minus-predicted residual drawn for every region.

Every plotted value is read from an archived file:
    glacier_outputs/stage_a/t1_blind_fraction.json   (panels B and C)
    glacier_outputs/paper/validation/hugonnet_matched.csv  (panel A
        cells; the per-region fractions recomputed from it reproduce
        t1_blind_fraction.json exactly and are asserted against it)

The only derived quantity is the forward model's prediction for the
*unresolved fraction* (panel C grey line).  The archived model predicts
P(no resolvable area trend | material mass change); the plotted
quantity is P(no resolvable area trend AND material mass change), so
the archived prediction is multiplied by the region's observed material
fraction, which the model conditions on rather than predicts.  Both
factors are archived in t1_blind_fraction.json.  See PANEL_C_NOTE.

No in-figure statistic boxes; all numbers go to the caption JSON.

Output: paper/figures/fig5_blind_fraction.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique
from glacier_toolkit.visualize.journal_style import (
    BLUE,
    FULL_WIDTH_IN,
    GRAY_EDGE,
    GRAY_FILL,
    GRAY_LINE,
    ORANGE,
    SEQUENTIAL_CMAP,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

# journal_style sets the text face; matplotlib's mathtext has its own font
# stack and would otherwise render every "$...$" run in DejaVu Sans (and the
# unit exponents would be mathtext).  Units are therefore spelled out rather
# than superscripted -- a 7 pt label's superscript renders at 4.9 pt, under the
# 5 pt floor -- and mathtext is pointed at the same sans family as a guard.
plt.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans",
        "mathtext.cal": "sans",
        "mathtext.tt": "sans",
    }
)

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
STAGE_A = ROOT / "glacier_outputs/stage_a"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
T1_JSON = STAGE_A / "t1_blind_fraction.json"
OUT_PDF = ROOT / "paper/figures/fig5_blind_fraction.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig5_blind_fraction.caption_numbers.json"

MB_THRESHOLD = 0.25  # m w.e./yr, magnitude
ALPHA = 0.05
MIN_CELL_N = 10
MIN_REGION_N = 50
N_LABEL_RESIDUALS = 5  # regions with the largest |observed - predicted|
MAP_LAT_S, MAP_LAT_N = -60.0, 84.0  # matched glaciers span 54.5 S - 82.5 N

# Figure geometry, in inches, resolved explicitly rather than by gridspec.
# A GeoAxes has a fixed aspect, so a gridspec cell wider than the projection
# leaves the map centred in its slot with dead white either side: the first
# build wasted 1.35 in (19% of the page) on the left of panel A while panel B
# below it started at 0.04 in.  Sizing the map from the projection's own
# aspect -- the idiom in make_fig1_record.py, whose Equal-Earth panel is the
# sibling of this one -- makes both maps the same width and puts the two
# panel labels on the same left margin.
FIG_HEIGHT_IN = 6.25
MAP_LEFT_IN = 0.13
CBAR_W_IN = 0.10
CBAR_GAP_IN = 0.07
CBAR_TEXT_IN = 0.44  # tick labels + rotated colour-bar label
MAP_TOP = 0.972
ROW_GAP_IN = 0.727  # map frame to panel B/C frame: holds panel C's top axis
BOTTOM_MARGIN_IN = 0.546  # panel B/C frame to page edge: two-line x labels

PANEL_C_NOTE = (
    "grey line = one-parameter forward model (single common true "
    "fractional area-change rate 0.50 %/yr; only per-glacier standard "
    "errors and dfs differ), archived per-region prediction of "
    "P(unresolved | material) multiplied by the region's observed "
    "material fraction to put it on the unresolved-fraction axis"
)

SHORT_NAME = {
    "Arctic Canada North": "Arctic Can. North",
    "Arctic Canada South": "Arctic Can. South",
    "Greenland Periphery": "Greenland Periph.",
    "South Asia West": "S. Asia West",
    "South Asia East": "S. Asia East",
}


# ── data ───────────────────────────────────────────────────────────────────
def load_matched() -> pd.DataFrame:
    """Matched glaciers with the audit's verbatim `unresolved` definition."""
    df = pd.read_csv(MATCHED, low_memory=False)
    assert_unique(df, keys=("glac_id", "period"), context="fig5 matched")
    df = df.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"])
    df["unresolved"] = (df["retreat_p"] >= ALPHA) & (df["dmdtda"].abs() > MB_THRESHOLD)
    return df


def load_t1() -> dict:
    return json.loads(T1_JSON.read_text())


def region_table(t1: dict) -> pd.DataFrame:
    """Per-region archived values; index-aligned with the forward model."""
    per = pd.DataFrame(t1["per_region"])
    fwd = t1["pure_power_forward_model"]["per_region"]
    per["pred_cond"] = per["glacier_region"].map(
        {k: v["predicted"] for k, v in fwd.items()}
    )
    per["obs_cond"] = per["glacier_region"].map(
        {k: v["observed"] for k, v in fwd.items()}
    )
    # the model conditions on materiality (it is fixed by the mass data,
    # not predicted), so its prediction for the plotted joint quantity is
    # P(unresolved | material) x P(material).
    per["pred_frac"] = per["pred_cond"] * per["frac_material"]
    per["resid"] = per["blind_frac"] - per["pred_frac"]
    if per[["pred_cond", "obs_cond"]].isna().any().any():
        raise SystemExit("forward-model regions do not cover per_region")
    return per.sort_values("med_se_frac").reset_index(drop=True)


def check_against_archive(df: pd.DataFrame, t1: dict) -> None:
    """The CSV recomputation must reproduce the archived JSON exactly."""
    got = df.groupby("glacier_region")["unresolved"].agg(["mean", "size"])
    for row in t1["per_region"]:
        reg = row["glacier_region"]
        if abs(float(got.loc[reg, "mean"]) - row["blind_frac"]) > 1e-12:
            raise SystemExit(f"{reg}: unresolved fraction != t1_blind_fraction.json")
        if int(got.loc[reg, "size"]) != row["n"]:
            raise SystemExit(f"{reg}: n != t1_blind_fraction.json")
    if int(df["unresolved"].sum()) != t1["reproduction"]["n_blind"]:
        raise SystemExit("global unresolved count != t1_blind_fraction.json")
    if len(df) != t1["reproduction"]["n_matched"]:
        raise SystemExit("global n != t1_blind_fraction.json")


# ── panels ─────────────────────────────────────────────────────────────────
def map_aspect(projection) -> float:
    """Width / height of the projected map frame actually drawn."""
    import cartopy.crs as ccrs

    pts = projection.transform_points(
        ccrs.PlateCarree(),
        np.array([180.0, 0.0, 0.0]),
        np.array([0.0, MAP_LAT_N, MAP_LAT_S]),
    )
    return float(2 * pts[0, 0] / (pts[1, 1] - pts[2, 1]))


def draw_map(ax, cax, df: pd.DataFrame) -> pd.DataFrame:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor="#ececec", edgecolor="none")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.2, edgecolor="#8a8a8a")

    cells = (
        df.assign(
            lat_c=np.floor(df["lat"]) + 0.5,
            lon_c=np.floor(df["lon"]) + 0.5,
        )
        .groupby(["lat_c", "lon_c"])["unresolved"]
        .agg(frac="mean", n="size")
        .reset_index()
    )
    cells = cells[cells["n"] >= MIN_CELL_N]

    sc = ax.scatter(
        cells["lon_c"],
        cells["lat_c"],
        c=cells["frac"],
        s=5.0,
        marker="s",
        cmap=SEQUENTIAL_CMAP,
        vmin=0.0,
        vmax=1.0,
        linewidths=0,
        transform=ccrs.PlateCarree(),
        rasterized=True,
        zorder=3,
    )
    ax.spines["geo"].set_linewidth(0.4)

    cbar = plt.colorbar(sc, cax=cax, orientation="vertical")
    # The colour ramp inherits rasterized=True from the mappable, which turned
    # the bar into a 32 x 648 bitmap in the first build.  Journal spec is
    # vector for everything that is not a dense data layer; edgecolor="face"
    # stops the vector quads antialiasing into visible white seams.
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor("face")
    cbar.set_label("Unresolved fraction per 1° cell")
    cbar.outline.set_linewidth(0.4)
    cbar.ax.tick_params(width=0.4, length=2.0)

    # Crop the empty polar margins: no matched glacier lies outside
    # 55 S - 83 N, so the full globe wastes a fifth of the panel height.
    # set_extent() cannot be used: on a pseudocylindrical projection it
    # takes the x-range from the *cropped* latitude band and so would clip
    # the equatorial bulge, cutting Alaska and New Zealand off the map.
    proj = ax.projection
    x_max = proj.transform_point(180.0, 0.0, ccrs.PlateCarree())[0]
    ax.set_xlim(-x_max, x_max)
    ax.set_ylim(
        proj.transform_point(0.0, MAP_LAT_S, ccrs.PlateCarree())[1],
        proj.transform_point(0.0, MAP_LAT_N, ccrs.PlateCarree())[1],
    )
    return cells


def draw_region_bars(ax, per: pd.DataFrame, t1: dict) -> pd.DataFrame:
    """Ordered bars with Wilson 95% intervals and the global value."""
    bars = per.sort_values("blind_frac").reset_index(drop=True)
    ys = np.arange(len(bars))
    g_frac = t1["reproduction"]["blind_fraction"]
    g_lo, g_hi = t1["reproduction"]["wilson95"]

    ax.axvspan(g_lo, g_hi, color=GRAY_FILL, alpha=0.55, lw=0, zorder=1)
    ax.axvline(g_frac, color=GRAY_EDGE, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.barh(ys, bars["blind_frac"], height=0.62, color=BLUE, linewidth=0, zorder=3)
    ax.errorbar(
        bars["blind_frac"], ys,
        xerr=np.vstack([bars["blind_frac"] - bars["blind_lo"],
                        bars["blind_hi"] - bars["blind_frac"]]),
        fmt="none", ecolor=GRAY_EDGE, elinewidth=0.6, capsize=1.2,
        capthick=0.6, zorder=4,
    )
    ax.text(g_frac + 0.012, len(bars) - 0.55, "Global", color=GRAY_EDGE,
            ha="left", va="center", fontsize=6)

    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT_NAME.get(r, r) for r in bars["glacier_region"]])
    ax.set_ylim(-0.7, len(bars) - 0.15)
    ax.set_xlim(0, 0.90)
    ax.set_xlabel("Unresolved fraction")
    ax.tick_params(axis="y", length=0)
    return bars


def draw_precision(ax, per: pd.DataFrame, t1: dict) -> dict:
    """Unresolved fraction vs measurement precision vs mass-loss rate."""
    obs = per["blind_frac"].to_numpy()
    se = per["med_se_frac"].to_numpy()
    mb = per["med_abs_dmdtda"].to_numpy()
    pred = per["pred_frac"].to_numpy()  # per is already sorted by se

    # observed - predicted residual for every region, then the model line
    ax.vlines(se, np.minimum(obs, pred), np.maximum(obs, pred),
              color=GRAY_FILL, lw=0.7, zorder=2)
    ax.plot(se, pred, color=GRAY_LINE, lw=0.8, alpha=0.85, marker="D",
            ms=2.2, mfc="white", mec=GRAY_LINE, mew=0.6, zorder=3)
    ax.plot(se, obs, ls="none", marker="o", ms=3.4, color=BLUE,
            mec=BLUE, mew=0.0, zorder=5)

    # series are direct-labelled, not keyed by a legend: the two observed
    # series are colour-matched to their own (coloured) axis label, and the
    # model line is named where it runs.
    ax.text(0.393, 0.672, "Forward model", color=GRAY_LINE, fontsize=6,
            ha="left", va="bottom", zorder=6)

    # the regions the model misses by the most, in a ladder ordered by the
    # observed value so the leaders fan out without crossing
    worst = per.reindex(per["resid"].abs().sort_values(ascending=False).index)
    worst = worst.head(N_LABEL_RESIDUALS).sort_values("blind_frac", ascending=False)
    y_slot = [0.94, 0.82, 0.72, 0.62, 0.52][: len(worst)]
    for y_text, (_, r) in zip(y_slot, worst.iterrows(), strict=True):
        ax.annotate(
            SHORT_NAME.get(r["glacier_region"], r["glacier_region"]),
            xy=(r["med_se_frac"], r["blind_frac"]),
            xytext=(0.222, y_text),
            fontsize=6, color=GRAY_EDGE, ha="right", va="center", zorder=6,
            arrowprops=dict(arrowstyle="-", color=GRAY_FILL, lw=0.4,
                            shrinkA=2.0, shrinkB=2.5),
        )

    ax.set_xlim(0.10, 0.50)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(
        "Regional median standard error of\nfractional area trend (% per year)",
        color=BLUE,
    )
    ax.set_ylabel("Unresolved fraction")
    ax.tick_params(axis="x", colors=BLUE)
    ax.spines["bottom"].set_color(BLUE)

    ax2 = ax.twiny()
    ax2.plot(mb, obs, ls="none", marker="o", ms=3.4, mfc="white", mec=ORANGE,
             mew=0.9, zorder=4)
    ax2.set_xlim(0.15, 0.76)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel(
        "Regional median |specific mass\nbalance| (m w.e. per year)",
        color=ORANGE,
    )
    ax2.tick_params(axis="x", colors=ORANGE)
    ax2.spines["top"].set_visible(True)
    ax2.spines["top"].set_color(ORANGE)
    ax2.spines["right"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.patch.set_visible(False)

    rho_se = stats.spearmanr(obs, se)
    rho_mb = stats.spearmanr(obs, mb)
    rho_model = stats.spearmanr(obs, pred)
    return {
        "spearman_fraction_vs_median_se": {
            "rho": float(rho_se.statistic), "p": float(rho_se.pvalue),
            "n_regions": int(len(per)),
            "boot95": t1["signal_vs_noise"]["spearman_blind_vs_noise"]["boot_ci"],
            "archived_rho": t1["signal_vs_noise"]["spearman_blind_vs_noise"]["r"],
        },
        "spearman_fraction_vs_median_abs_dmdtda": {
            "rho": float(rho_mb.statistic), "p": float(rho_mb.pvalue),
            "n_regions": int(len(per)),
            "archived_rho": t1["region_level_correlations"]["median_abs_dmdtda"][
                "spearman"]["r"],
            "archived_p": t1["region_level_correlations"]["median_abs_dmdtda"][
                "spearman"]["p"],
        },
        "forward_model": {
            "note": PANEL_C_NOTE,
            "fitted_common_true_rate_pct_per_yr": t1["pure_power_forward_model"][
                "fitted_common_true_rate_pct_per_yr"],
            "spearman_observed_vs_predicted_unresolved_fraction": {
                "rho": float(rho_model.statistic), "p": float(rho_model.pvalue),
            },
            "archived_spearman_observed_vs_predicted_conditional": {
                "rho": t1["pure_power_forward_model"]["spearman_obs_vs_pred"],
                "p": t1["pure_power_forward_model"]["spearman_p"],
            },
            "labelled_residual_regions": list(worst["glacier_region"]),
        },
    }


# ── main ───────────────────────────────────────────────────────────────────
def main() -> int:
    import cartopy.crs as ccrs

    t1 = load_t1()
    df = load_matched()
    check_against_archive(df, t1)
    per = region_table(t1)
    if int(per["n"].min()) < MIN_REGION_N:
        raise SystemExit("archived per_region contains a region below n = 50")

    g_frac = t1["reproduction"]["blind_fraction"]
    print(f"matched {len(df):,}  unresolved {int(df['unresolved'].sum()):,} "
          f"({100 * g_frac:.1f}%)  regions {len(per)}")

    # Panel A is sized from the projection so the frame fills the width, and
    # the colour bar gets an explicitly reserved strip so neither it nor its
    # labels can be cropped or left stranded in white space.
    proj = ccrs.EqualEarth()
    map_left = MAP_LEFT_IN / FULL_WIDTH_IN
    map_right = 1.0 - (CBAR_W_IN + CBAR_GAP_IN + CBAR_TEXT_IN) / FULL_WIDTH_IN
    map_w_in = (map_right - map_left) * FULL_WIDTH_IN
    map_h = (map_w_in / map_aspect(proj)) / FIG_HEIGHT_IN
    map_bottom = MAP_TOP - map_h

    fig = plt.figure(figsize=(FULL_WIDTH_IN, FIG_HEIGHT_IN))
    ax_map = fig.add_axes(
        [map_left, map_bottom, map_right - map_left, map_h], projection=proj
    )
    ax_cbar = fig.add_axes(
        [
            map_right + CBAR_GAP_IN / FULL_WIDTH_IN,
            map_bottom + 0.10 * map_h,
            CBAR_W_IN / FULL_WIDTH_IN,
            0.80 * map_h,
        ]
    )
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.15], wspace=0.38,
        left=0.125, right=0.950,
        top=map_bottom - ROW_GAP_IN / FIG_HEIGHT_IN,
        bottom=BOTTOM_MARGIN_IN / FIG_HEIGHT_IN,
    )
    ax_b = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])

    cells = draw_map(ax_map, ax_cbar, df)
    bars = draw_region_bars(ax_b, per, t1)
    stats_c = draw_precision(ax_c, per, t1)

    # A and B share the left margin MAP_LEFT_IN; C sits over its own panel.
    panel_label(ax_map, "A", x=0.0, y=1.0)
    panel_label(ax_b, "B", x=-0.332, y=1.03)
    panel_label(ax_c, "C", x=-0.20, y=1.10)

    # Saved WITHOUT bbox_inches="tight" so the PDF is exactly 18.4 cm wide.
    # A tight box wider than the column would be scaled down by
    # \includegraphics[width=\linewidth] and would shrink every glyph below
    # its nominal point size -- the failure the audit found in Fig. 4.
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    tight = fig.get_tightbbox()
    if (tight.x0 < -0.005 or tight.y0 < -0.005
            or tight.x1 > FULL_WIDTH_IN + 0.005
            or tight.y1 > FIG_HEIGHT_IN + 0.005):
        raise SystemExit(f"content overflows the figure box: {tight}")
    fig.savefig(OUT_PDF, dpi=300)
    print(f"wrote {OUT_PDF} (content bbox {tight.x0:.3f}-{tight.x1:.3f} x "
          f"{tight.y0:.3f}-{tight.y1:.3f} in)")

    numbers = {
        "figure": "fig5_blind_fraction",
        "caption_label": "fig:blind",
        "sources": {
            "panel_A": "glacier_outputs/paper/validation/hugonnet_matched.csv",
            "panel_B": "glacier_outputs/stage_a/t1_blind_fraction.json",
            "panel_C": "glacier_outputs/stage_a/t1_blind_fraction.json",
        },
        "definitions": {
            "unresolved": (
                "area-trend p >= 0.05 AND |dmdtda| > 0.25 m w.e. per year; "
                "verbatim from t1_blind_fraction.json definition_verbatim"
            ),
            "fractional_area_change_rate_pct_yr": (
                "retreat_rate_km2_per_year / db_area_km2 * 100"
            ),
            "specific_mass_balance": (
                "dmdtda, Hugonnet et al. 2021, 2000-01-01 to 2020-01-01, "
                "m w.e. per year"
            ),
            "alpha": ALPHA,
            "mb_threshold_mwe_per_yr": MB_THRESHOLD,
        },
        "global": {
            "n_matched": int(t1["reproduction"]["n_matched"]),
            "n_unresolved": int(t1["reproduction"]["n_blind"]),
            "unresolved_fraction": g_frac,
            "wilson95": t1["reproduction"]["wilson95"],
        },
        "panel_a": {
            "cell_size_deg": 1.0,
            "min_glaciers_per_cell": MIN_CELL_N,
            "n_cells": int(len(cells)),
            "n_glaciers_in_mapped_cells": int(cells["n"].sum()),
            "cell_fraction_min": float(cells["frac"].min()),
            "cell_fraction_max": float(cells["frac"].max()),
            "colourbar_range": [0.0, 1.0],
            "projection": "Equal Earth",
        },
        "panel_b": {
            "min_glaciers_per_region": MIN_REGION_N,
            "n_regions": int(len(bars)),
            "interval": "Wilson 95%",
            "per_region": [
                {
                    "region": r["glacier_region"],
                    "n": int(r["n"]),
                    "unresolved_fraction": float(r["blind_frac"]),
                    "wilson95": [float(r["blind_lo"]), float(r["blind_hi"])],
                }
                for _, r in bars.iterrows()
            ],
        },
        "caption_cross_check": {
            "unresolved_fraction_global_pct": "25.2 [24.7, 25.8]",
            "rho_fraction_vs_median_standard_error": "+0.90 [+0.63, +0.99]",
            "rho_fraction_vs_median_abs_specific_mass_balance": "+0.06 (P = 0.85)",
            "rho_forward_model_vs_observed_ordering_caption": "+0.76 (P = 0.002)",
            "rho_forward_model_vs_observed_ordering_as_drawn": "+0.77 (P = 0.002)",
            "as_drawn_note": (
                "the caption's +0.76 is the archived Spearman between observed "
                "and predicted P(unresolved | material); the grey line is drawn "
                "on the unresolved-fraction axis, where the same comparison is "
                "+0.769 (P = 0.0021). Same test, same regions, different "
                "conditioning; both are in this file."
            ),
            "drawn_but_not_named_in_caption": [
                "panel A colour bar for the per-cell fraction",
                "panel B grey dashed global value with its Wilson band, "
                "labelled 'Global'",
                "panel C grey observed-minus-predicted segments",
                "panel C region labels on the five largest model residuals",
                "panel C 'Forward model' series label",
            ],
        },
        "panel_c": {
            "per_region": [
                {
                    "region": r["glacier_region"],
                    "median_se_frac_pct_per_yr": float(r["med_se_frac"]),
                    "median_abs_dmdtda_mwe_per_yr": float(r["med_abs_dmdtda"]),
                    "observed_unresolved_fraction": float(r["blind_frac"]),
                    "forward_model_unresolved_fraction": float(r["pred_frac"]),
                    "archived_observed_given_material": float(r["obs_cond"]),
                    "archived_predicted_given_material": float(r["pred_cond"]),
                    "material_fraction": float(r["frac_material"]),
                }
                for _, r in per.iterrows()
            ],
            **stats_c,
        },
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
