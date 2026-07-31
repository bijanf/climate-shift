"""Figure 2 — area orders mass loss between regions more than between glaciers.

The paper's central figure (Science Advances full width, 18.4 cm).  Rebuilt
against the caption in paper/main_sciadv_v2.tex (\\label{fig:decoupling}).

Panels:
    A   Hexagonal density of the fractional area change rate
        (retreat_rate_km2_per_year / db_area_km2 * 100, %/yr) against the
        Hugonnet et al. (2021) 2000-2020 specific mass balance, n = 24,941,
        log colour scale WITH A DRAWN AND LABELLED COLOUR BAR (the old
        caption promised one and the figure never had it), the conditional
        median in orange and the OLS fit in blue.
    B   Per-region Spearman rho with 1-degree spatial cluster-bootstrap 95%
        CIs, for the 13 regions with >= 50 matched pairs, in the row order of
        main-text Table 1 (grouped by confidence grade).  The two regions
        with no usable mass reference (Caucasus and Middle East, Svalbard)
        are drawn as explicitly absent rather than silently omitted.
    C   The spatial-scale ladder: rank correlation after removing group means
        at successively finer nesting (pooled, region, 10-degree cell,
        2-degree cell) with the between-group share of specific-mass-balance
        variance on the right axis.

Every plotted value is read from an archived file under glacier_outputs/;
nothing is estimated here except the panel-A hexagon counts, conditional
median and OLS line, which are computed from the matched table itself.
Provenance is recorded in the caption-numbers JSON written alongside the PDF.

Journal format: vector PDF, no rasterised text (the hexagon collection is the
only rasterised artist), no glyph below 5 pt (no mathtext superscripts -- unit
exponents are spelled out, because a mathtext superscript on a 6-7 pt base
renders at ~4.2-4.9 pt), Helvetica-metric face, RGB, Wong palette.

Output: paper/figures/fig2_decoupling.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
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
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter

# A plain white patch behind a direct label keeps it legible over dense hexagons
# WITHOUT a stroke path effect, which would make matplotlib emit the glyphs as
# outlines instead of as text and cost the label its editability.
LABEL_BOX = {"fc": "white", "ec": "none", "alpha": 0.78, "pad": 0.9}

# journal_style fixes font.sans-serif but not the mathtext face, whose default
# fontset ("dejavusans") would embed DejaVu into an otherwise Helvetica-metric
# PDF.  This script uses no mathtext at all (Greek rho, the degree sign and the
# superscript two are literal Unicode, all present in Nimbus Sans and Liberation
# Sans); the setting below is a belt-and-braces guard, not an override of the
# shared style.
plt.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.rm": "Nimbus Sans",
        "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold",
        "mathtext.cal": "Nimbus Sans:italic",
        "mathtext.sf": "Nimbus Sans",
        "mathtext.tt": "Nimbus Sans",
    }
)

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
STAGE_A = ROOT / "glacier_outputs/stage_a"

MATCHED = PAPER / "validation/hugonnet_matched.csv"
EVIDENCE = STAGE_A / "a3_2_evidence_table.csv"
EVIDENCE_JSON = STAGE_A / "a3_2_evidence_table.json"
SCALE_LADDER = STAGE_A / "si_S10_spatial_scale.json"
INCREMENTAL_R2 = STAGE_A / "a2_1_incremental_r2.json"
POLYGON_VINTAGE = STAGE_A / "verify_T2_polygon_vintage.json"

OUT_PDF = ROOT / "paper/figures/fig2_decoupling.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig2_decoupling.caption_numbers.json"

MIN_N_REGION = 50  # the manuscript's own per-region inclusion rule

# Row order of main-text Table 1 (tab:regions), which is grouped by confidence
# grade.  The grade attached to each region here is asserted against the grade
# computed in a3_2_evidence_table.csv before anything is drawn, so this list
# fixes the ORDER only -- it can never introduce a grade the data disagrees with.
TABLE1_ORDER: list[tuple[str, str]] = [
    ("Central Asia", "high"),
    ("Greenland Periphery", "high"),
    ("Low Latitudes", "high"),
    ("Arctic Canada South", "moderate"),
    ("Central Europe", "moderate"),
    ("Alaska", "moderate"),
    ("South Asia West", "moderate"),
    ("Southern Andes", "moderate"),
    ("Arctic Canada North", "moderate"),
    ("Iceland", "moderate"),
    ("Scandinavia", "moderate"),
    ("New Zealand", "low"),
    ("South Asia East", "low"),
    ("Caucasus and Middle East", "none"),
    ("Svalbard", "none"),
]

SHORT_NAME = {
    "Greenland Periphery": "Greenland Periph.",
    "Arctic Canada South": "Arctic Canada S.",
    "Arctic Canada North": "Arctic Canada N.",
    "Caucasus and Middle East": "Caucasus & Mid. East",
}

GRADE_BLOCK_GAP = 0.85  # extra row spacing between confidence blocks in panel B


# ── data ──────────────────────────────────────────────────────────────────


def load_pairs() -> pd.DataFrame:
    """The 24,941 matched glaciers with a finite fractional rate and dmdtda."""
    df = pd.read_csv(MATCHED, low_memory=False)
    assert_unique(df, keys=("glac_id", "period"), context="fig2 matched")
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    # Definition fixed by the audit: fractional area change rate (%/yr).
    df["frac_area_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_area_pct_yr", "dmdtda"])
    df = df[np.isfinite(df["frac_area_pct_yr"]) & np.isfinite(df["dmdtda"])]
    return df.reset_index(drop=True)


def load_evidence() -> pd.DataFrame:
    """Per-region rho and 1-degree spatial cluster-bootstrap CIs (Stage A A3.2)."""
    ev = pd.read_csv(EVIDENCE)
    ev = ev.set_index("region")
    meta = json.loads(EVIDENCE_JSON.read_text())
    cell_deg = float(meta["provenance"]["spatial_cluster_cell_deg"])
    n_boot = int(meta["provenance"]["n_bootstrap"])
    if cell_deg != 1.0:
        raise AssertionError(
            f"panel B advertises 1-degree clusters; the table used {cell_deg}"
        )
    missing = [r for r, _ in TABLE1_ORDER if r not in ev.index]
    if missing:
        raise AssertionError(f"regions absent from the evidence table: {missing}")
    for region, grade in TABLE1_ORDER:
        got = str(ev.loc[region, "confidence"])
        if got != grade:
            raise AssertionError(
                f"Table 1 grade for {region} is '{grade}' but a3_2 computed '{got}'"
            )
    return ev, cell_deg, n_boot


def load_ladder() -> dict:
    """The spatial-scale ladder, n = 24,941, cross-checked against A2.1."""
    s10 = json.loads(SCALE_LADDER.read_text())["all_matched_finite"]
    a21 = json.loads(INCREMENTAL_R2.read_text())

    levels = [
        {
            "key": "pooled",
            "label": "Pooled",
            "rho": s10["pooled"]["spearman"],
            "between_share": None,
            "n_groups": 1,
        },
        {
            "key": "region",
            "label": "Region",
            "rho": s10["region"]["spearman_demeaned_values"],
            "between_share": s10["region"]["between_share_of_dmdtda_variance"],
            "n_groups": int(s10["region"]["n_groups"]),
        },
        {
            "key": "cell10",
            "label": "10° cell",
            "rho": s10["cell10"]["spearman_demeaned_values"],
            "between_share": s10["cell10"]["between_share_of_dmdtda_variance"],
            "n_groups": int(s10["cell10"]["n_groups"]),
        },
        {
            "key": "cell2",
            "label": "2° cell",
            "rho": s10["cell2"]["spearman_demeaned_values"],
            "between_share": s10["cell2"]["between_share_of_dmdtda_variance"],
            "n_groups": int(s10["cell2"]["n_groups"]),
        },
    ]

    # Independent Stage A run on the 24,933-row lmax-clean subset must agree.
    brc = a21["between_region_composition"]
    spa = a21["spatial_structure"]
    checks = {
        "pooled": (levels[0]["rho"], brc["raw_spearman_trend_dmdtda"]),
        "region": (levels[1]["rho"], brc["within_region_spearman_trend_dmdtda"]),
        "cell2": (levels[3]["rho"], brc["within_2deg_cell_spearman_trend_dmdtda"]),
        "share_region": (
            levels[1]["between_share"],
            brc["in_sample_r2_region_means_dmdtda"],
        ),
        "share_cell10": (
            levels[2]["between_share"],
            spa["between_cell_10deg_share_of_dmdtda_variance"],
        ),
        "share_cell2": (
            levels[3]["between_share"],
            spa["between_cell_2deg_share_of_dmdtda_variance"],
        ),
    }
    for name, (a, b) in checks.items():
        if abs(a - b) > 5e-4:
            raise AssertionError(f"ladder cross-check failed for {name}: {a} vs {b}")
    return {"levels": levels, "cross_checks": {k: list(v) for k, v in checks.items()}}


def conditional_median(
    x: np.ndarray, y: np.ndarray, n_bins: int = 20, lo_q: float = 0.5, hi_q: float = 99.5
) -> tuple[np.ndarray, np.ndarray]:
    edges = np.unique(np.percentile(x, np.linspace(lo_q, hi_q, n_bins + 1)))
    centers, medians = [], []
    for a, b in pairwise(edges):
        m = (x >= a) & (x < b)
        if m.sum() >= 30:
            centers.append(np.median(x[m]))
            medians.append(np.median(y[m]))
    return np.array(centers), np.array(medians)


# ── panels ────────────────────────────────────────────────────────────────


def draw_density(ax, x: np.ndarray, y: np.ndarray) -> dict:
    xlim = tuple(np.percentile(x, [0.5, 99.5]))
    ylim = tuple(np.percentile(y, [0.5, 99.5]))

    # Neutral greyscale for density so the two coloured series read on top of
    # it; floor lifted off pure white so single-glacier hexagons stay visible.
    base = plt.get_cmap("Greys")(np.linspace(0.18, 1.0, 256))
    cmap = LinearSegmentedColormap.from_list("greys_floor", base)

    # Bin only the glaciers inside the drawn window: hexbin otherwise folds
    # out-of-extent points into the edge hexagons and inflates them.  The
    # conditional median and the OLS fit below use all n pairs, which is what
    # the quoted rho and R-squared are computed on.
    inside = (x >= xlim[0]) & (x <= xlim[1]) & (y >= ylim[0]) & (y <= ylim[1])
    hb = ax.hexbin(
        x[inside],
        y[inside],
        gridsize=48,
        cmap=cmap,
        norm=LogNorm(vmin=1),
        mincnt=1,
        linewidths=0.0,
        extent=(*xlim, *ylim),
        zorder=1,
    )
    counts_max = int(hb.get_array().max())
    # Round the colour range up to a whole decade so the bar carries a labelled
    # tick at its top end.
    cbar_top = int(10 ** np.ceil(np.log10(counts_max)))
    hb.set_norm(LogNorm(vmin=1, vmax=cbar_top))
    hb.set_rasterized(True)  # the only rasterised artist; text stays vector

    cx, cy = conditional_median(x, y)
    ax.plot(cx, cy, color=ORANGE, lw=1.4, solid_capstyle="round", zorder=5)
    fit = stats.linregress(x, y)
    gx = np.array(xlim)
    ax.plot(gx, fit.intercept + fit.slope * gx, color=BLUE, lw=1.0, ls=(0, (3.5, 2)),
            zorder=6)

    # Direct labels rather than a colour-only legend.
    ax.annotate(
        "Conditional median",
        xy=(cx[-1], cy[-1]),
        xytext=(-2, 7),
        textcoords="offset points",
        color=ORANGE,
        ha="right",
        va="bottom",
        fontsize=6,
        bbox=LABEL_BOX,
    )
    ax.annotate(
        "OLS fit",
        xy=(gx[0], fit.intercept + fit.slope * gx[0]),
        xytext=(3, -8),
        textcoords="offset points",
        color=BLUE,
        ha="left",
        va="top",
        fontsize=6,
        bbox=LABEL_BOX,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Fractional area change rate (% per year)")
    ax.set_ylabel("Specific mass balance (m w.e. per year)")

    cax = ax.inset_axes([1.035, 0.0, 0.042, 1.0])
    cb = ax.figure.colorbar(hb, cax=cax)
    cb.set_label("Glaciers per hexagon (log scale)", fontsize=6, labelpad=2)
    # Decade ticks written out in full: a mathtext exponent on a 6 pt base
    # renders at ~4.2 pt, below the journal's 5 pt floor.
    decades = [t for t in (1, 10, 100, 1000, 10000) if t <= cbar_top]
    cb.ax.yaxis.set_major_locator(FixedLocator(decades))
    cb.ax.yaxis.set_minor_locator(FixedLocator([]))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    cb.ax.tick_params(labelsize=6, length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    # matplotlib rasterises colour-bar solids above 50 segments; keep the ramp
    # vector so the hexagon layer is the only bitmap in the file.
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")

    return {
        "n_pairs": int(len(x)),
        "n_inside_plotted_window": int(inside.sum()),
        "window_is_0p5_to_99p5_percentile_on_both_axes": True,
        "spearman_rho": float(stats.spearmanr(x, y)[0]),
        "linear_r2": float(fit.rvalue**2),
        "ols_slope": float(fit.slope),
        "ols_intercept": float(fit.intercept),
        "xlim_pct_yr": [float(v) for v in xlim],
        "ylim_m_we_yr": [float(v) for v in ylim],
        "hexbin_gridsize": 48,
        "max_glaciers_in_one_hexagon": counts_max,
        "colour_bar_range": [1, cbar_top],
        "conditional_median_x_pct_yr": [float(v) for v in cx],
        "conditional_median_y_m_we_yr": [float(v) for v in cy],
    }


def draw_forest(ax, ev: pd.DataFrame) -> dict:
    """Per-region rho with 1-degree spatial cluster-bootstrap CIs, Table 1 order."""
    rows, ypos, y = [], {}, 0.0
    grade_rows: dict[str, list[float]] = {}
    prev_grade = None
    for region, grade in TABLE1_ORDER:
        if prev_grade is not None and grade != prev_grade:
            y += GRADE_BLOCK_GAP
        ypos[region] = y
        grade_rows.setdefault(grade, []).append(y)
        r = ev.loc[region]
        evaluable = int(r["n_used"]) >= MIN_N_REGION
        rows.append(
            {
                "region": region,
                "confidence": grade,
                "n_used": int(r["n_used"]),
                "n_analysed": int(r["n_analysed"]),
                "evaluable": evaluable,
                "rho": float(r["rho_area_mass"]) if evaluable else None,
                "ci95_spatial": (
                    [float(r["rho_ci95_spatial_lo"]), float(r["rho_ci95_spatial_hi"])]
                    if evaluable
                    else None
                ),
            }
        )
        prev_grade = grade
        y += 1.0

    y_top = min(ypos.values()) - 0.7
    y_bot = max(ypos.values()) + 0.7
    # Right limit leaves room for the two "no mass reference" annotations at the
    # 6 pt body size (see below); the widest CI ends at +0.474 (Central Asia).
    ax.set_xlim(-0.22, 0.58)
    ax.set_ylim(y_bot, y_top)  # first Table 1 row at the top

    # Absent regions: shaded row + explicit statement of what is missing.
    for row in rows:
        if row["evaluable"]:
            continue
        yy = ypos[row["region"]]
        ax.axhspan(yy - 0.45, yy + 0.45, color=GRAY_FILL, alpha=0.35, lw=0, zorder=0)
        # 6 pt, not 5.5: main_sciadv_v2.tex includes this figure at
        # width=\linewidth, and \linewidth there (472.03 pt) is 0.9016 of the
        # figure's natural 18.4 cm, so a 5.5 pt glyph renders at 4.96 pt in the
        # compiled manuscript -- under the journal's 5 pt floor.  At 6 pt it
        # renders at 5.41 pt, the same as every other label in the figure.
        ax.text(
            -0.205,
            yy,
            f"no mass reference ({row['n_used']:,} of {row['n_analysed']:,})",
            fontsize=6,
            color=GRAY_EDGE,
            va="center",
            ha="left",
            zorder=6,
        )

    # Zero reference spans the evaluable rows only; it would say nothing about
    # the two regions that have no estimate.
    absent_top = min(
        (ypos[r["region"]] for r in rows if not r["evaluable"]), default=y_bot
    )
    ax.vlines(0, y_top, absent_top - 0.55, color=GRAY_EDGE, lw=0.6, ls=(0, (3, 2)),
              zorder=2)

    for row in rows:
        if not row["evaluable"]:
            continue
        yy = ypos[row["region"]]
        lo, hi = row["ci95_spatial"]
        # One mark for all 13: whether an interval clears zero is read off the
        # drawn interval against the drawn zero line, not off a second encoding
        # the caption does not name.
        ax.hlines(yy, lo, hi, color=BLUE, lw=0.9, zorder=3)
        ax.plot([row["rho"]], [yy], marker="o", color=BLUE, ms=3.2, mfc=BLUE,
                mew=0.0, ls="none", zorder=4)

    ax.set_yticks([ypos[r] for r, _ in TABLE1_ORDER])
    ax.set_yticklabels([SHORT_NAME.get(r, r) for r, _ in TABLE1_ORDER])
    ax.tick_params(axis="y", length=0, pad=1.5)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4])
    ax.set_xlabel("Spearman ρ, area rate vs mass balance")

    # Confidence-grade blocks: separators plus a labelled right-hand gutter.
    grades = list(dict.fromkeys(g for _, g in TABLE1_ORDER))
    for a, b in pairwise(grades):
        edge = (max(grade_rows[a]) + min(grade_rows[b])) / 2.0
        ax.axhline(edge, color=GRAY_LINE, lw=0.4, zorder=1)
    gax = ax.twinx()
    gax.set_ylim(*ax.get_ylim())
    gax.set_yticks([float(np.mean(grade_rows[g])) for g in grades])
    gax.set_yticklabels([f"{g}\nconfidence" if g != "none" else "not\nevaluable"
                         for g in grades])
    gax.tick_params(axis="y", length=0, pad=2, labelsize=6)
    for side in ("top", "right", "left", "bottom"):
        gax.spines[side].set_visible(False)

    return {
        "cluster_cell_deg": 1.0,
        "min_n_region": MIN_N_REGION,
        "n_regions_plotted": sum(r["evaluable"] for r in rows),
        "n_regions_absent": sum(not r["evaluable"] for r in rows),
        "regions": rows,
    }


def draw_ladder(ax, ladder: dict, r2_ladder: dict) -> dict:
    levels = ladder["levels"]
    xs = np.arange(len(levels), dtype=float)
    rhos = np.array([lv["rho"] for lv in levels])

    ax.bar(xs, rhos, width=0.62, color=BLUE, edgecolor="none", zorder=3)
    for xi, rv in zip(xs, rhos):
        ax.text(xi, rv + 0.012, f"{rv:.3f}", ha="center", va="bottom",
                fontsize=6, color=BLUE, zorder=6)

    # Pooled reference: the height the finer nestings fall away from.
    ax.axhline(rhos[0], color=BLUE, lw=0.5, ls=(0, (2.5, 2)), zorder=2, alpha=0.7)

    ax.set_ylim(0, 0.50)
    ax.set_xlim(-0.62, len(levels) - 0.38)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{lv['label']}\n({lv['n_groups']})" for lv in levels])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlabel("Nesting level (number of groups)")
    ax.set_ylabel("Spearman ρ after removing group means", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)
    ax.spines["left"].set_color(BLUE)

    rax = ax.twinx()
    rax.spines["top"].set_visible(False)
    rax.spines["left"].set_visible(False)
    # journal_style turns the right spine off globally; a twinx axis needs it
    # back on, otherwise its tick marks float unattached to any axis line.
    rax.spines["right"].set_visible(True)
    rax.spines["right"].set_linewidth(0.5)
    shares_x = [xi for xi, lv in zip(xs, levels) if lv["between_share"] is not None]
    shares_y = [lv["between_share"] for lv in levels if lv["between_share"] is not None]
    rax.plot(shares_x, shares_y, marker="D", ms=3.0, color=VERMILLION, lw=1.1,
             ls=(0, (1, 1.4)), mfc=VERMILLION, zorder=5, clip_on=False)
    for xi, sv in zip(shares_x, shares_y):
        rax.annotate(f"{sv:.3f}", xy=(xi, sv), xytext=(-4, 4),
                     textcoords="offset points", ha="right", va="bottom",
                     fontsize=6, color=VERMILLION, zorder=6, annotation_clip=False)
    rax.set_ylim(0, 0.50)
    rax.set_ylabel("Between-group share of mass-balance variance",
                   color=VERMILLION, rotation=270, labelpad=9)
    rax.tick_params(axis="y", colors=VERMILLION)
    rax.spines["right"].set_color(VERMILLION)

    return {
        "levels": [
            {
                "level": lv["key"],
                "label": lv["label"],
                "n_groups": lv["n_groups"],
                "spearman_rho": float(lv["rho"]),
                "between_group_share_of_dmdtda_variance": (
                    None if lv["between_share"] is None else float(lv["between_share"])
                ),
            }
            for lv in levels
        ],
        "cross_checks_vs_a2_1_incremental_r2": ladder["cross_checks"],
        "not_drawn_available_for_caption": {
            "note": (
                "within-region linear R-squared; not drawn because the "
                "fig:decoupling caption in main_sciadv_v2.tex does not name it "
                "and an unnamed prominent element is the defect the audit flagged"
            ),
            **r2_ladder,
        },
    }


# ── main ──────────────────────────────────────────────────────────────────


def main() -> int:
    pairs = load_pairs()
    ev, cell_deg, n_boot = load_evidence()
    ladder = load_ladder()
    r2_ladder = json.loads(POLYGON_VINTAGE.read_text())["region_demeaned_r2"]

    x = pairs["frac_area_pct_yr"].to_numpy()
    y = pairs["dmdtda"].to_numpy()
    print(f"panel A: n = {len(pairs):,} matched pairs")

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 3.25), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.045, h_pad=0.02, wspace=0.045)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.00, 1.02])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    a_meta = draw_density(ax_a, x, y)
    b_meta = draw_forest(ax_b, ev)
    c_meta = draw_ladder(ax_c, ladder, r2_ladder)
    b_meta["n_bootstrap"] = n_boot
    b_meta["cluster_cell_deg"] = cell_deg

    panel_label(ax_a, "A", x=-0.20, y=1.01)
    panel_label(ax_b, "B", x=-0.42, y=1.01)
    panel_label(ax_c, "C", x=-0.24, y=1.01)

    # Cross-check panel A against the archived headline before writing.
    for name, got, want in (
        ("n", a_meta["n_pairs"], 24941),
        ("rho", round(a_meta["spearman_rho"], 4), 0.3588),
        ("r2", round(a_meta["linear_r2"], 4), 0.0877),
    ):
        if got != want:
            raise AssertionError(f"panel A {name}: recomputed {got}, archived {want}")

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=600)
    plt.close(fig)
    print(f"wrote {OUT_PDF}")

    rhos = [r["rho"] for r in b_meta["regions"] if r["evaluable"]]
    numbers = {
        "figure": "fig2_decoupling",
        "caption_label": "fig:decoupling",
        "sources": {
            "panel_A": str(MATCHED.relative_to(ROOT)),
            "panel_B": [
                str(EVIDENCE.relative_to(ROOT)),
                str(EVIDENCE_JSON.relative_to(ROOT)),
            ],
            "panel_C": [
                str(SCALE_LADDER.relative_to(ROOT)),
                str(INCREMENTAL_R2.relative_to(ROOT)),
                str(POLYGON_VINTAGE.relative_to(ROOT)),
            ],
        },
        "definitions": {
            "fractional_area_change_rate_pct_yr": (
                "retreat_rate_km2_per_year / db_area_km2 * 100"
            ),
            "specific_mass_balance": (
                "dmdtda, Hugonnet et al. 2021, 2000-01-01 to 2020-01-01, m w.e. per year"
            ),
        },
        "panel_A": a_meta,
        "panel_B": {
            **b_meta,
            "rho_min": min(rhos),
            "rho_max": max(rhos),
            "rho_min_region": min(b_meta["regions"], key=lambda r: (r["rho"] is None, r["rho"] or 9))["region"],
            "rho_max_region": max(
                (r for r in b_meta["regions"] if r["evaluable"]), key=lambda r: r["rho"]
            )["region"],
            "all_positive": all(r > 0 for r in rhos),
        },
        "panel_C": c_meta,
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
