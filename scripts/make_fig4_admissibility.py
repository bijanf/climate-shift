"""Figure 4 — the ten-year rolling window against the glacier response time.

Panels (Science Advances 2-column width, 12.1 cm; the LaTeX include is
0.7\\linewidth, so nothing in this figure is drawn below 6 pt):

    A   Regional median response time tau_R for the ten regions with
        sufficient mass-balance coverage, as a function of the assumed
        balance gradient gamma (0.0025-0.010 m w.e. per m per yr).  The
        shaded band at the foot of the axis marks the w = 10 yr rolling
        window: a region is admissible only if its curve enters it.
    B   The same criterion inverted, which needs no assumption about
        gamma: the terminus ablation rate each region would need for
        admissibility at w = 10 yr and at w = 40 yr.
    C   False-positive rate of the production rolling-indicator pipeline
        on pure-noise surrogates (production poly-2 detrend) against
        window length, mean +/- 95% CI over 1,000 replicates per cell,
        for iid Gaussian and AR(1) noise.  The production window w = 10
        and the two reference levels (counting-rule size alpha = 0.025;
        nominal alpha = 0.05) are marked.

DATA.  Panels A and B read glacier_outputs/stage_a/a1_4_response_time.json
(the Stage A audit recomputation).  They do NOT read
glacier_outputs/paper/response_time_per_region.csv, which the audit
superseded: that table covers 11 regions, carries a Caucasus value built
from 49 glaciers of median area 0.161 km^2 that are not in the analysis
population, averages mass balance over 1915-2024 rather than the record
period, and substitutes the glacier-wide imbalance for the terminus
ablation rate.  Panel C reads
glacier_outputs/paper/empirical_floor_diagnostic.csv.

SUMMARY CONVENTION (one convention, both panels).  Every regional value
is the MEDIAN OVER GLACIERS OF A PER-GLACIER QUANTITY (median-of-ratios):

    panel A   tau_R,region      = median_i( H_i / |b_t,i| )
    panel B   b_crit,region(w)  = median_i( H_i / w ) = median_i(H_i) / w

Both are archived in a1_4_response_time.json.  The alternative
ratio-of-medians convention, tau_R = median_i(H_i) / median_i(|b_t,i|),
is NOT used here: it disagrees with panel A at the top of the sweep and
would make two regions (Alaska 9.98 yr, Southern Andes 9.92 yr)
admissible at gamma = 0.010, which the manuscript text does not claim.
The comparison is written to the caption-numbers JSON.

NOTE ON TEXT SIZE.  Mathtext sub- and superscripts render at 0.7x the
base size (7 pt label -> 4.9 pt), which is what pushed this figure's
labels under the 5 pt floor in the audit.  This script therefore uses no
mathtext at all: Greek letters are literal Unicode (present in Nimbus
Sans and Liberation Sans) and units are spelled "per".  Smallest text in
the saved PDF is 6 pt, i.e. 5.76 pt at the 0.7\\linewidth include.

Output: paper/figures/fig4_admissibility.pdf (+ .caption_numbers.json)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.visualize.journal_style import (
    BLUE,
    GRAY_EDGE,
    GRAY_FILL,
    GRAY_LINE,
    MID_WIDTH_IN,
    ORANGE,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

ROOT = Path("/home/bijanf/Documents/climate_shift")
TAU_JSON = ROOT / "glacier_outputs/stage_a/a1_4_response_time.json"
FLOOR_CSV = ROOT / "glacier_outputs/paper/empirical_floor_diagnostic.csv"
OUT_PDF = ROOT / "paper/figures/fig4_admissibility.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig4_admissibility.caption_numbers.json"

GAMMAS = [0.0025, 0.005, 0.0075, 0.01]
WINDOW = 10
LONG_WINDOW = 40
DETREND = "poly2"  # the production detrend
AR1_PHIS = [0.2, 0.4, 0.6, 0.8]
ALPHA_COUNTING = 0.025  # one-sided in sign(tau) against a two-sided p
ALPHA_NOMINAL = 0.05  # the threshold the pipeline nominally applies

# GRAY_FILL (#bdbdbd) composited on white at 0.45, precomputed so the band
# can be drawn opaque.  Keep in step with GRAY_FILL if journal_style changes.
BAND_FILL = "#e1e1e1"

# Panel C x-dodge, in years.  Five slots; the iid-Gaussian series -- the one
# the main text quotes and the one the "production w = 10" rule line refers
# to -- takes the CENTRE slot, so it is drawn at the true window length and
# the w = 10 rule passes through it.  Putting iid in an outer slot made the
# headline point sit visibly left of the w = 10 line, i.e. read as w < 10.
DODGE_IID = 0.0
DODGE_AR1 = [-0.55, -0.275, 0.275, 0.55]  # phi = 0.2, 0.4, 0.6, 0.8

SHORT = {
    "Arctic Canada North": "Arctic Can. N",
    "Arctic Canada South": "Arctic Can. S",
    "Greenland Periphery": "Greenland Per.",
}

# Figure geometry, in inches, laid out explicitly so the saved page is
# exactly MID_WIDTH_IN wide (no bbox_inches="tight", which would change
# the width and therefore the in-document text scale).
FIG_W = MID_WIDTH_IN
FIG_H = 6.6
LEFT_IN, RIGHT_PAD_IN = 0.82, 0.10
AX_W_IN = FIG_W - LEFT_IN - RIGHT_PAD_IN
ROWS = {  # name: (bottom_in, height_in)
    "A": (4.57, 1.80),
    "B": (2.52, 1.50),
    "C": (0.42, 1.55),
}
YLABEL_X = -0.135  # axes fraction; identical for all three panels


def _rect(row: str) -> list[float]:
    bottom, height = ROWS[row]
    return [LEFT_IN / FIG_W, bottom / FIG_H, AX_W_IN / FIG_W, height / FIG_H]


def load_tau() -> list[dict]:
    """Regions with a response time in the Stage A recomputation."""
    blob = json.loads(TAU_JSON.read_text())
    regions = [r for r in blob["regions"] if r.get("median_H_bar_m") is not None]
    if len(regions) != 10:
        raise SystemExit(f"expected 10 regions with coverage, got {len(regions)}")
    for r in regions:
        r["short"] = SHORT.get(r["region"], r["region"])
        r["tau"] = [r["balance_gradient"][f"gamma_{g}"]["tau_R_years"] for g in GAMMAS]
        r["b_t"] = [
            abs(r["balance_gradient"][f"gamma_{g}"]["median_b_t_m_we_yr"])
            for g in GAMMAS
        ]
        r["crit_w10"] = r["critical_terminus_ablation_m_we_yr"]["w10"]
        r["crit_w40"] = r["critical_terminus_ablation_m_we_yr"]["w40"]
        r["n_matched"] = r["n_glaciers_matched_ge_1km2"]
        # ratio-of-medians alternative, reported but not plotted
        r["tau_ratio_of_medians"] = [r["median_H_bar_m"] / b for b in r["b_t"]]
    return regions


def spread_labels(y_pts: np.ndarray, gap: float, lo: float, hi: float) -> np.ndarray:
    """Push overlapping label centres apart, keeping the stack inside [lo, hi].

    Averaging an upward and a downward pass keeps the displacement
    symmetric about the targets instead of dumping it all on one side.
    """
    order = np.argsort(y_pts)
    target = y_pts[order].astype(float)

    up = target.copy()
    for i in range(1, len(up)):
        up[i] = max(up[i], up[i - 1] + gap)
    down = target.copy()
    for i in range(len(down) - 2, -1, -1):
        down[i] = min(down[i], down[i + 1] - gap)
    y = 0.5 * (up + down)

    if y[-1] > hi:
        y -= y[-1] - hi
    if y[0] < lo:
        y += lo - y[0]
    out = np.empty_like(y)
    out[order] = y
    return out


def draw_tau(ax, regions: list[dict]) -> None:
    x = np.array(GAMMAS)
    x_end, x_text = 0.01035, 0.01085
    for r in regions:
        ax.plot(x, r["tau"], color=BLUE, lw=0.9, marker="o", ms=2.0,
                mfc="white", mew=0.7, zorder=4, clip_on=False)

    ax.set_yscale("log")
    ax.set_xlim(0.00205, 0.0138)
    ax.set_ylim(8.0, 78.0)
    ax.set_xticks(GAMMAS)
    ax.set_xticklabels(["0.0025", "0.0050", "0.0075", "0.0100"])
    ax.set_yticks([10, 15, 20, 30, 50, 70])
    ax.set_yticklabels(["10", "15", "20", "30", "50", "70"])
    ax.minorticks_off()
    ax.set_xlabel("Assumed balance gradient γ (m w.e. per m per yr)")
    ax.set_ylabel("Median response time τ (yr)")

    # the w = 10 yr window: a band at the foot of the axis.  Drawn with an
    # OPAQUE grey (GRAY_FILL composited on white at 0.45) rather than with
    # alpha, so the saved page carries no PDF transparency group at all --
    # nothing here needs flattening at print.
    ax.axhspan(8.0, WINDOW, color=BAND_FILL, lw=0, zorder=1)
    ax.axhline(WINDOW, color=VERMILLION, lw=0.8, zorder=2)
    ax.text(0.00215, WINDOW * 1.045, "w = 10 yr", color=VERMILLION,
            fontsize=6, ha="left", va="bottom", zorder=6)

    # direct labels at the right end, de-overlapped, with leaders
    ends = np.array([r["tau"][-1] for r in regions])
    y_disp = ax.transData.transform(np.column_stack([np.full_like(ends, 0.01), ends]))[:, 1]
    y0 = ax.transAxes.transform([0, 0])[1]
    y1 = ax.transAxes.transform([0, 1])[1]
    px_per_pt = ax.figure.dpi / 72.0  # display coords are pixels at figure.dpi
    gap = 7.4 * px_per_pt  # 7.4 pt line pitch for 6 pt labels
    # the stack must stay clear of the w = 10 yr band: a label sitting
    # inside it would read as a region that reaches admissibility
    floor_y = ax.transData.transform([0, WINDOW * 1.13])[1]
    placed = spread_labels(y_disp, gap, floor_y, y1 - 3.0 * px_per_pt)
    inv = ax.transData.inverted()
    for r, y_end, y_lab in zip(regions, ends, placed):
        y_data = inv.transform([0, y_lab])[1]
        ax.plot([0.01, x_end, x_text - 0.00012],
                [y_end, y_end, y_data],
                color=GRAY_LINE, lw=0.4, zorder=3, clip_on=False,
                solid_capstyle="butt")
        ax.text(x_text, y_data, r["short"], fontsize=6, color=BLUE,
                va="center", ha="left", zorder=5)


def draw_required(ax, regions: list[dict]) -> None:
    order = sorted(regions, key=lambda r: r["crit_w10"])
    ys = np.arange(len(order))
    for y, r in zip(ys, order):
        ax.plot([r["crit_w40"], r["crit_w10"]], [y, y], color=GRAY_LINE,
                lw=0.6, zorder=2)
    ax.plot([r["crit_w40"] for r in order], ys, ls="none", marker="s", ms=3.0,
            color=BLUE, mfc="white", mew=0.9, zorder=4)
    ax.plot([r["crit_w10"] for r in order], ys, ls="none", marker="o", ms=3.2,
            color=VERMILLION, mfc=VERMILLION, mew=0.0, zorder=4)

    top = order[-1]
    ax.text(top["crit_w10"], ys[-1] + 0.55, "w = 10 yr", color=VERMILLION,
            fontsize=6, ha="center", va="bottom")
    ax.text(top["crit_w40"], ys[-1] + 0.55, "w = 40 yr", color=BLUE,
            fontsize=6, ha="center", va="bottom")

    ax.set_yticks(ys)
    ax.set_yticklabels([r["short"] for r in order])
    ax.set_ylim(-0.7, len(order) - 0.25)
    ax.set_xlim(0.0, 7.8)
    ax.set_xticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Terminus ablation rate required (m w.e. per yr)")


def draw_floor(ax, floor: pd.DataFrame) -> dict:
    sub = floor[floor["detrend"] == DETREND]
    iid = sub[sub["noise_model"] == "iid_gaussian"].sort_values("window")
    windows = iid["window"].to_numpy(dtype=float)

    meta: dict[str, dict] = {}

    for k, phi in enumerate(AR1_PHIS):
        s = sub[(sub["noise_model"] == "ar1") & (sub["phi_or_NA"] == phi)]
        s = s.sort_values("window")
        ax.errorbar(
            s["window"].to_numpy(dtype=float) + DODGE_AR1[k],
            s["fp_rate"], yerr=1.96 * s["fp_se"],
            color=ORANGE, lw=0.7, marker="o", ms=1.9, mfc=ORANGE, mew=0.0,
            elinewidth=0.5, capsize=1.2, capthick=0.5, zorder=3,
        )
        meta[f"ar1_phi_{phi}"] = dict(zip(s["window"].astype(int), s["fp_rate"].round(3)))

    ax.errorbar(
        windows + DODGE_IID, iid["fp_rate"], yerr=1.96 * iid["fp_se"],
        color=BLUE, lw=1.1, marker="o", ms=3.0, mfc="white", mew=0.9,
        elinewidth=0.7, capsize=1.5, capthick=0.6, zorder=5,
    )
    meta["iid_gaussian"] = dict(zip(iid["window"].astype(int), iid["fp_rate"].round(3)))

    ax.set_xlim(8.3, 26.8)
    # A little headroom below zero so the "counting-rule alpha = 0.025" label
    # can sit under its own dotted line without the bottom spine cutting its
    # descenders: the 0.000-0.025 band is 6.2 pt tall and a 6 pt label needs
    # 6.7 pt, so with ylim starting at 0.0 the label overhung the axis by
    # 0.33 pt.  The 0.0 tick still marks the true floor; no data are affected.
    ax.set_ylim(-0.028, 0.45)
    ax.set_xticks([10, 15, 20, 25])
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Rolling-window length w (yr)")
    ax.set_ylabel("False-positive rate")

    # production window
    ax.axvline(WINDOW, color=VERMILLION, lw=0.8, zorder=2)
    ax.text(WINDOW + 0.25, 0.437, "production w = 10", color=VERMILLION,
            fontsize=6, ha="left", va="top")

    # reference levels
    ax.axhline(ALPHA_NOMINAL, color=GRAY_EDGE, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.axhline(ALPHA_COUNTING, color=GRAY_EDGE, lw=0.7, ls=(0, (1, 1.6)), zorder=2)
    ax.text(26.6, ALPHA_NOMINAL + 0.006, "nominal α = 0.05", color=GRAY_EDGE,
            fontsize=6, ha="right", va="bottom")
    ax.text(26.6, ALPHA_COUNTING - 0.006, "counting-rule α = 0.025",
            color=GRAY_EDGE, fontsize=6, ha="right", va="top")

    # direct labels with leaders
    ax.annotate("iid Gaussian", xy=(20 + DODGE_IID, iid["fp_rate"].iloc[2]),
                xytext=(17.4, 0.145), color=BLUE, fontsize=6,
                ha="center", va="top",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=BLUE,
                                shrinkA=1.5, shrinkB=2.5))
    ar_hi = sub[(sub["noise_model"] == "ar1") & (sub["phi_or_NA"] == 0.8)]
    ar_hi = float(ar_hi[ar_hi["window"] == 20]["fp_rate"].iloc[0])
    ax.annotate("AR(1), φ = 0.2–0.8", xy=(20 + DODGE_AR1[-1], ar_hi),
                xytext=(22.2, 0.428), color=ORANGE, fontsize=6,
                ha="center", va="top",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=ORANGE,
                                shrinkA=1.5, shrinkB=3.0))
    return meta


def main() -> int:
    regions = load_tau()
    floor = pd.read_csv(FLOOR_CSV)

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax_a = fig.add_axes(_rect("A"))
    ax_b = fig.add_axes(_rect("B"))
    ax_c = fig.add_axes(_rect("C"))

    draw_tau(ax_a, regions)
    draw_required(ax_b, regions)
    floor_meta = draw_floor(ax_c, floor)

    for ax in (ax_a, ax_b, ax_c):
        ax.yaxis.set_label_coords(YLABEL_X, 0.5)
    panel_label(ax_a, "A", x=-0.175, y=1.02)
    panel_label(ax_b, "B", x=-0.175, y=1.02)
    panel_label(ax_c, "C", x=-0.175, y=1.02)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF)  # no bbox_inches: keep the page exactly MID_WIDTH_IN
    print(f"wrote {OUT_PDF}")

    # cells actually drawn in panel C: the production detrend, iid Gaussian
    # plus the four AR(1) phi values (the file also holds linear/poly3/loess,
    # iid-lognormal and AR(1) phi = 0, none of which is plotted)
    n_cells_plotted = int(
        (
            (floor["detrend"] == DETREND)
            & (
                (floor["noise_model"] == "iid_gaussian")
                | (
                    (floor["noise_model"] == "ar1")
                    & floor["phi_or_NA"].isin(AR1_PHIS)
                )
            )
        ).sum()
    )

    tau_all = [t for r in regions for t in r["tau"]]
    crit10 = [r["crit_w10"] for r in regions]
    crit40 = [r["crit_w40"] for r in regions]
    rom = {
        r["region"]: round(r["tau_ratio_of_medians"][-1], 3) for r in regions
    }
    numbers = {
        "figure": "fig4_admissibility",
        "sources": {
            "panels_A_B": "glacier_outputs/stage_a/a1_4_response_time.json",
            "panel_C": "glacier_outputs/paper/empirical_floor_diagnostic.csv",
            "superseded_and_not_used": (
                "glacier_outputs/paper/response_time_per_region.csv"
            ),
        },
        "summary_convention": (
            "median-of-ratios: every regional value is the median over the "
            "region's matched glaciers of a per-glacier quantity; "
            "tau_R = median_i(H_i/|b_t,i|) and b_crit(w) = median_i(H_i/w) "
            "= median_i(H_i)/w"
        ),
        "n_regions": len(regions),
        # Sample size behind every regional median in A and B.  Recorded
        # because the inclusion rule is only >= 10 matched glaciers and
        # Svalbard passes with 11 -- and Svalbard is the extreme (lowest
        # required ablation) point of panel B.
        "n_matched_glaciers_ge_1km2_by_region": {
            r["region"]: r["n_matched"] for r in regions
        },
        "panel_A": {
            "gamma_sweep_m_we_per_m_per_yr": GAMMAS,
            "y_axis": "log10",
            "tau_R_years_range": [round(min(tau_all), 2), round(max(tau_all), 2)],
            "tau_R_years_by_region": {
                r["region"]: [round(t, 2) for t in r["tau"]] for r in regions
            },
            "window_marked_yr": WINDOW,
            "n_regions_admissible_at_w10_anywhere_in_sweep": sum(
                1 for r in regions if min(r["tau"]) <= WINDOW
            ),
        },
        "panel_B": {
            "required_terminus_ablation_m_we_per_yr_w10": {
                r["region"]: round(r["crit_w10"], 3) for r in regions
            },
            "required_terminus_ablation_m_we_per_yr_w40": {
                r["region"]: round(r["crit_w40"], 3) for r in regions
            },
            "range_w10": [round(min(crit10), 2), round(max(crit10), 2)],
            "range_w40": [round(min(crit40), 2), round(max(crit40), 2)],
        },
        "panel_C": {
            "detrend": DETREND,
            "n_replicates_per_cell": int(floor["n_reps"].iloc[0]),
            # The CSV's "n" column is the surrogate RECORD LENGTH in years
            # (wp19_pipeline_floor_diagnostic.py: N_YEARS = 40, matching the
            # 1985-2024 Landsat record), not a count of cells.  A "cell" is
            # one noise model x detrend x window configuration, i.e. one row.
            "surrogate_record_length_years": int(floor["n"].iloc[0]),
            "n_cells_in_file": int(len(floor)),
            "n_cells_plotted": n_cells_plotted,
            "ci": "mean +/- 1.96 * binomial SE over replicates",
            "x_dodge_years": {
                "iid_gaussian": DODGE_IID,
                **{f"ar1_phi_{p}": d for p, d in zip(AR1_PHIS, DODGE_AR1)},
            },
            "alpha_counting_rule": ALPHA_COUNTING,
            "alpha_nominal": ALPHA_NOMINAL,
            "production_window_yr": WINDOW,
            "fp_rate_by_series_by_window": floor_meta,
        },
        "not_plotted_ratio_of_medians_alternative": {
            "definition": "tau_R = median_i(H_i) / median_i(|b_t,i|)",
            "tau_R_years_at_gamma_0.010": rom,
            "admissible_at_w10_under_this_convention": [
                k for k, v in rom.items() if v <= WINDOW
            ],
        },
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
