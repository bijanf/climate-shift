"""Figure 4 — the response-time admissibility criterion.

Panels (Science Advances 2-column width 12.1 cm, 3 stacked):
    A   Per-region effective response time tau_R (Johannesson 1989;
        median dot, IQR whisker), log axis, with the 10-yr rolling
        window and the 40-yr record length marked.
    B   Window-to-response-time ratio w/tau_R as a function of window
        length w, one line per region (log-log; slope-1 lines). The
        shaded band is the admissible regime w >= tau_R: it reads as
        "what record length would each region need". No region reaches
        it within the satellite era.
    C   False-positive rate of the production CSD pipeline vs window
        length under pure-noise surrogates (iid Gaussian and AR(1)
        phi = 0.2-0.8, linear detrend), alpha = 0.05 reference.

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
    GRAY_LINE,
    MID_WIDTH_IN,
    ORANGE,
    SKY,
    VERMILLION,
    WONG,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
TAU_CSV = PAPER / "response_time_per_region.csv"
FLOOR_CSV = PAPER / "empirical_floor_diagnostic.csv"
OUT_PDF = ROOT / "paper/figures/fig4_admissibility.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig4_admissibility.caption_numbers.json"

RECORD_YEARS = 40
WINDOW_YEARS = 10


def draw_tau(ax, tau: pd.DataFrame) -> None:
    tau = tau.sort_values("tau_R_years_johannesson").reset_index(drop=True)
    ys = np.arange(len(tau))
    med = tau["tau_R_years_johannesson"]
    half = tau["tau_R_iqr"] / 2.0
    lo = np.maximum(med - half, 5.0)
    ax.hlines(ys, lo, med + half, color=BLUE, lw=0.9, zorder=3)
    ax.plot(med, ys, "o", color=BLUE, ms=3.0, mfc="white", mew=0.9,
            ls="none", zorder=4)
    ax.axvline(WINDOW_YEARS, color=VERMILLION, lw=0.8, zorder=2)
    ax.axvline(RECORD_YEARS, color=GRAY_EDGE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [r.replace("Arctic Canada", "Arctic Can.") for r in tau["region"]]
    )
    ax.set_xlabel(r"Response time $\tau_R$ (yr)")
    ax.set_xlim(5, 400)
    ax.tick_params(axis="y", length=0)


def draw_ratio(ax, tau: pd.DataFrame) -> None:
    w = np.logspace(np.log10(5), np.log10(400), 100)
    ax.axhspan(1.0, 20.0, color=GRAY_LINE, alpha=0.15, lw=0, zorder=1)
    named = {
        "Caucasus and Middle East": (ORANGE, "Caucasus"),
        "Arctic Canada North": (SKY, "Arctic Can. North"),
    }
    for _, r in tau.iterrows():
        t = r["tau_R_years_johannesson"]
        color, label = named.get(r["region"], (GRAY_LINE, None))
        lw = 1.0 if label else 0.5
        ax.plot(w, w / t, color=color, lw=lw, zorder=3 if label else 2)
        if label:
            ax.text(410, 400 / t, label, color=color, fontsize=5,
                    va="center", ha="left", clip_on=False)
    ax.axvline(RECORD_YEARS, color=GRAY_EDGE, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ax.axhline(1.0, color=GRAY_EDGE, lw=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(5, 400)
    ax.set_ylim(0.03, 12)
    ax.set_xlabel("Window length $w$ (yr)")
    ax.set_ylabel(r"$w\,/\,\tau_R$")


def draw_floor(ax, floor: pd.DataFrame) -> dict:
    floor = floor[floor["detrend"] == "linear"]
    series = [("iid_gaussian", None, GRAY_EDGE, "iid Gaussian")]
    phis = [0.2, 0.4, 0.6, 0.8]
    for phi, color in zip(phis, WONG):
        series.append(("ar1", phi, color, rf"AR(1) $\phi$={phi}"))
    meta = {}
    for model, phi, color, label in series:
        if phi is None:
            sub = floor[floor["noise_model"] == model]
        else:
            sub = floor[(floor["noise_model"] == model) & (floor["phi_or_NA"] == phi)]
        sub = sub.sort_values("window")
        ax.errorbar(
            sub["window"], sub["fp_rate"], yerr=1.96 * sub["fp_se"],
            color=color, lw=1.0, ms=2.6, marker="o", mfc="white", mew=0.8,
            capsize=1.5, capthick=0.6, elinewidth=0.6, label=label, zorder=3,
        )
        meta[label] = dict(zip(sub["window"].astype(int), sub["fp_rate"]))
    ax.axhline(0.05, color=GRAY_EDGE, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.set_xticks([10, 15, 20, 25])
    ax.set_ylim(0, 0.65)
    ax.set_xlabel("Window length $w$ (yr)")
    ax.set_ylabel("False-positive rate")
    ax.legend(loc="upper left", ncols=2)
    return meta


def main() -> int:
    tau = pd.read_csv(TAU_CSV)
    floor = pd.read_csv(FLOOR_CSV)

    fig = plt.figure(figsize=(MID_WIDTH_IN, 6.6))
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.15, 1.0, 1.0], hspace=0.45,
        left=0.24, right=0.93, top=0.98, bottom=0.07,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    draw_tau(ax_a, tau)
    draw_ratio(ax_b, tau)
    floor_meta = draw_floor(ax_c, floor)

    panel_label(ax_a, "A", x=-0.30)
    panel_label(ax_b, "B", x=-0.30)
    panel_label(ax_c, "C", x=-0.30)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print(f"wrote {OUT_PDF}")

    numbers = {
        "tau_R_range": [float(tau["tau_R_years_johannesson"].min()),
                        float(tau["tau_R_years_johannesson"].max())],
        "w10_over_tauR_range": [float(tau["w10_over_tauR"].min()),
                                float(tau["w10_over_tauR"].max())],
        "record_years": RECORD_YEARS,
        "floor_fp_rates": floor_meta,
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
