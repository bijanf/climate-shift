"""Figure 2 — rank, not magnitude: the area-mass decoupling (hero figure).

Panels (Science Advances full width, 18.4 cm):
    A   Hexbin of size-normalised area change rate (%/yr, GLIMS db_area
        denominator) vs Hugonnet 2000-2020 specific mass balance
        (m w.e./yr), with binned conditional median and the OLS fit.
        The flat conditional median is the punchline.
    B   The same pairs rank-transformed (percentiles). The A-to-B
        contrast IS the claim: area orders glaciers by mass loss but
        does not predict its magnitude.
    C   Per-region forest, two estimators on shared rows: direct
        Spearman rho(area %/yr, dmdtda) and rho(delta AR1, dmdtda)
        (rolling-indicator comparison). Bootstrap 95% CIs. These are
        two different claims and are drawn as two series, not merged.
    D   wp14 permutation null of the regional rho spread with the
        observed value marked.

No in-figure statistic boxes; all numbers go to the caption JSON.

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
    ORANGE,
    VERMILLION,
    apply_style,
    panel_label,
)

apply_style()
import matplotlib.pyplot as plt

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs/paper"
MATCHED = PAPER / "validation/hugonnet_matched.csv"
WALLTOWALL = PAPER / "wp8_hugonnet_walltowall.csv"
PERM_NULL = PAPER / "permutation_null_distribution.csv"
PERM_JSON = PAPER / "permutation_test_regions.json"
OUT_PDF = ROOT / "paper/figures/fig2_decoupling.pdf"
OUT_NUMBERS = ROOT / "paper/figures/fig2_decoupling.caption_numbers.json"

MIN_N_REGION = 50
N_BOOT = 2000
RNG = np.random.default_rng(42)


def load_pairs() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    assert_unique(df, keys=("glac_id", "period"), context="fig2 matched")
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_area_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_area_pct_yr", "dmdtda"])
    df = df[np.isfinite(df["frac_area_pct_yr"]) & np.isfinite(df["dmdtda"])]
    return df


def boot_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    rho = stats.spearmanr(x, y)[0]
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = RNG.integers(0, len(x), len(x))
        boot[i] = stats.spearmanr(x[idx], y[idx])[0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(rho), float(lo), float(hi)


def conditional_median(x: np.ndarray, y: np.ndarray, n_bins: int = 20,
                       lo_q: float = 0.5, hi_q: float = 99.5):
    edges = np.percentile(x, np.linspace(lo_q, hi_q, n_bins + 1))
    edges = np.unique(edges)
    centers, medians = [], []
    for a, b in pairwise(edges):
        m = (x >= a) & (x < b)
        if m.sum() >= 30:
            centers.append(np.median(x[m]))
            medians.append(np.median(y[m]))
    return np.array(centers), np.array(medians)


def draw_hexbin(ax, x, y, xlabel, ylabel, xlim, ylim, legend=True):
    hb = ax.hexbin(
        x, y, gridsize=45, cmap="Greys", mincnt=1, linewidths=0.1,
        extent=(*xlim, *ylim), bins="log", rasterized=True, zorder=1,
    )
    cx, cy = conditional_median(x, y)
    ax.plot(cx, cy, color=VERMILLION, lw=1.3, zorder=5, label="Conditional median")
    fit = stats.linregress(x, y)
    gx = np.array(xlim)
    ax.plot(gx, fit.intercept + fit.slope * gx, color=BLUE, lw=1.0,
            ls="--", zorder=4, label="OLS fit")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        ax.legend(loc="lower right")
    return hb


def draw_forest(ax, pairs: pd.DataFrame, wall: pd.DataFrame) -> dict:
    rows = []
    for region, sub in pairs.groupby("glacier_region"):
        if len(sub) < MIN_N_REGION:
            continue
        rho, lo, hi = boot_spearman(
            sub["frac_area_pct_yr"].to_numpy(), sub["dmdtda"].to_numpy()
        )
        rows.append({"region": region, "kind": "direct", "rho": rho, "lo": lo,
                     "hi": hi, "n": len(sub)})
    for region, sub in wall.dropna(subset=["delta_ar1", "dmdtda"]).groupby("glacier_region"):
        if len(sub) < MIN_N_REGION:
            continue
        rho, lo, hi = boot_spearman(sub["delta_ar1"].to_numpy(), sub["dmdtda"].to_numpy())
        rows.append({"region": region, "kind": "ar1", "rho": rho, "lo": lo,
                     "hi": hi, "n": len(sub)})
    table = pd.DataFrame(rows)

    order = (
        table.loc[table["kind"] == "direct"]
        .sort_values("rho")["region"]
        .tolist()
    )
    # Regions present only in the AR1 set keep their own block at the top.
    for r in table.loc[table["kind"] == "ar1", "region"]:
        if r not in order:
            order.append(r)

    ypos = {r: i for i, r in enumerate(order)}
    offsets = {"direct": +0.18, "ar1": -0.18}
    colors = {"direct": BLUE, "ar1": ORANGE}
    markers = {"direct": "o", "ar1": "D"}
    labels = {
        "direct": r"$\rho$(area %/yr, $\dot m$)",
        "ar1": r"$\rho$($\Delta$AR1, $\dot m$)",
    }
    for kind in ("direct", "ar1"):
        sub = table[table["kind"] == kind]
        ys = np.array([ypos[r] for r in sub["region"]]) + offsets[kind]
        ax.hlines(ys, sub["lo"], sub["hi"], color=colors[kind], lw=0.8, zorder=3)
        ax.plot(sub["rho"], ys, markers[kind], color=colors[kind], ms=3.0,
                mfc="white", mew=0.8, zorder=4, ls="none", label=labels[kind])
    ax.axvline(0, color=GRAY_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([r.replace("Arctic Canada", "Arctic Can.") for r in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(r"Spearman $\rho$ vs mass balance")
    ax.legend(loc="lower right")
    ax.tick_params(axis="y", length=0)
    return {
        "forest": table.to_dict(orient="records"),
        "region_order": order,
    }


def draw_permutation(ax) -> dict:
    null = pd.read_csv(PERM_NULL)["null_spread"].to_numpy()
    meta = json.loads(PERM_JSON.read_text())
    ax.hist(null[np.isfinite(null)], bins=50, color=GRAY_FILL,
            edgecolor=GRAY_EDGE, linewidth=0.3)
    ax.axvline(meta["observed_test_statistic"], color=VERMILLION, lw=1.2)
    ax.set_xlabel(r"Regional $\rho$ spread (max $-$ min)")
    ax.set_ylabel("Permutations")
    return {
        "observed_spread": meta["observed_test_statistic"],
        "p_empirical": meta["p_empirical"],
        "n_permutations": meta["n_permutations"],
    }


def main() -> int:
    pairs = load_pairs()
    print(f"pairs: {len(pairs):,} glaciers ({pairs.glac_id.nunique():,} unique)")
    wall = pd.read_csv(WALLTOWALL, low_memory=False)
    assert_unique(wall, context="fig2 walltowall")

    x = pairs["frac_area_pct_yr"].to_numpy()
    y = pairs["dmdtda"].to_numpy()
    rho_all = float(stats.spearmanr(x, y)[0])
    fit = stats.linregress(x, y)
    print(f"  global: rho={rho_all:+.4f}  R2={fit.rvalue ** 2:.4f}")

    xlim = tuple(np.percentile(x, [0.5, 99.5]))
    ylim = tuple(np.percentile(y, [0.5, 99.5]))

    fig = plt.figure(figsize=(FULL_WIDTH_IN, 5.6))
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.32,
        left=0.09, right=0.98, top=0.97, bottom=0.08,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_hexbin(
        ax_a, x, y,
        xlabel="Area change rate (% yr$^{-1}$)",
        ylabel=r"Specific mass balance $\dot m$ (m w.e. yr$^{-1}$)",
        xlim=xlim, ylim=ylim,
    )
    rx = stats.rankdata(x) / len(x) * 100.0
    ry = stats.rankdata(y) / len(y) * 100.0
    draw_hexbin(
        ax_b, rx, ry,
        xlabel="Area change rate (percentile)",
        ylabel=r"$\dot m$ (percentile)",
        xlim=(0, 100), ylim=(0, 100), legend=False,
    )
    forest_meta = draw_forest(ax_c, pairs, wall)
    perm_meta = draw_permutation(ax_d)

    panel_label(ax_a, "A", x=-0.20)
    panel_label(ax_b, "B", x=-0.20)
    panel_label(ax_c, "C", x=-0.42)
    panel_label(ax_d, "D", x=-0.20)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", dpi=300)
    print(f"wrote {OUT_PDF}")

    numbers = {
        "n_pairs": int(len(pairs)),
        "spearman_rho_global": rho_all,
        "r_squared_global": float(fit.rvalue**2),
        "pearson_r_global": float(fit.rvalue),
        **perm_meta,
        **forest_meta,
    }
    OUT_NUMBERS.write_text(json.dumps(numbers, indent=2) + "\n")
    print(f"wrote {OUT_NUMBERS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
