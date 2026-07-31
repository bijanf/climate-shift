"""Fig WP8 — wall-to-wall Hugonnet 2021 cross-validation.

Two-panel manuscript figure replacing the old n = 9 validation panel.

    a   Per-region forest of Spearman ρ(ΔAR1, Hugonnet dmdtda) with
        95 % bootstrap CIs.  Classical-dynamics regions (filled blue
        triangle pointing left = negative-side prior) ought to fall
        below the ρ = 0 line; dynamically-buffered regions (open
        orange diamond) ought not to.  This is the regional H1 test.
    b   Joint distribution in the classical-pool only: 2-D
        density of (ΔAR1, dmdtda) with a binned-median trend line.
        Negative slope expected.

Encoding
--------
    classical-dynamics regions  →  Wong blue   #0072B2  filled marker
    dynamically-buffered region →  Wong orange #E69F00  hollow marker
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
CSV = ROOT / "wp8_hugonnet_walltowall.csv"
JSN = ROOT / "wp8_hugonnet_walltowall.json"
OUT_PDF = ROOT / "fig_hugonnet_walltowall.pdf"
OUT_PNG = ROOT / "fig_hugonnet_walltowall.png"

CLASSICAL = "#0072B2"
BUFFERED = "#E69F00"
TEXT = "#111111"
TEXT_DIM = "#444444"

REGION_DISPLAY = {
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
    "South Asia East": ("Himalaya (East)", "buffered", "X"),
    "South Asia West": ("Karakoram", "buffered", "d"),
    "Iceland": ("Iceland", "buffered", "8"),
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
            "axes.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_DIM,
            "ytick.color": TEXT_DIM,
        }
    )


def boot_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    rhos = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r, _ = stats.spearmanr(x[idx], y[idx])
        rhos[i] = r
    return float(np.quantile(rhos, 0.025)), float(np.quantile(rhos, 0.975))


def main() -> None:
    apply_theme()
    df = pd.read_csv(CSV)
    assert_unique(df, context="fig_walltowall source")
    js = json.loads(JSN.read_text())

    # ── Build per-region forest table ────────────────────────────
    rows = []
    for region, (name, regime, marker) in REGION_DISPLAY.items():
        sub = df[df["glacier_region"] == region]
        if len(sub) < 50:
            continue
        rho, p = stats.spearmanr(sub["delta_ar1"], sub["dmdtda"])
        lo, hi = boot_ci(sub["delta_ar1"].values, sub["dmdtda"].values)
        rows.append(
            dict(
                region=region,
                name=name,
                regime=regime,
                marker=marker,
                n=len(sub),
                rho=rho,
                p=p,
                lo=lo,
                hi=hi,
            )
        )
    forest = pd.DataFrame(rows).sort_values("rho").reset_index(drop=True)

    # ── Figure ───────────────────────────────────────────────────
    fig = plt.figure(figsize=(11.0, 5.0), dpi=160)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 0.95], wspace=0.32, left=0.075, right=0.985, top=0.90, bottom=0.13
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
        face = c if row.regime == "classical" else "white"
        edge = c
        ax_a.scatter(
            row.rho,
            yi,
            marker=row.marker,
            s=85,
            facecolors=face,
            edgecolors=edge,
            linewidths=1.1,
            zorder=4,
        )
    ax_a.axvline(0, color="#888", lw=0.6, zorder=2)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(
        [f"{r['name']}   ({r.n:,})" for _, r in forest.iterrows()],
        fontsize=8.5,
    )
    for yi, row in forest.iterrows():
        tag = "***" if row.p < 1e-3 else "**" if row.p < 1e-2 else "*" if row.p < 0.05 else ""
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
    ax_a.set_xlim(-0.18, 0.26)
    ax_a.set_xlabel(
        r"Spearman $\rho\,(\Delta\mathrm{AR1},\ "
        r"\dot m_{\mathrm{geod}})$",
        fontsize=10,
    )
    ax_a.text(
        -0.27,
        1.04,
        "a",
        transform=ax_a.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # Panel (b) — classical-pool joint density
    cls = df[
        df["glacier_region"].map(lambda r: REGION_DISPLAY.get(r, ("", "", ""))[1] == "classical")
    ]
    cls = cls.dropna(subset=["delta_ar1", "dmdtda"])
    x = cls["delta_ar1"].values
    y_ = cls["dmdtda"].values
    # Trim 1st-99th percentile for plotting
    xlo, xhi = np.quantile(x, [0.01, 0.99])
    ylo, yhi = np.quantile(y_, [0.01, 0.99])
    mask = (x >= xlo) & (x <= xhi) & (y_ >= ylo) & (y_ <= yhi)
    hb = ax_b.hexbin(x[mask], y_[mask], gridsize=42, cmap="Blues", mincnt=1, linewidths=0.0)
    ax_b.axhline(0, color="#888", lw=0.5, zorder=2)
    ax_b.axvline(0, color="#888", lw=0.5, zorder=2)

    # Binned median line
    bins = np.linspace(xlo, xhi, 14)
    bc = 0.5 * (bins[:-1] + bins[1:])
    meds = np.array(
        [
            np.median(y_[(x >= bins[i]) & (x < bins[i + 1])])
            if ((x >= bins[i]) & (x < bins[i + 1])).sum() >= 30
            else np.nan
            for i in range(len(bc))
        ]
    )
    ax_b.plot(bc, meds, color=CLASSICAL, lw=1.6, zorder=5, solid_capstyle="round")
    ax_b.scatter(
        bc, meds, marker="o", s=22, c=CLASSICAL, edgecolors="white", linewidths=0.8, zorder=6
    )

    rho = js["classical_pool"]["rho_delta_ar1"]
    p = js["classical_pool"]["p_delta_ar1"]
    n = js["classical_pool"]["n"]
    lo = js["classical_pool"]["ci_lo_delta_ar1"]
    hi = js["classical_pool"]["ci_hi_delta_ar1"]

    ax_b.set_xlim(xlo, xhi)
    ax_b.set_ylim(ylo, yhi)
    ax_b.set_xlabel(r"$\Delta\mathrm{AR1}$ (late $-$ early window)", fontsize=10)
    ax_b.set_ylabel(
        r"Hugonnet 2021  $\dot m_{\mathrm{geod}}$  "
        r"(m w.e. yr$^{-1}$)",
        fontsize=10,
    )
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

    # Shared legend strip at the top
    handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor=CLASSICAL,
            markeredgecolor=CLASSICAL,
            markersize=8,
            label="classical-dynamics region",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=BUFFERED,
            markeredgewidth=1.1,
            markersize=7,
            label="dynamically-buffered region",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#888",
            lw=0,
            markersize=6,
            label=r"median (95 % bootstrap CI)",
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
    print(f"classical-pool ρ = {rho:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {p:.2e}, n = {n:,}")


if __name__ == "__main__":
    main()
