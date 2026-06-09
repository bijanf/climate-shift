"""Supplementary figure: per-glacier surface-albedo feedback chain.

Four-panel scatter showing:
  A  warming -> less albedo            (rho = -0.39)
  B  less albedo -> more SW absorbed   (rho = -0.63)
  C  warming -> more SW absorbed       (rho = +0.28)
  D  retreat -> SW absorbed (breakdown) (rho = -0.10, wrong sign)

Panel D is the punchline: the chain is real but does not transfer
to retreat at the ERA5 footprint, indicating water-vapour /
cloud feedbacks compete with the albedo feedback over rapidly
retreating glaciers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")


def hexbin_panel(ax, x, y, xlabel, ylabel, label):
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    rho, p = stats.spearmanr(x, y)
    # robust 1-99% limits to avoid extreme outliers dominating
    xlo, xhi = np.quantile(x, [0.01, 0.99])
    ylo, yhi = np.quantile(y, [0.01, 0.99])
    hb = ax.hexbin(
        x,
        y,
        gridsize=60,
        extent=(xlo, xhi, ylo, yhi),
        cmap="viridis",
        mincnt=1,
        bins="log",
    )
    inl = (x >= xlo) & (x <= xhi) & (y >= ylo) & (y <= yhi)
    fit = stats.linregress(x[inl], y[inl])
    xs = np.array([xlo, xhi])
    ax.plot(xs, fit.intercept + fit.slope * xs, color="white", lw=1.6, zorder=4)
    ax.plot(xs, fit.intercept + fit.slope * xs, color="#222", lw=1.0, ls="--", zorder=5)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(label, fontsize=10, loc="left", pad=4, fontweight="bold")
    return rho, p, len(x), hb


def main():
    base = pd.read_csv(ROOT / "era5_seb" / "per_glacier_with_precip_and_seb.csv")
    albedo = pd.read_csv(ROOT / "era5_seb" / "per_glacier_era5_albedo.csv")
    df = base.merge(albedo, on="glac_id", how="inner")
    print(f"Joined: {len(df):,} glaciers")

    A = "era5_forecast_albedo_trend_per_decade"
    SW = "era5_surface_net_solar_radiation_sum_trend_per_decade"
    T = "era5_temperature_2m_trend_per_decade"
    R = "retreat_rate_km2_per_year"

    df = df.dropna(subset=[A, SW, T, R])
    print(f"After dropna: {len(df):,}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333",
            "axes.labelcolor": "#111",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.5))
    fig.subplots_adjust(hspace=0.35, wspace=0.32)

    rhoA, pA, nA, hb1 = hexbin_panel(
        axes[0, 0],
        df[T].values,
        df[A].values,
        r"$\Delta T_{\mathrm{ERA5}}$ (°C / decade)",
        r"$\Delta \alpha$ (per decade)",
        "(a)",
    )

    rhoB, pB, nB, _ = hexbin_panel(
        axes[0, 1],
        df[A].values,
        df[SW].values,
        r"$\Delta \alpha$ (per decade)",
        r"$\Delta \mathrm{SW_{net}}$ (J m$^{-2}$ / decade)",
        "(b)",
    )

    rhoC, pC, nC, _ = hexbin_panel(
        axes[1, 0],
        df[T].values,
        df[SW].values,
        r"$\Delta T_{\mathrm{ERA5}}$ (°C / decade)",
        r"$\Delta \mathrm{SW_{net}}$ (J m$^{-2}$ / decade)",
        "(c)",
    )

    rhoD, pD, nD, _ = hexbin_panel(
        axes[1, 1],
        df[R].values,
        df[SW].values,
        r"retreat rate (km$^2$ / year)",
        r"$\Delta \mathrm{SW_{net}}$ (J m$^{-2}$ / decade)",
        "(d)",
    )

    print(
        f"  panel correlations:  a:rho={rhoA:+.3f} p={pA:.2e} n={nA};  "
        f"b:rho={rhoB:+.3f} p={pB:.2e} n={nB};  "
        f"c:rho={rhoC:+.3f} p={pC:.2e} n={nC};  "
        f"d:rho={rhoD:+.3f} p={pD:.2e} n={nD}"
    )

    cax = fig.add_axes([0.92, 0.12, 0.012, 0.76])
    cb = fig.colorbar(hb1, cax=cax)
    cb.set_label("glaciers per hexbin (log scale)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    out_pdf = ROOT / "figS_feedback_chain.pdf"
    out_png = ROOT / "figS_feedback_chain.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


if __name__ == "__main__":
    main()
