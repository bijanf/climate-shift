"""WP4 — Bimodality of retreat rates + per-region regime-shift histograms.

Two questions:

  Q1.  Is the per-region distribution of retreat rates bimodal? A bistable
       cryospheric state predicts two attractors — "still tracking
       climate" (small retreat rate) and "in terminal collapse" (large
       retreat rate) — separated by a forbidden zone.  We test with the
       Hartigan dip test on per-glacier ``retreat_rate_km2_per_year``.

  Q2.  When did regime shifts occur?  The Pettitt change-point year was
       computed per glacier in WP3.  We aggregate per region — the
       distribution shows whether a region experienced a coordinated
       "cliff" decade (mode at e.g. 2005) or diffuse, asynchronous loss.

Output
------
``glacier_outputs/paper/bimodality_regimes_summary.csv`` — one row per
region with dip statistic, dip p-value, and the 25/50/75 percentile of
regime-shift years.

``glacier_outputs/paper/fig_regime_shifts.png`` — per-region histogram
of regime-shift years overlaid with the regional median.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
SUMMARY = ROOT / "bimodality_regimes_summary.csv"
FIG = ROOT / "fig_regime_shifts.png"


# ─────────────────────────────────────────────────────────────────────
# Bimodality test via Gaussian-mixture BIC comparison
# ─────────────────────────────────────────────────────────────────────
#
# We fit one-component and two-component Gaussian mixtures to the retreat-
# rate distribution and compare BIC.  A negative ΔBIC = BIC(2) − BIC(1)
# is evidence that two modes are preferred even after the parsimony
# penalty.  We also report Ashman's D, the standardised separation between
# the two modes — D > 2 means the two Gaussians overlap less than 5 %
# (Ashman et al. 1994), a hard-bimodal regime.

from sklearn.mixture import GaussianMixture

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique


def gmm_bimodality(values: np.ndarray, seed: int = 0):
    """Test the bimodality of ``values`` via 1- vs 2-component GMM BIC.

    Returns
    -------
    dict
        ``dBIC``: BIC(2) − BIC(1) (negative = bimodal)
        ``ashman_D``: standardised mode separation
        ``mean_lo``, ``mean_hi``: the two GMM component means
        ``w_lo``, ``w_hi``: mixture weights
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return dict(
            dBIC=np.nan, ashman_D=np.nan, mean_lo=np.nan, mean_hi=np.nan, w_lo=np.nan, w_hi=np.nan
        )
    X = x.reshape(-1, 1)
    g1 = GaussianMixture(n_components=1, random_state=seed).fit(X)
    g2 = GaussianMixture(n_components=2, random_state=seed, n_init=4, max_iter=400).fit(X)
    dBIC = g2.bic(X) - g1.bic(X)
    mu = g2.means_.ravel()
    sd = np.sqrt(g2.covariances_.ravel())
    w = g2.weights_.ravel()
    order = np.argsort(mu)
    mu_lo, mu_hi = mu[order]
    sd_lo, sd_hi = sd[order]
    w_lo, w_hi = w[order]
    # Ashman's D = sqrt(2) * |mu1 - mu2| / sqrt(sd1^2 + sd2^2)
    ashman = np.sqrt(2) * abs(mu_hi - mu_lo) / np.sqrt(sd_lo**2 + sd_hi**2)
    return dict(
        dBIC=float(dBIC),
        ashman_D=float(ashman),
        mean_lo=float(mu_lo),
        mean_hi=float(mu_hi),
        w_lo=float(w_lo),
        w_hi=float(w_hi),
    )


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────


def main():
    df = pd.read_csv(RES)
    assert_unique(df, context="bimodality metrics")
    print(f"loaded {len(df):,} glaciers from {RES.name}")
    df = df.dropna(subset=["retreat_rate_km2_per_year", "regime_shift_year", "glacier_region"])
    df = df[df.regime_shift_year > 1985]
    print(f"  {len(df):,} after dropping NaN retreat & regime-shift years")

    rows = []
    regions = sorted(df.glacier_region.unique())
    for r in regions:
        g = df[df.glacier_region == r]
        if len(g) < 30:
            continue
        retreat_rates = g.retreat_rate_km2_per_year.values
        # Filter outliers (top 1 %) to keep dip test stable
        cap = np.percentile(retreat_rates, 99)
        retreat_rates = retreat_rates[retreat_rates <= cap]

        bim = gmm_bimodality(retreat_rates, seed=hash(r) & 0xFFFF)
        rs_years = g.regime_shift_year.values
        rs_p = g.regime_shift_p.values
        sig = rs_p < 0.10
        rows.append(
            dict(
                region=r,
                n_glaciers=len(g),
                dBIC=bim["dBIC"],
                ashman_D=bim["ashman_D"],
                mode_lo=bim["mean_lo"],
                mode_hi=bim["mean_hi"],
                weight_lo=bim["w_lo"],
                weight_hi=bim["w_hi"],
                bimodal=(bim["dBIC"] < -10) and (bim["ashman_D"] > 2.0),
                regime_shift_q25=np.percentile(rs_years, 25),
                regime_shift_q50=np.percentile(rs_years, 50),
                regime_shift_q75=np.percentile(rs_years, 75),
                frac_signif_pettitt=float(sig.mean()),
                median_rs_year_signif=(
                    float(np.median(rs_years[sig])) if sig.sum() > 0 else np.nan
                ),
            )
        )

    summary = pd.DataFrame(rows).sort_values("regime_shift_q50").reset_index(drop=True)
    summary.to_csv(SUMMARY, index=False)
    print(f"\nwrote {SUMMARY}\n")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ── Figure: regional histogram of regime-shift years ────────────
    n_regions = len(summary)
    n_cols = 3
    n_rows = int(np.ceil(n_regions / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 1.8 * n_rows), dpi=130, sharex=True)
    axes = np.atleast_2d(axes).ravel()
    plt.subplots_adjust(hspace=0.45, wspace=0.20, left=0.06, right=0.98, top=0.96, bottom=0.07)

    bins = np.arange(1986, 2025, 1)
    for i, (_, row) in enumerate(summary.iterrows()):
        ax = axes[i]
        g = df[df.glacier_region == row.region]
        rs = g.regime_shift_year.values
        sig_mask = g.regime_shift_p.values < 0.10
        ax.hist(rs, bins=bins, color="#cccccc", edgecolor="none")
        ax.hist(
            rs[sig_mask],
            bins=bins,
            color="#9D0208",
            edgecolor="none",
            label=f"p<0.10  (n={int(sig_mask.sum()):,})",
        )
        ax.axvline(row.regime_shift_q50, color="#0F4C5C", lw=1.2, ls="--")
        ax.set_title(
            f"{row.region}  (n={int(row.n_glaciers):,})\n"
            f"median shift = {int(row.regime_shift_q50)};   "
            f"frac sig = {row.frac_signif_pettitt:.0%}",
            fontsize=8,
        )
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(loc="upper left", fontsize=6.5, framealpha=0.7)

    for j in range(n_regions, len(axes)):
        axes[j].set_visible(False)

    fig.text(0.5, 0.005, "Pettitt regime-shift year per glacier", ha="center", fontsize=10)
    fig.savefig(FIG, dpi=150)
    print(f"\nsaved {FIG}")


if __name__ == "__main__":
    main()
