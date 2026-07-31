#!/usr/bin/env python
"""WP10 — Power analysis for "buffered" glacier regions.

Reviewer concern: "buffered" interpretation may be indistinguishable from
"underpowered". This script tests, via Monte-Carlo simulation under a
Gaussian-copula model preserving the empirical marginals, whether each
buffered region could have detected a classical-magnitude CSD signal
(Spearman rho ~ 0.22, the median of Greenland Periphery / Arctic Canada
North / Arctic Canada South) at alpha = 0.05 with at least 80% power.

Outputs
-------
glacier_outputs/paper/regional_power_analysis.csv
glacier_outputs/paper/regional_power_analysis_summary.json
paper/figures/fig_power_analysis.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

# ---------------------------------------------------------------------------
# Springer Nature figure rcParams (sans-serif 6-7 pt, TrueType, vector PDF)
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.format": "pdf",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROOT = Path("/home/bijanf/Documents/climate_shift")
DATA_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/regional_power_analysis.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/regional_power_analysis_summary.json"
OUT_FIG = ROOT / "paper/figures/fig_power_analysis.pdf"

BUFFERED_REGIONS = ["Central Asia", "Scandinavia", "Low Latitudes", "Svalbard"]
CLASSICAL_REGIONS = [
    "Greenland Periphery",
    "Arctic Canada North",
    "Arctic Canada South",
]

RHO_GRID = [0.10, 0.15, 0.20, 0.22, 0.25, 0.30]
N_SIM = 2000
ALPHA = 0.05
SEED = 42

# Wong colour-blind safe palette (sufficient for 4 regions)
WONG = {
    "Central Asia": "#0072B2",  # blue
    "Scandinavia": "#D55E00",  # vermillion
    "Low Latitudes": "#009E73",  # bluish green
    "Svalbard": "#CC79A7",  # reddish purple
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def gaussian_copula_sample(n, rho, F_samples, E_samples, rng):
    """Generate (frac_loss, delta_ar1) pairs with Spearman ~ rho.

    Strategy: draw (Z1, Z2) ~ MVN(0, Sigma) with Sigma diagonal-1 and
    off-diagonal r_pearson chosen so that the induced Spearman rank
    correlation on the standard normals is rho. For a bivariate normal
    rho_S = (6 / pi) * arcsin(r_pearson / 2)  ==>  r_pearson = 2 * sin(pi * rho_S / 6).
    Then map U_i = Phi(Z_i) and read out the empirical quantiles of F and E.
    This preserves both empirical marginals exactly while inducing the
    target rank correlation.
    """
    r_pearson = 2.0 * np.sin(np.pi * rho / 6.0)
    cov = np.array([[1.0, r_pearson], [r_pearson, 1.0]])
    Z = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=n)
    U = stats.norm.cdf(Z)
    # Empirical quantile transform via percentile of the U-position
    F_sorted = np.sort(F_samples)
    E_sorted = np.sort(E_samples)
    nF = F_sorted.size
    nE = E_sorted.size
    iF = np.clip((U[:, 0] * nF).astype(int), 0, nF - 1)
    iE = np.clip((U[:, 1] * nE).astype(int), 0, nE - 1)
    frac_loss = F_sorted[iF]
    delta_resid = E_sorted[iE]
    return frac_loss, delta_resid


def run_power_for_region(name, sub, rng):
    """Return a dict of power results for one region."""
    F = sub["frac_loss"].to_numpy()
    delta = sub["delta_ar1"].to_numpy()
    mean_delta = float(np.mean(delta))
    E = delta - mean_delta  # mean-centred residuals
    n = len(sub)

    # Observed Spearman rho on this region (frac_loss vs delta_ar1)
    rho_obs, p_obs = stats.spearmanr(F, delta)

    # Sanity check of the copula: simulate ONE big sample at each rho and
    # confirm the realised Spearman is close to rho_true
    calibration = {}
    for rho_true in RHO_GRID:
        fl_big, dr_big = gaussian_copula_sample(20000, rho_true, F, E, rng)
        rho_chk, _ = stats.spearmanr(fl_big, dr_big)
        calibration[rho_true] = float(rho_chk)

    powers = {}
    for rho_true in RHO_GRID:
        n_sig = 0
        for _ in range(N_SIM):
            fl_sim, dr_resid_sim = gaussian_copula_sample(n, rho_true, F, E, rng)
            dr_sim = dr_resid_sim + mean_delta
            rho_s, p_s = stats.spearmanr(fl_sim, dr_sim)
            if np.isnan(rho_s):
                continue
            if (p_s < ALPHA) and (np.sign(rho_s) == np.sign(rho_true)):
                n_sig += 1
        powers[rho_true] = n_sig / N_SIM

    # Minimum detectable effect at >= 80% power (linear interpolation over rho_grid)
    rhos = np.array(RHO_GRID)
    pwrs = np.array([powers[r] for r in RHO_GRID])
    if pwrs.max() < 0.80:
        mde = np.nan  # not achieved even at rho=0.30
    elif pwrs.min() >= 0.80:
        mde = float(rhos.min())  # already powered at smallest tested rho
    else:
        # locate first index where power crosses 0.80
        idx = np.searchsorted(pwrs, 0.80)
        if idx == 0:
            mde = float(rhos[0])
        else:
            r1, r2 = rhos[idx - 1], rhos[idx]
            p1, p2 = pwrs[idx - 1], pwrs[idx]
            if p2 == p1:
                mde = float(r2)
            else:
                mde = float(r1 + (0.80 - p1) * (r2 - r1) / (p2 - p1))

    return {
        "name": name,
        "n": n,
        "rho_obs": float(rho_obs),
        "p_obs": float(p_obs),
        "powers": powers,
        "mde_80": mde,
        "calibration": calibration,
    }


def verdict(power_at_022, rho_obs, p_obs):
    """Underpowered / credibly_buffered / borderline classification."""
    if power_at_022 < 0.80:
        return "underpowered"
    # power >= 0.80
    null_obs = (p_obs >= 0.05) or (abs(rho_obs) < 0.05)
    if power_at_022 > 0.95 and null_obs:
        return "credibly_buffered"
    if power_at_022 >= 0.80 and null_obs:
        return "credibly_buffered"
    return "borderline"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(DATA_CSV)
    assert_unique(df, context="wp10 metrics")
    df = df[df["frac_loss"].notna() & df["delta_ar1"].notna()].copy()

    # Print classical-reference observed rhos for context
    print("Classical-region observed Spearman rho (frac_loss vs delta_ar1):")
    for r in CLASSICAL_REGIONS:
        s = df[df["glacier_region"] == r]
        rho, p = stats.spearmanr(s["frac_loss"], s["delta_ar1"])
        print(f"  {r:25s}  n={len(s):5d}  rho={rho:+.3f}  p={p:.2e}")
    print()

    results = []
    summary = {}
    for region in BUFFERED_REGIONS:
        sub = df[df["glacier_region"] == region]
        if sub.empty:
            print(f"WARNING: region {region!r} not present, skipping")
            continue
        res = run_power_for_region(region, sub, rng)
        v = verdict(res["powers"][0.22], res["rho_obs"], res["p_obs"])

        print(f"\n=== {region} (n={res['n']}) ===")
        print(f"  Observed rho = {res['rho_obs']:+.4f}  p = {res['p_obs']:.3g}")
        print("  Copula calibration (target -> realised on 20k draws):")
        for rt, rc in res["calibration"].items():
            print(f"    {rt:.2f} -> {rc:+.4f}")
        print("  Power:")
        for rt in RHO_GRID:
            print(f"    rho_true={rt:.2f}: power={res['powers'][rt]:.3f}")
        print(f"  MDE at 80% power: {res['mde_80']}")
        print(f"  Verdict: {v}")

        results.append(
            {
                "glacier_region": region,
                "n_glaciers": res["n"],
                "rho_observed": res["rho_obs"],
                "p_observed": res["p_obs"],
                "power_at_rho_0p10": res["powers"][0.10],
                "power_at_rho_0p15": res["powers"][0.15],
                "power_at_rho_0p20": res["powers"][0.20],
                "power_at_rho_0p22": res["powers"][0.22],
                "power_at_rho_0p25": res["powers"][0.25],
                "power_at_rho_0p30": res["powers"][0.30],
                "mde_at_power_0p80": res["mde_80"],
                "interpretation": v,
            }
        )
        summary[region] = {
            "n_glaciers": int(res["n"]),
            "rho_observed": float(res["rho_obs"]),
            "p_observed": float(res["p_obs"]),
            "power_at_rho_0p22": float(res["powers"][0.22]),
            "mde_at_power_0p80": float(res["mde_80"]) if not np.isnan(res["mde_80"]) else None,
            "verdict": v,
        }

    out_df = pd.DataFrame(results)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)

    # -----------------------------------------------------------------
    # Figure (88 mm wide, single column, Wong palette)
    # -----------------------------------------------------------------
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    width_in = 88.0 / 25.4  # 3.46"
    fig, ax = plt.subplots(figsize=(width_in, 2.6))

    for row in results:
        region = row["glacier_region"]
        pwrs = [row[f"power_at_rho_0p{int(r * 100):02d}"] for r in RHO_GRID]
        ax.plot(
            RHO_GRID,
            pwrs,
            marker="o",
            markersize=2.5,
            linewidth=0.9,
            color=WONG[region],
            label=f"{region} (n={row['n_glaciers']})",
        )

    ax.axhline(0.80, color="0.4", linestyle="--", linewidth=0.6)
    ax.axvline(0.22, color="0.4", linestyle=":", linewidth=0.6)
    ax.set_xlim(0.08, 0.32)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"True Spearman $\rho$")
    ax.set_ylabel("Statistical power")
    ax.set_xticks(RHO_GRID)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(direction="out", length=2.5, width=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.5)
    ax.legend(
        loc="lower right",
        frameon=False,
        handlelength=1.4,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    print(f"\nWrote {OUT_CSV}")
    print(f"Wrote {OUT_JSON}")
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
