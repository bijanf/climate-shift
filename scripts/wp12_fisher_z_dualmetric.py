"""Fisher's z discordance test between area-CSD rho and mass-CSD tau per region.

Implements R2 Recommendation 3b: a formal test for whether the area-CSD
(Spearman rho over many glaciers per region) and the mass-CSD (Kendall tau
of regional-mean SMB AR1) differ in a statistically meaningful way.

Methodology
-----------
1.  Read regional dual-metric CSV; drop regions with no mass data
    (mass_tau_regional NaN).
2.  Convert mass Kendall tau to an equivalent Pearson r via the standard
    Kendall-to-Pearson transformation for bivariate-normal pairs:

        r_equivalent = sin(pi * tau / 2)

    (Kruskal, 1958; Kendall & Gibbons, 1990).  This is the conventional
    approximation used when a non-parametric monotonic statistic must be
    placed on the same Fisher-z scale as a Pearson/Spearman r.

3.  Apply Fisher's z-transformation to both correlation indicators:

        z = 0.5 * ln((1 + r) / (1 - r))   == arctanh(r)

4.  Compute the two-sample z-statistic for the difference between
    independent correlations:

        z_diff = (z_area - z_mass) / sqrt( 1/(n_area - 3) + 1/(n_mass_eff - 3) )

    LOAD-BEARING METHODOLOGICAL CHOICE (documented to stdout each run):
        n_area      = per-region n_glaciers_area (per-glacier statistic;
                      one rho computed over the glaciers within the region).
        n_mass_eff  = 49 - 2 = 47, the effective sample size of the
                      regional-mean SMB time-series rolling-AR1 series
                      (n_years_used = 49; subtract 2 detrending d.o.f. for
                      the second-order polynomial detrend).

5.  Two-sided p-value:  p = 2 * (1 - Phi(|z_diff|)).
6.  Benjamini-Hochberg FDR at q = 0.05 across all tested regions.

Validation gates
----------------
    * Greenland Periphery: rho_area = +0.30, tau_mass = +0.29 -> CONCORDANT.
    * Low Latitudes (Tropical Andes): rho_area = -0.07, tau_mass = +0.49
      -> SIGNIFICANTLY DISCORDANT.

Output
------
    glacier_outputs/paper/regional_dualmetric_discordance.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path("/home/bijanf/Documents/climate_shift")
DUAL_CSV = ROOT / "glacier_outputs/paper/regional_dual_metric_csd.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/regional_dualmetric_discordance.csv"

# Effective sample size for the mass time-series indicator:
#   49 mass-balance years used per region; rolling-AR1 of the
#   poly-2-detrended regional-mean SMB -> n_eff = 49 - 2 = 47.
N_MASS_EFF = 47
ALPHA = 0.05
FDR_Q = 0.05


def kendall_tau_to_pearson_r(tau: np.ndarray) -> np.ndarray:
    """Standard Kendall-to-Pearson conversion for bivariate-normal pairs."""
    return np.sin(np.pi * tau / 2.0)


def fisher_z(r: np.ndarray) -> np.ndarray:
    r = np.clip(r, -0.9999, 0.9999)
    return 0.5 * np.log((1.0 + r) / (1.0 - r))


def main() -> int:
    print("=" * 78)
    print("Fisher's z discordance test  (area-rho vs mass-tau equivalent)")
    print("=" * 78)
    print(
        "LOAD-BEARING METHODOLOGICAL CHOICE:\n"
        f"  n_area     = per-region n_glaciers_area (per-glacier statistic).\n"
        f"  n_mass_eff = 49 - 2 = {N_MASS_EFF}  (regional-mean SMB rolling-AR1;\n"
        f"               49 years available, minus 2 d.o.f. for the second-\n"
        f"               order polynomial detrend used upstream).\n"
        "  tau -> r   via the bivariate-normal approximation\n"
        "               r_equiv = sin(pi * tau / 2)  (Kruskal 1958).\n"
    )

    df = pd.read_csv(DUAL_CSV)
    df_full = df.copy()
    df = df.dropna(subset=["mass_tau_regional"]).copy()
    df = df.reset_index(drop=True)
    print(f"Regions retained (mass data available): {len(df)} of {len(df_full)}")
    print()

    tau = df["mass_tau_regional"].to_numpy(dtype=float)
    rho_area = df["area_rho_regional"].to_numpy(dtype=float)
    n_area = df["n_glaciers_area"].to_numpy(dtype=float)

    r_mass = kendall_tau_to_pearson_r(tau)

    z_area = fisher_z(rho_area)
    z_mass = fisher_z(r_mass)

    se = np.sqrt(1.0 / (n_area - 3.0) + 1.0 / (N_MASS_EFF - 3.0))
    z_diff = (z_area - z_mass) / se
    p_raw = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_diff)))

    reject, p_bh, _, _ = multipletests(p_raw, alpha=FDR_Q, method="fdr_bh")

    out = pd.DataFrame(
        {
            "glacier_region": df["glacier_region"].values,
            "area_rho_regional": rho_area,
            "mass_tau_regional": tau,
            "mass_r_equivalent": r_mass,
            "z_area": z_area,
            "z_mass": z_mass,
            "z_diff": z_diff,
            "p_raw": p_raw,
            "p_bh": p_bh,
            "significant_at_q005": reject,
            "n_area": n_area.astype(int),
            "n_mass_eff": np.full(len(df), N_MASS_EFF, dtype=int),
        }
    )
    out = out.sort_values("p_raw").reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    # Print table to stdout.
    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        200,
        "display.float_format",
        lambda v: f"{v:8.4f}",
    ):
        print(out.to_string(index=False))
    print()
    print(f"Wrote {OUT_CSV}")
    print()

    # Validation gates.
    by_region = out.set_index("glacier_region")

    failures: list[str] = []

    gp = by_region.loc["Greenland Periphery"]
    print(
        f"[CHECK] Greenland Periphery: rho={gp['area_rho_regional']:+.3f}, "
        f"tau={gp['mass_tau_regional']:+.3f}, p_raw={gp['p_raw']:.4f}, "
        f"p_bh={gp['p_bh']:.4f}"
    )
    if gp["p_raw"] <= ALPHA:
        failures.append(
            "Greenland Periphery: expected CONCORDANT (p_raw > 0.05) but "
            f"p_raw = {gp['p_raw']:.4f}."
        )
    else:
        print("        -> CONCORDANT  (p_raw > 0.05)  PASS")

    la = by_region.loc["Low Latitudes"]
    print(
        f"[CHECK] Low Latitudes:       rho={la['area_rho_regional']:+.3f}, "
        f"tau={la['mass_tau_regional']:+.3f}, p_raw={la['p_raw']:.4f}, "
        f"p_bh={la['p_bh']:.4f}"
    )
    if la["p_raw"] >= ALPHA:
        failures.append(
            "Low Latitudes: expected SIGNIFICANTLY DISCORDANT (p_raw < 0.05) "
            f"but p_raw = {la['p_raw']:.4f}."
        )
    else:
        print("        -> DISCORDANT  (p_raw < 0.05)  PASS")

    if failures:
        print()
        print("!" * 78)
        print("VALIDATION FAILURE — DO NOT TRUST THESE RESULTS UNTIL FIXED:")
        for f in failures:
            print("  - " + f)
        print("!" * 78)
        return 2

    print()
    print("All validation gates PASS.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
