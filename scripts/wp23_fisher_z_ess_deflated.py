"""WP23 — Autocorrelation-aware effective-sample-size deflation for the
Fisher-z difference-of-correlations dual-metric discordance test.

R7 (hostile-statistician) concession-anchor.  The nominal Fisher-z in
``wp12_fisher_z_dualmetric.py`` uses n_mass_eff = 49 - 2 = 47, which is a
detrending-d.o.f. count, *not* an autocorrelation adjustment.  The
mass-AR1 statistic is computed on a rolling window (W = 10) of a
poly-2-detrended regional-mean SMB time series; the rolling-AR1
trajectory is heavily autocorrelated, and the Kendall-tau test on it
violates the independent-observations assumption that Fisher-z requires.

This script reports the Fisher-z significance under three transparent
effective-sample-size models, plus a block-permutation cross-check that
makes no parametric assumption at all:

    n_eff_nominal    = 47                       (current pipeline)
    n_eff_input_ar   = 49 / (1 + 2*sum rho_k)   (Bayley-Hammersley
                                                 deflation using the
                                                 autocorrelation of the
                                                 *underlying* residual
                                                 SMB series — the AR(1)
                                                 of the input, not the
                                                 rolling statistic)
    n_eff_block      = floor(49 / W) = 4        (strictly conservative;
                                                 number of independent
                                                 non-overlapping rolling
                                                 windows; the lower
                                                 bound on ESS)
    block_perm_p     = empirical from 10,000 moving-block-bootstrap
                       resamples of the residual SMB, block length L =
                       max(W, autocorrelation-length).

Outputs all of the above for every region with mass data, with BH-FDR
across regions for the parametric variants.

Notes
-----
The Fisher-z SE has two terms: 1/(n_area - 3) + 1/(n_mass_eff - 3).
For Tropical Andes n_area = 942, so 1/(n_area - 3) is ~ 0.001 -- the
ESS deflation only meaningfully touches the n_mass_eff term.  We do
NOT deflate the area term: that statistic is a cross-glacier Spearman
rho computed across glaciers within a region; it has its own
spatial-autocorrelation concerns but those are not addressed by the
temporal integral-autocorrelation-time deflation that applies to the
rolling-statistic time series.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(ROOT))

from glacier_toolkit.analyze import resilience as rs
from glacier_toolkit.analyze import resilience_mass as rm

DUAL_CSV = ROOT / "glacier_outputs/paper/regional_dual_metric_csd.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/wp23_fisher_z_ess_deflated.json"
OUT_CSV = ROOT / "glacier_outputs/paper/wp23_fisher_z_ess_deflated.csv"

WINDOW = 10
N_YEARS_NOMINAL = 49
N_MASS_EFF_NOMINAL = 47  # current pipeline: 49 - 2 d.o.f.
N_PERMUTATIONS = 10_000
FDR_Q = 0.05
SEED = 42


def kendall_tau_to_pearson_r(tau: float) -> float:
    return float(np.sin(np.pi * tau / 2.0))


def fisher_z(r: float | np.ndarray) -> float | np.ndarray:
    r = np.clip(r, -0.9999, 0.9999)
    return 0.5 * np.log((1.0 + r) / (1.0 - r))


def fisher_z_diff_p(
    z_area: float, z_mass: float, n_area: float, n_mass_eff: float
) -> tuple[float, float]:
    if n_area <= 3 or n_mass_eff <= 3:
        return float("nan"), float("nan")
    se = np.sqrt(1.0 / (n_area - 3.0) + 1.0 / (n_mass_eff - 3.0))
    z_diff = (z_area - z_mass) / se
    p_two = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))
    return float(z_diff), float(p_two)


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    xm = x - x.mean()
    denom = float(np.sum(xm * xm))
    if denom <= 0:
        return float("nan")
    num = float(np.sum(xm[:-1] * xm[1:]))
    return num / denom


def integral_autocorrelation_time(x: np.ndarray, max_lag: int | None = None) -> tuple[float, int]:
    """Sokal-style integral autocorrelation time: tau_int = 1 + 2*sum_{k=1}^{K} rho_k,
    truncating at the first negative crossing (Sokal 1997)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return float("nan"), 0
    if max_lag is None:
        max_lag = max(5, n // 4)
    xm = x - x.mean()
    denom = float(np.sum(xm * xm))
    if denom <= 0:
        return float("nan"), 0
    rho = []
    for k in range(1, max_lag + 1):
        rk = float(np.sum(xm[:-k] * xm[k:])) / denom
        if rk <= 0:
            break
        rho.append(rk)
    tau_int = 1.0 + 2.0 * sum(rho)
    return tau_int, len(rho)


def ar1_surrogate_p_mass_tau(
    resid: np.ndarray,
    observed_tau: float,
    window: int,
    n_surrogates: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """AR(1)-surrogate p for the mass Kendall-tau on the rolling-AR1 trajectory.

    Returns ``(p_two_sided, p_one_sided_positive)``.

    Method (i) of the wp18 ensemble, extended to all regions.  Two-sided
    p uses |tau| ranking; one-sided uses signed tau >= observed_tau
    (positive direction), which matches the manuscript's a-priori
    prediction that mass-loss-masked regions exhibit positive mass-AR1
    trend.
    """
    resid = np.asarray(resid, dtype=float)
    n = len(resid)
    phi = lag1_autocorr(resid)
    if not np.isfinite(phi):
        return float("nan"), float("nan")
    n_two = 0
    n_one = 0
    n_valid = 0
    for _ in range(n_surrogates):
        x = rm.ar1_surrogate(n, phi, rng)
        _, ar1_traj = rs.rolling_ar1(x, window=window)
        tau_s, _ = rs.csd_kendall_tau(ar1_traj)
        if not np.isfinite(tau_s):
            continue
        n_valid += 1
        if abs(tau_s) >= abs(observed_tau):
            n_two += 1
        if observed_tau >= 0:
            if tau_s >= observed_tau:
                n_one += 1
        else:
            if tau_s <= observed_tau:
                n_one += 1
    if n_valid == 0:
        return float("nan"), float("nan")
    p_two = (n_two + 1) / (n_valid + 1)
    p_one = (n_one + 1) / (n_valid + 1)
    return float(p_two), float(p_one)


def moving_block_bootstrap_p(
    resid: np.ndarray,
    observed_tau: float,
    z_area: float,
    n_area: float,
    window: int,
    block_length: int,
    n_perm: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Block-permutation p-value for the Fisher-z difference statistic.

    Under H0 (no real temporal CSD-style autocorrelation increase in the
    residual SMB), the rolling-AR1 trajectory is just a function of
    autocorrelated noise.  Generate ``n_perm`` surrogates by
    moving-block-bootstrap of the residual, recompute the rolling-AR1
    Kendall-tau, convert via sin(pi*tau/2) to r_mass, Fisher-z it, form
    the Fisher-z difference using the *same observed* z_area and n_area.
    Empirical p = fraction of surrogates with |z_diff_null| >= |z_diff_obs|.

    Returns ``(p_block_perm, p_block_perm_mass_tau_only)``.  The second
    value is the simpler one-sample p (fraction of surrogate mass taus
    that exceed the observed in absolute value) for comparison.
    """
    resid = np.asarray(resid, dtype=float)
    n = len(resid)
    if n < block_length + window:
        return float("nan"), float("nan")

    z_mass_obs = float(fisher_z(kendall_tau_to_pearson_r(observed_tau)))
    se_obs = np.sqrt(1.0 / (n_area - 3.0) + 1.0 / (N_MASS_EFF_NOMINAL - 3.0))
    z_diff_obs = abs((z_area - z_mass_obs) / se_obs)

    n_blocks = int(np.ceil(n / block_length))
    n_extreme = 0
    n_extreme_tau_only = 0
    n_valid = 0
    for _ in range(n_perm):
        starts = rng.integers(0, n - block_length + 1, size=n_blocks)
        surrogate = np.concatenate([resid[s : s + block_length] for s in starts])[:n]
        _, ar1_traj = rs.rolling_ar1(surrogate, window=window)
        tau_s, _ = rs.csd_kendall_tau(ar1_traj)
        if not np.isfinite(tau_s):
            continue
        n_valid += 1
        if abs(tau_s) >= abs(observed_tau):
            n_extreme_tau_only += 1
        z_m_s = float(fisher_z(kendall_tau_to_pearson_r(tau_s)))
        z_d_s = abs((z_area - z_m_s) / se_obs)
        if z_d_s >= z_diff_obs:
            n_extreme += 1
    if n_valid == 0:
        return float("nan"), float("nan")
    p_block = (n_extreme + 1) / (n_valid + 1)
    p_tau_only = (n_extreme_tau_only + 1) / (n_valid + 1)
    return float(p_block), float(p_tau_only)


def main() -> int:
    rng = np.random.default_rng(SEED)

    print("=" * 78)
    print("WP23  Fisher-z dual-metric discordance — autocorrelation-aware ESS")
    print("=" * 78)

    df_dual = pd.read_csv(DUAL_CSV)
    df_dual = df_dual.dropna(subset=["mass_tau_regional"]).copy()
    df_dual = df_dual.reset_index(drop=True)
    print(f"Regions retained (mass data available): {len(df_dual)}")

    mass_df = rm.load_mass_balance()
    regional = rm.regional_mean_smb(mass_df, year_min=1976, year_max=2024)

    rows = []
    for _, row in df_dual.iterrows():
        region = row["glacier_region"]
        tau_obs = float(row["mass_tau_regional"])
        rho_area = float(row["area_rho_regional"])
        n_area = float(row["n_glaciers_area"])

        rsmb = regional[regional["glacier_region"] == region].sort_values("year")
        if len(rsmb) < WINDOW + 5:
            print(f"  {region:30s} SKIP (insufficient years)")
            continue
        smb = rsmb["smb_m_we_yr"].to_numpy(dtype=float)
        resid = rs.detrend(smb, method="poly2")
        _, ar1_traj = rs.rolling_ar1(resid, window=WINDOW)

        # Input-series lag-1
        rho_input_lag1 = lag1_autocorr(resid)
        tau_int_input, k_used_input = integral_autocorrelation_time(resid)

        # Rolling-trajectory lag-1 (window-overlap dominated)
        rho_rolling_lag1 = lag1_autocorr(ar1_traj)
        tau_int_rolling, k_used_rolling = integral_autocorrelation_time(ar1_traj)

        # ESS variants
        n_eff_nominal = N_MASS_EFF_NOMINAL
        n_eff_input_ar = (
            N_YEARS_NOMINAL / tau_int_input
            if np.isfinite(tau_int_input) and tau_int_input > 0
            else float("nan")
        )
        n_eff_block = max(1, int(np.floor(N_YEARS_NOMINAL / WINDOW)))

        # Fisher-z under each ESS
        r_mass = kendall_tau_to_pearson_r(tau_obs)
        z_area = float(fisher_z(rho_area))
        z_mass = float(fisher_z(r_mass))

        z_nom, p_nom = fisher_z_diff_p(z_area, z_mass, n_area, n_eff_nominal)
        z_in, p_in = fisher_z_diff_p(z_area, z_mass, n_area, n_eff_input_ar)
        z_bl, p_bl = fisher_z_diff_p(z_area, z_mass, n_area, n_eff_block)

        # Per-region AR(1)-surrogate p for mass-tau alone (replicates wp18
        # method (i) for ALL regions — needed for honest BH-FDR on the
        # AR-aware mass-tau inference, since wp18 only ran 7 methods for
        # Tropical Andes).
        p_ar1_surr_mass_tau_two, p_ar1_surr_mass_tau_one = ar1_surrogate_p_mass_tau(
            resid=resid,
            observed_tau=tau_obs,
            window=WINDOW,
            n_surrogates=5000,
            rng=rng,
        )

        # Block-permutation for every region with mass data (uniform application,
        # required so BH-FDR is honest across the same set of regions as the
        # parametric Fisher-z).
        block_length = (
            max(WINDOW, int(np.ceil(tau_int_input))) if np.isfinite(tau_int_input) else WINDOW
        )
        print(
            f"  {region:30s} block-perm L={block_length:2d}, n={N_PERMUTATIONS}...",
            end="",
            flush=True,
        )
        p_block_perm, p_block_perm_tau_only = moving_block_bootstrap_p(
            resid=resid,
            observed_tau=tau_obs,
            z_area=z_area,
            n_area=n_area,
            window=WINDOW,
            block_length=block_length,
            n_perm=N_PERMUTATIONS,
            rng=rng,
        )
        print(
            f"  p_block_zdiff={p_block_perm:.4f}  p_ar1_mass_tau_1s={p_ar1_surr_mass_tau_one:.4f}"
        )

        rows.append(
            {
                "glacier_region": region,
                "n_area": int(n_area),
                "tau_mass_observed": tau_obs,
                "rho_area_observed": rho_area,
                "rho_input_lag1": rho_input_lag1,
                "tau_int_input": tau_int_input,
                "k_lags_input": int(k_used_input),
                "rho_rolling_lag1": rho_rolling_lag1,
                "tau_int_rolling": tau_int_rolling,
                "k_lags_rolling": int(k_used_rolling),
                "n_eff_nominal": n_eff_nominal,
                "n_eff_input_ar": n_eff_input_ar,
                "n_eff_block": n_eff_block,
                "z_area": z_area,
                "z_mass": z_mass,
                "z_diff_nominal": z_nom,
                "p_raw_nominal": p_nom,
                "z_diff_input_ar": z_in,
                "p_raw_input_ar": p_in,
                "z_diff_block": z_bl,
                "p_raw_block": p_bl,
                "p_block_perm_zdiff": p_block_perm,
                "p_block_perm_tau_only": p_block_perm_tau_only,
                "p_ar1_surr_mass_tau_two": p_ar1_surr_mass_tau_two,
                "p_ar1_surr_mass_tau_one": p_ar1_surr_mass_tau_one,
                "block_length": block_length,
            }
        )

    out = pd.DataFrame(rows).sort_values("p_raw_input_ar").reset_index(drop=True)

    # BH-FDR across regions for each variant (parametric, block-perm, AR1-mass-tau-only).
    bh_pairs = [
        ("p_raw_nominal", "p_bh_nominal"),
        ("p_raw_input_ar", "p_bh_input_ar"),
        ("p_raw_block", "p_bh_block"),
        ("p_block_perm_zdiff", "p_bh_block_perm_zdiff"),
        ("p_ar1_surr_mass_tau_two", "p_bh_ar1_surr_mass_tau_two"),
        ("p_ar1_surr_mass_tau_one", "p_bh_ar1_surr_mass_tau_one"),
    ]
    for col, p_bh_col in bh_pairs:
        p = out[col].to_numpy(dtype=float)
        finite = np.isfinite(p)
        out[p_bh_col] = np.nan
        if finite.sum() > 0:
            _, p_bh_vals, _, _ = multipletests(p[finite], alpha=FDR_Q, method="fdr_bh")
            out.loc[finite, p_bh_col] = p_bh_vals

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    # Print summary table
    cols = [
        "glacier_region",
        "n_area",
        "tau_mass_observed",
        "rho_input_lag1",
        "tau_int_input",
        "n_eff_input_ar",
        "p_raw_nominal",
        "p_bh_nominal",
        "p_raw_input_ar",
        "p_bh_input_ar",
        "p_raw_block",
        "p_bh_block",
        "p_block_perm_zdiff",
        "p_bh_block_perm_zdiff",
        "p_block_perm_tau_only",
        "p_ar1_surr_mass_tau_two",
        "p_bh_ar1_surr_mass_tau_two",
        "p_ar1_surr_mass_tau_one",
        "p_bh_ar1_surr_mass_tau_one",
    ]
    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        220,
        "display.float_format",
        lambda v: f"{v:8.4g}",
    ):
        print()
        print(out[cols].to_string(index=False))

    # Build summary JSON
    tropical = out[out["glacier_region"] == "Low Latitudes"].iloc[0].to_dict()
    summary = {
        "metadata": {
            "script": "scripts/wp23_fisher_z_ess_deflated.py",
            "seed": SEED,
            "n_permutations": N_PERMUTATIONS,
            "window": WINDOW,
            "n_years_nominal": N_YEARS_NOMINAL,
            "n_mass_eff_nominal": N_MASS_EFF_NOMINAL,
            "fdr_q": FDR_Q,
            "ess_variants": {
                "nominal": "49 - 2 detrending d.o.f. = 47",
                "input_ar": "49 / (1 + 2 * sum_k rho_k) using lag-k of input residual SMB",
                "block": "floor(49 / W) = 4  (strictly conservative)",
            },
        },
        "tropical_andes": {
            "tau_mass_observed": tropical["tau_mass_observed"],
            "rho_area_observed": tropical["rho_area_observed"],
            "rho_input_lag1": tropical["rho_input_lag1"],
            "tau_int_input": tropical["tau_int_input"],
            "n_eff_nominal": tropical["n_eff_nominal"],
            "n_eff_input_ar": tropical["n_eff_input_ar"],
            "n_eff_block": tropical["n_eff_block"],
            "p_raw_nominal": tropical["p_raw_nominal"],
            "p_bh_nominal": tropical["p_bh_nominal"],
            "p_raw_input_ar": tropical["p_raw_input_ar"],
            "p_bh_input_ar": tropical["p_bh_input_ar"],
            "p_raw_block": tropical["p_raw_block"],
            "p_bh_block": tropical["p_bh_block"],
            "p_block_perm_zdiff": tropical["p_block_perm_zdiff"],
            "p_bh_block_perm_zdiff": tropical["p_bh_block_perm_zdiff"],
            "p_block_perm_tau_only": tropical["p_block_perm_tau_only"],
            "p_ar1_surr_mass_tau_two": tropical["p_ar1_surr_mass_tau_two"],
            "p_bh_ar1_surr_mass_tau_two": tropical["p_bh_ar1_surr_mass_tau_two"],
            "p_ar1_surr_mass_tau_one": tropical["p_ar1_surr_mass_tau_one"],
            "p_bh_ar1_surr_mass_tau_one": tropical["p_bh_ar1_surr_mass_tau_one"],
            "block_length": tropical["block_length"],
        },
        "all_regions": out[cols].to_dict(orient="records"),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else v,
        )

    print()
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_JSON}")

    # Tropical Andes summary print
    print()
    print("-" * 78)
    print("TROPICAL ANDES (Low Latitudes) — load-bearing region")
    print("-" * 78)
    t = tropical
    print(f"  observed tau_mass         = {t['tau_mass_observed']:+.4f}")
    print(f"  observed rho_area         = {t['rho_area_observed']:+.4f}")
    print(f"  input residual lag-1 rho  = {t['rho_input_lag1']:+.4f}")
    print(f"  integral autocorr time    = {t['tau_int_input']:.3f}")
    print(f"  n_eff_nominal             = {t['n_eff_nominal']}")
    print(f"  n_eff_input_ar            = {t['n_eff_input_ar']:.3f}")
    print(f"  n_eff_block               = {t['n_eff_block']}")
    print()
    print(f"  p_raw  nominal            = {t['p_raw_nominal']:.4g}")
    print(f"  p_BH   nominal            = {t['p_bh_nominal']:.4g}")
    print(f"  p_raw  input-AR-deflated  = {t['p_raw_input_ar']:.4g}")
    print(f"  p_BH   input-AR-deflated  = {t['p_bh_input_ar']:.4g}")
    print(f"  p_raw  block (W=10)       = {t['p_raw_block']:.4g}")
    print(f"  p_BH   block (W=10)       = {t['p_bh_block']:.4g}")
    print(f"  p block-perm (z_diff)     = {t['p_block_perm_zdiff']:.4g}")
    print(f"  p_BH block-perm (z_diff)  = {t['p_bh_block_perm_zdiff']:.4g}")
    print(f"  p block-perm (tau only)   = {t['p_block_perm_tau_only']:.4g}")
    print(f"  p AR1-surr mass-tau 2s    = {t['p_ar1_surr_mass_tau_two']:.4g}")
    print(
        f"  p AR1-surr mass-tau 1s    = {t['p_ar1_surr_mass_tau_one']:.4g}  <-- ONE-SIDED, matches wp18"
    )
    print(
        f"  p_BH AR1-surr mass-tau 1s = {t['p_bh_ar1_surr_mass_tau_one']:.4g}  <-- BH across 11 regions"
    )
    print(f"  block length used         = {t['block_length']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
