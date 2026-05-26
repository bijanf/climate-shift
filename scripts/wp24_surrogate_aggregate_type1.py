"""WP24 — Type-I rate of the 5/7-method aggregate rule for the mass-CSD test.

R7 (hostile-statistician) C4 critique: the 7-surrogate-method "5/7
sign-consistent rejects H0 at alpha=0.05" rule is presented as evidence
of robustness, but the joint Type-I rate of this aggregate rule is not
proven to be <= 0.05.  If the methods produce correlated p-values
(plausible: they all test the same observed Kendall-tau against
slightly-different null spectra), the aggregate rule could be either
more conservative (Type-I < 0.05) or, in principle, less conservative
(Type-I > 0.05).

This script answers the question empirically.  Under H0 = AR(1) at the
empirical (phi, sigma) of the Tropical Andes residual SMB, we simulate
``N_outer`` "observed" trajectories, run each of the 7 wp18 methods on
each, and count how often >= k/7 methods reject at alpha=0.05 for
k in {3, 4, 5, 6, 7}.

If the 5/7 rule has Type-I <= 0.05, the C4 charge is DEFENDED.
If Type-I > 0.05, we report the corrected critical count (6/7 or 7/7).

Implementation note
-------------------
Methods (i), (ii), (iii), (iv), (vii) generate surrogates from a fixed
parametric null (independent of the per-trajectory residual).  Their
null distributions can be precomputed once.  Methods (v), (vi) are
block-bootstraps of the per-trajectory residual; their null must be
recomputed per outer-loop trajectory.  We use N_inner_param = 2000 for
the precomputed parametric nulls and N_inner_resample = 1000 for the
per-trajectory bootstraps -- a deliberate budget that keeps the script
under 5 minutes on a single core while preserving p-value resolution
at the 0.005 level (sufficient for the alpha=0.05 / 5-of-7 question).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from glacier_toolkit.analyze.resilience import (  # noqa: E402
    csd_kendall_tau,
    detrend,
    rolling_ar1,
)
from glacier_toolkit.analyze.resilience_mass import (  # noqa: E402
    ar1_surrogate,
    load_mass_balance,
    regional_mean_smb,
)

from wp17_arfima_thresholdar_surrogates import arfima_1_d_0, tar1  # noqa: E402

OUT_JSON = REPO_ROOT / "glacier_outputs/paper/wp24_surrogate_aggregate_type1.json"

REGION = "Low Latitudes"
WINDOW = 10
DETREND = "poly2"
N_OUTER = 400                # simulated "observed" trajectories under true H0
N_INNER_PARAM = 2000         # precomputed null reps for methods (i)-(iv), (vii)
N_INNER_RESAMPLE = 500       # per-trajectory bootstrap reps for methods (v), (vi)
ALPHA = 0.05
SEED = 2025

# Wp18 method (iii) ARFIMA params
ARFIMA_PHI = None  # filled in from data
ARFIMA_D = 0.2

# Wp18 method (iv) Threshold-AR(1) params
TAR_PHI1 = 0.3
TAR_PHI2 = 0.7


def estimate_phi_sigma(resid: np.ndarray) -> tuple[float, float]:
    x = np.asarray(resid, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return 0.0, 1.0
    xm = x - x.mean()
    phi = float(np.sum(xm[:-1] * xm[1:]) / np.sum(xm * xm))
    sigma = float(np.std(x, ddof=1))
    return phi, sigma


def tau_of_raw(x: np.ndarray) -> float:
    resid = detrend(x, method=DETREND)
    _, ar1_vals = rolling_ar1(resid, window=WINDOW)
    tau, _ = csd_kendall_tau(ar1_vals)
    return float(tau) if np.isfinite(tau) else float("nan")


def gen_ar1(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return ar1_surrogate(n, phi, rng, sigma=sigma)


def gen_arfima(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return arfima_1_d_0(n=n, d=ARFIMA_D, phi_ar=phi, sigma=sigma, rng=rng)


def gen_tar(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return tar1(n=n, phi_1=TAR_PHI1, phi_2=TAR_PHI2, c=0.0, sigma=sigma, rng=rng)


def gen_phase_rand(resid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x = resid[np.isfinite(resid)]
    n = len(x)
    X = np.fft.rfft(x)
    amps = np.abs(X)
    phases = rng.uniform(0.0, 2 * np.pi, size=len(X))
    phases[0] = 0.0
    if n % 2 == 0:
        phases[-1] = 0.0
    Y = amps * np.exp(1j * phases)
    return np.fft.irfft(Y, n=n)


def gen_block_boot(resid: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    x = resid[np.isfinite(resid)]
    n = len(x)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    return np.concatenate([x[s : s + block_len] for s in starts])[:n]


def gen_stationary_boot(resid: np.ndarray, mean_block_len: int, rng: np.random.Generator) -> np.ndarray:
    x = resid[np.isfinite(resid)]
    n = len(x)
    p_new = 1.0 / mean_block_len
    out = np.empty(n)
    idx = int(rng.integers(0, n))
    for t in range(n):
        out[t] = x[idx]
        if rng.random() < p_new:
            idx = int(rng.integers(0, n))
        else:
            idx = (idx + 1) % n
    return out


def main() -> int:
    print("=" * 78)
    print("WP24  Type-I rate of the 5/7 aggregate rule")
    print("=" * 78)

    # Load Tropical Andes residual SMB to anchor the null parameters.
    mass = load_mass_balance()
    reg = regional_mean_smb(mass, year_min=1976, year_max=2024)
    rsmb = reg[reg["glacier_region"] == REGION].sort_values("year")
    smb = rsmb["smb_m_we_yr"].to_numpy(dtype=float)
    resid_obs = detrend(smb, method=DETREND)
    n_years = len(smb)
    phi, sigma = estimate_phi_sigma(resid_obs)
    print(f"\nTrue H0 anchor (Tropical Andes):")
    print(f"  n_years = {n_years}, empirical phi = {phi:+.4f}, sigma = {sigma:.4f}")

    rng = np.random.default_rng(SEED)

    # ----- Precompute parametric-null distributions (methods i, ii, iii, iv, vii alpha-quantiles)
    print(f"\nPrecomputing parametric null tau distributions (N = {N_INNER_PARAM} each):")
    null_taus = {}
    for name, gen in [
        ("i_ar1",      lambda rg: gen_ar1(n_years, phi, sigma, rg)),
        ("ii_ar1pb",   lambda rg: gen_ar1(n_years, phi, sigma, rg)),  # parametric bootstrap; structurally identical to AR(1)
        ("iii_arfima", lambda rg: gen_arfima(n_years, phi, sigma, rg)),
        ("iv_tar",     lambda rg: gen_tar(n_years, sigma, rg)),
    ]:
        taus = np.empty(N_INNER_PARAM)
        for i in range(N_INNER_PARAM):
            x = gen(rng)
            taus[i] = tau_of_raw(x)
        null_taus[name] = taus
        print(f"  {name:12s} done  (median = {np.nanmedian(taus):+.4f})")

    # Compute critical taus at alpha=0.05 (two-sided, positive-tau test like wp18)
    # The wp18 production p_value is two-sided based on the |observed tau| rank
    # in the null distribution.  For Type-I we use the same logic.
    def p_two_sided(obs: float, nulls: np.ndarray) -> float:
        finite = nulls[np.isfinite(nulls)]
        if len(finite) == 0:
            return float("nan")
        return float((np.sum(np.abs(finite) >= abs(obs)) + 1) / (len(finite) + 1))

    # ----- Outer loop: simulate "observed" trajectories under true H0 = AR(1)@phi
    print(f"\nOuter loop: {N_OUTER} simulated trajectories from AR(1)@phi={phi:+.4f}")
    n_rejects = {name: 0 for name in ["i", "ii", "iii", "iv", "v", "vi", "vii"]}
    joint_counts = np.zeros(8, dtype=int)  # how many trajectories reject k methods (k=0..7)

    for outer in range(N_OUTER):
        # Simulate observed trajectory from TRUE H0 = AR(1)
        x_obs = gen_ar1(n_years, phi, sigma, rng)
        resid = detrend(x_obs, method=DETREND)
        tau_obs = tau_of_raw(x_obs)
        if not np.isfinite(tau_obs):
            continue

        per_method = {}
        # (i)-(iv): rank in precomputed nulls
        per_method["i"]   = p_two_sided(tau_obs, null_taus["i_ar1"])
        per_method["ii"]  = p_two_sided(tau_obs, null_taus["ii_ar1pb"])
        per_method["iii"] = p_two_sided(tau_obs, null_taus["iii_arfima"])
        per_method["iv"]  = p_two_sided(tau_obs, null_taus["iv_tar"])

        # (v), (vi): per-trajectory bootstrap on resid
        taus_v = np.empty(N_INNER_RESAMPLE)
        taus_vi = np.empty(N_INNER_RESAMPLE)
        for j in range(N_INNER_RESAMPLE):
            taus_v[j] = tau_of_raw(gen_block_boot(resid, block_len=5, rng=rng))
            taus_vi[j] = tau_of_raw(gen_stationary_boot(resid, mean_block_len=4, rng=rng))
        per_method["v"]  = p_two_sided(tau_obs, taus_v)
        per_method["vi"] = p_two_sided(tau_obs, taus_vi)

        # (vii): phase-randomised Fourier from resid
        taus_vii = np.empty(N_INNER_RESAMPLE)
        for j in range(N_INNER_RESAMPLE):
            taus_vii[j] = tau_of_raw(gen_phase_rand(resid, rng))
        per_method["vii"] = p_two_sided(tau_obs, taus_vii)

        rejects = sum(1 for name in per_method if per_method[name] < ALPHA)
        for name, p in per_method.items():
            if p < ALPHA:
                n_rejects[name] += 1
        joint_counts[rejects] += 1

        if (outer + 1) % 100 == 0:
            print(f"  outer {outer+1}/{N_OUTER}: cum mean rejects per traj = "
                  f"{(np.arange(8) @ joint_counts) / (outer + 1):.3f}")

    n_total = int(joint_counts.sum())
    per_method_rate = {k: v / n_total for k, v in n_rejects.items()}

    # Type-I rate of "at least k of 7" rule
    rule_type1 = {}
    for k in range(1, 8):
        rule_type1[f"at_least_{k}_of_7"] = float(joint_counts[k:].sum() / n_total)

    summary = {
        "metadata": {
            "script": "scripts/wp24_surrogate_aggregate_type1.py",
            "seed": SEED,
            "n_outer": N_OUTER,
            "n_inner_param": N_INNER_PARAM,
            "n_inner_resample": N_INNER_RESAMPLE,
            "true_H0": f"AR(1) at empirical phi={phi:.4f}, sigma={sigma:.4f}",
            "region_anchor": REGION,
            "alpha": ALPHA,
        },
        "per_method_type1_rate": per_method_rate,
        "joint_rejection_counts": {f"{k}_of_7": int(joint_counts[k]) for k in range(8)},
        "aggregate_rule_type1_rate": rule_type1,
        "n_trajectories_used": n_total,
    }

    print("\nResults:")
    print(f"  Per-method Type-I rate at alpha={ALPHA}:")
    for name, rate in per_method_rate.items():
        print(f"    method ({name})  Type-I = {rate:.4f}")
    print(f"  Aggregate-rule Type-I rate:")
    for rule, rate in rule_type1.items():
        flag = "  PASS (<= 0.05)" if rate <= 0.05 else "  FAIL (> 0.05)"
        print(f"    {rule:18s} Type-I = {rate:.4f}{flag}")
    print(f"  Joint rejection counts (k of 7 methods reject):")
    for k in range(8):
        print(f"    k = {k}:  n_traj = {int(joint_counts[k])}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
