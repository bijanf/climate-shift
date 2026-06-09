"""WP18 — Tropical Andes mass-CSD robustness across seven null/resampling schemes.

Reviewer R2: the Tropical Andes mass-CSD finding (Kendall-tau of rolling
lag-1 AR1 of the detrended regional-mean SMB) is supported by a single
AR(1)-surrogate p = 0.045. R2 asks whether the directional claim holds
under stronger nulls (long memory, regime switching) and under model-free
resampling (block / stationary bootstrap, phase randomisation).

This script computes the observed Kendall-tau on the area-weighted
regional-mean SMB for RGI region 16 "Low Latitudes" (Tropical Andes),
1976-2024, then evaluates the empirical p-value under seven nulls:

    (i)   AR(1) Gaussian surrogate  -- regression baseline (p approx 0.045)
    (ii)  AR(1) parametric bootstrap with empirical (phi, sigma)
    (iii) ARFIMA(1, d=0.2, 0) Davies-Harte FFT surrogate
    (iv)  Threshold-AR(1) (phi1=0.3, phi2=0.7, threshold c=0)
    (v)   Moving-block bootstrap (block length 5)
    (vi)  Stationary bootstrap (expected block length 4)
    (vii) Phase-randomised Fourier surrogate

Pre-registered decision rule on median_p and n_significant.

Outputs
-------
glacier_outputs/paper/tropical_andes_mass_csd_robustness.csv
glacier_outputs/paper/tropical_andes_mass_csd_robustness_summary.json
paper/figures/fig_tropical_andes_robustness.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")  # vector backend, Nature-family guidelines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(REPO_ROOT))

from glacier_toolkit.analyze.resilience import (
    csd_kendall_tau,
    detrend,
    rolling_ar1,
)
from glacier_toolkit.analyze.resilience_mass import (
    DEFAULT_MASS_CSV,
    ar1_surrogate,
    load_mass_balance,
    regional_mean_smb,
)

# Re-use the Davies-Harte FGN simulator and threshold-AR(1) from WP17
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from wp17_arfima_thresholdar_surrogates import (
    arfima_1_d_0,
    tar1,
)

# ---------------------------------------------------------------------------
# Springer Nature figure rcParams (Helvetica/Arial, 6-7 pt, vector PDF)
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

# Wong colour-blind safe palette
WONG = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REGION = "Low Latitudes"  # RGI region 16 == Tropical Andes
YEAR_MIN = 1976
YEAR_MAX = 2024
WINDOW = 10  # matches resilience_mass.py default
DETREND = "poly2"
N_REPS = 5000
SEED = 42
ALPHA = 0.05

OUT_CSV = REPO_ROOT / "glacier_outputs/paper/tropical_andes_mass_csd_robustness.csv"
OUT_JSON = REPO_ROOT / "glacier_outputs/paper/tropical_andes_mass_csd_robustness_summary.json"
OUT_FIG = REPO_ROOT / "paper/figures/fig_tropical_andes_robustness.pdf"


# ---------------------------------------------------------------------------
# Pipeline primitives
# ---------------------------------------------------------------------------


def csd_tau_from_series(smb: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Full Boers-2021 pipeline on one regional-mean SMB series."""
    resid = detrend(smb, method=DETREND)
    _, ar1_vals = rolling_ar1(resid, window=WINDOW)
    tau, p = csd_kendall_tau(ar1_vals)
    return tau, p, resid, ar1_vals


def tau_of_raw(x: np.ndarray) -> float:
    """poly2-detrend + rolling-AR1 + Kendall-tau, returning tau only."""
    resid = detrend(x, method=DETREND)
    _, ar1_vals = rolling_ar1(resid, window=WINDOW)
    tau, _ = csd_kendall_tau(ar1_vals)
    return tau


def estimate_phi(resid: np.ndarray) -> float:
    """Empirical lag-1 autocorrelation of residuals (clipped to stationary range)."""
    x = resid[np.isfinite(resid)]
    if len(x) < 4:
        return 0.0
    phi = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return float(np.clip(phi, -0.95, 0.95))


# ---------------------------------------------------------------------------
# Tropical Andes regional SMB series
# ---------------------------------------------------------------------------


def load_tropical_andes_series() -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted regional-mean specific mass balance for Tropical Andes."""
    mass_df = load_mass_balance(DEFAULT_MASS_CSV)
    reg = regional_mean_smb(mass_df, year_min=YEAR_MIN, year_max=YEAR_MAX)
    g = reg[reg["glacier_region"] == REGION].sort_values("year")
    years = g["year"].to_numpy()
    smb = g["smb_m_we_yr"].to_numpy(dtype=float)
    return years, smb


# ---------------------------------------------------------------------------
# Surrogate / resampling generators
# ---------------------------------------------------------------------------


def gen_ar1_classic(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Method (i): AR(1) Gaussian surrogate via resilience_mass.ar1_surrogate.

    This is the regression baseline — re-uses the exact utility that
    produced the existing R1 result of p approximately 0.045.
    """
    return ar1_surrogate(n, phi, rng, sigma=sigma)


def gen_ar1_parametric(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Method (ii): AR(1) parametric bootstrap with empirical (phi, sigma).

    Functionally identical to (i) but generated independently and logged
    separately to verify reproducibility under a different code path.
    """
    eps = rng.normal(0.0, sigma, size=n)
    x = np.empty(n)
    x[0] = eps[0] / np.sqrt(max(1.0 - phi**2, 1e-6)) if abs(phi) < 1 else eps[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def gen_arfima(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Method (iii): ARFIMA(1, d=0.2, 0) via Davies-Harte FFT (from WP17)."""
    return arfima_1_d_0(n, phi_ar=phi, d=0.2, rng=rng, sigma=sigma)


def gen_tar1(n: int, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Method (iv): Threshold-AR(1) phi1=0.3 (x<=0), phi2=0.7 (x>0) (from WP17)."""
    return tar1(n, phi_1=0.3, phi_2=0.7, c=0.0, rng=rng, sigma=sigma)


def gen_block_bootstrap(resid: np.ndarray, block_len: int, rng: np.random.Generator) -> np.ndarray:
    """Method (v): Moving-block bootstrap with fixed block length 5.

    Resample consecutive blocks WITH replacement from the detrended
    residuals; concatenate and truncate to original length.
    """
    n = len(resid)
    n_blocks = int(np.ceil(n / block_len))
    max_start = n - block_len
    if max_start < 0:
        return np.full(n, np.nan)
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    chunks = [resid[s : s + block_len] for s in starts]
    return np.concatenate(chunks)[:n]


def gen_stationary_bootstrap(
    resid: np.ndarray, mean_block_len: int, rng: np.random.Generator
) -> np.ndarray:
    """Method (vi): Politis-Romano stationary bootstrap.

    At each step, either continue the current block (prob 1 - 1/E[L]) or
    start a new random block (prob 1/E[L]). E[L] = mean_block_len.
    """
    n = len(resid)
    p_new = 1.0 / mean_block_len
    out = np.empty(n)
    idx = int(rng.integers(0, n))
    for t in range(n):
        out[t] = resid[idx]
        # decide for next step
        if rng.random() < p_new:
            idx = int(rng.integers(0, n))
        else:
            idx = (idx + 1) % n
    return out


def gen_phase_randomised(resid: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Method (vii): phase-randomised Fourier surrogate.

    FFT(resid); randomise phases (preserve amplitude spectrum, conjugate
    symmetry for real output); inverse FFT.
    """
    x = resid[np.isfinite(resid)]
    n = len(x)
    X = np.fft.rfft(x)
    amps = np.abs(X)
    # Random phases; DC + Nyquist (if n even) must be real
    phases = rng.uniform(0.0, 2 * np.pi, size=len(X))
    phases[0] = 0.0  # DC -> keep real
    if n % 2 == 0:
        phases[-1] = 0.0
    Y = amps * np.exp(1j * phases)
    return np.fft.irfft(Y, n=n)


# ---------------------------------------------------------------------------
# Null-distribution drivers
# ---------------------------------------------------------------------------


def null_taus_parametric(
    generator_fn,
    n_years: int,
    n_reps: int,
    seed: int,
) -> np.ndarray:
    """Run ``n_reps`` parametric surrogates and return their Kendall-tau values."""
    rng = np.random.default_rng(seed)
    taus = np.full(n_reps, np.nan)
    for i in range(n_reps):
        x = generator_fn(n_years, rng)
        taus[i] = tau_of_raw(x)
    return taus


def null_taus_resampling(
    generator_fn,
    resid: np.ndarray,
    n_reps: int,
    seed: int,
) -> np.ndarray:
    """Run ``n_reps`` resampling surrogates on the detrended series."""
    rng = np.random.default_rng(seed)
    taus = np.full(n_reps, np.nan)
    for i in range(n_reps):
        x = generator_fn(resid, rng)
        taus[i] = tau_of_raw(x)
    return taus


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 78)
    print("WP18 -- Tropical Andes mass-CSD robustness across 7 null schemes")
    print("=" * 78)

    # ------------------------------------------------------------------ data
    years, smb = load_tropical_andes_series()
    n = len(smb)
    print(f"\nTropical Andes ({REGION}) regional-mean SMB:")
    print(f"  years {years.min()}-{years.max()}  n = {n}")
    print(f"  SMB mean = {np.nanmean(smb):+.3f}  std = {np.nanstd(smb):.3f} m w.e./yr")

    tau_obs, p_iid, resid, ar1_vals = csd_tau_from_series(smb)
    print(f"\nObserved Kendall-tau on rolling-{WINDOW} AR1 of {DETREND}-detrended SMB:")
    print(f"  tau_obs = {tau_obs:+.4f}   (iid p = {p_iid:.2e})")

    phi_hat = estimate_phi(resid)
    sigma_hat = float(np.nanstd(resid))
    print(f"  empirical phi = {phi_hat:+.3f}  sigma = {sigma_hat:.4f}")

    resid_finite = resid[np.isfinite(resid)]

    # ------------------------------------------------------------------ nulls
    # Distinct seed offsets per method so RNG sequences don't share state.
    methods: list[tuple[str, str, np.ndarray]] = []

    print("\nGenerating null distributions (5000 reps per method) ...")

    # (i) AR(1) Gaussian surrogate via resilience_mass.ar1_surrogate
    taus_i = null_taus_parametric(
        lambda n_, rng: gen_ar1_classic(n_, phi_hat, sigma_hat, rng),
        n_years=n,
        n_reps=N_REPS,
        seed=SEED + 1,
    )
    methods.append(("(i) AR(1) Gaussian surrogate", "parametric", taus_i))
    print("  (i)   AR(1) classic         done")

    # (ii) AR(1) parametric bootstrap
    taus_ii = null_taus_parametric(
        lambda n_, rng: gen_ar1_parametric(n_, phi_hat, sigma_hat, rng),
        n_years=n,
        n_reps=N_REPS,
        seed=SEED + 2,
    )
    methods.append(("(ii) AR(1) parametric bootstrap", "parametric", taus_ii))
    print("  (ii)  AR(1) parametric      done")

    # (iii) ARFIMA(1, d=0.2, 0)
    taus_iii = null_taus_parametric(
        lambda n_, rng: gen_arfima(n_, phi_hat, sigma_hat, rng),
        n_years=n,
        n_reps=N_REPS,
        seed=SEED + 3,
    )
    methods.append(("(iii) ARFIMA(1, d=0.2, 0)", "parametric", taus_iii))
    print("  (iii) ARFIMA d=0.2          done")

    # (iv) Threshold-AR(1)
    taus_iv = null_taus_parametric(
        lambda n_, rng: gen_tar1(n_, sigma_hat, rng),
        n_years=n,
        n_reps=N_REPS,
        seed=SEED + 4,
    )
    methods.append(("(iv) Threshold-AR(1) 0.3/0.7", "parametric", taus_iv))
    print("  (iv)  TAR(1) 0.3/0.7        done")

    # (v) Moving-block bootstrap L=5
    taus_v = null_taus_resampling(
        lambda r, rng: gen_block_bootstrap(r, block_len=5, rng=rng),
        resid=resid_finite,
        n_reps=N_REPS,
        seed=SEED + 5,
    )
    methods.append(("(v) Moving-block bootstrap (L=5)", "resampling", taus_v))
    print("  (v)   Moving-block L=5      done")

    # (vi) Stationary bootstrap mean L=4
    taus_vi = null_taus_resampling(
        lambda r, rng: gen_stationary_bootstrap(r, mean_block_len=4, rng=rng),
        resid=resid_finite,
        n_reps=N_REPS,
        seed=SEED + 6,
    )
    methods.append(("(vi) Stationary bootstrap (E[L]=4)", "resampling", taus_vi))
    print("  (vi)  Stationary boot E[L]=4  done")

    # (vii) Phase-randomised Fourier surrogate
    taus_vii = null_taus_resampling(
        lambda r, rng: gen_phase_randomised(r, rng=rng),
        resid=resid_finite,
        n_reps=N_REPS,
        seed=SEED + 7,
    )
    methods.append(("(vii) Phase-randomised Fourier", "spectral", taus_vii))
    print("  (vii) Phase-randomised      done")

    # ------------------------------------------------------------------ p-values
    rows: list[dict] = []
    p_values: list[float] = []
    print("\nResults:")
    print(f"  {'method':<42s}  {'n_reps':>6s}  {'tau_obs':>8s}  {'p_value':>8s}  {'med_null':>8s}")
    for name, group, taus in methods:
        finite = taus[np.isfinite(taus)]
        # one-sided p: fraction of surrogate tau >= observed tau
        p_val = float(np.mean(finite >= tau_obs))
        med = float(np.median(finite))
        q025 = float(np.quantile(finite, 0.025))
        q975 = float(np.quantile(finite, 0.975))
        # null quantile at observed tau (i.e. CDF of null at tau_obs)
        null_q_at_obs = float(np.mean(finite <= tau_obs))
        rows.append(
            {
                "method": name,
                "group": group,
                "n_reps": len(finite),
                "observed_tau": float(tau_obs),
                "null_quantile_at_observed": null_q_at_obs,
                "p_value": p_val,
                "median_null_tau": med,
                "null_q025": q025,
                "null_q975": q975,
            }
        )
        p_values.append(p_val)
        print(f"  {name:<42s}  {len(finite):>6d}  {tau_obs:>+8.4f}  {p_val:>8.4f}  {med:>+8.4f}")

    # CSV
    df_out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")

    # ------------------------------------------------------------------ regression
    p_i_observed = p_values[0]
    p_ref = 0.045
    band = (0.030, 0.060)
    passed = band[0] <= p_i_observed <= band[1]
    status = "PASS" if passed else "FAIL"
    print(f"\nREGRESSION CHECK: method (i) p = {p_i_observed:.4f} vs reference 0.045 -> {status}")
    if not passed:
        print(
            f"  ERROR: method (i) p-value {p_i_observed:.4f} outside band [{band[0]:.3f}, {band[1]:.3f}].",
            file=sys.stderr,
        )
        print(
            "  This means the AR(1) Gaussian surrogate has DRIFTED from the R1 baseline.",
            file=sys.stderr,
        )
        sys.exit(2)

    # ------------------------------------------------------------------ decision rule
    median_p = float(np.median(p_values))
    n_significant = int(sum(1 for p in p_values if p < ALPHA))
    if median_p < 0.10 and n_significant >= 4:
        decision = "RETAIN_DIRECTIONAL"
        print(
            f"\nA7 RETAIN: Tropical Andes mass-CSD positive claim retained as "
            f"directional supporting evidence (median p = {median_p:.3f}, "
            f"{n_significant}/7 methods reject at alpha=0.05)."
        )
    else:
        decision = "DOWNGRADE_TO_MARGINAL"
        print(
            f"\nA7 DOWNGRADE: Tropical Andes mass-CSD claim downgraded to "
            f'"sign-consistent but inferentially marginal" (median p = {median_p:.3f}, '
            f"{n_significant}/7 methods reject)."
        )

    # JSON summary
    summary = {
        "region": REGION,
        "year_min": YEAR_MIN,
        "year_max": YEAR_MAX,
        "n_years": int(n),
        "window": WINDOW,
        "detrend": DETREND,
        "observed_tau": float(tau_obs),
        "phi_estimated": float(phi_hat),
        "sigma_estimated": float(sigma_hat),
        "n_reps_per_method": N_REPS,
        "alpha": ALPHA,
        "p_values_by_method": {row["method"]: row["p_value"] for row in rows},
        "median_p": median_p,
        "n_methods_significant": n_significant,
        "decision_rule_result": decision,
        "regression_check_pass": bool(passed),
        "regression_method_i_p_value": float(p_i_observed),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")

    # ------------------------------------------------------------------ figure
    print("\nDrawing figure ...")
    # 1-column width 88 mm = 3.46 in; allow ~110 mm height for two stacked panels
    fig_w_in = 88.0 / 25.4
    fig_h_in = 110.0 / 25.4
    fig, axes = plt.subplots(2, 1, figsize=(fig_w_in, fig_h_in))

    # Panel a -- forest plot of 7 p-values
    ax = axes[0]
    method_short = [
        "i  AR(1) classic",
        "ii  AR(1) parametric",
        "iii  ARFIMA d=0.2",
        "iv  TAR(1) 0.3/0.7",
        "v  Block boot. L=5",
        "vi  Stationary boot.",
        "vii  Phase-randomised",
    ]
    group_colours = [
        WONG["blue"],
        WONG["blue"],
        WONG["blue"],
        WONG["blue"],  # parametric
        WONG["vermillion"],
        WONG["vermillion"],  # resampling
        WONG["green"],  # spectral
    ]
    y_pos = np.arange(len(method_short))[::-1]  # method i at top
    ax.scatter(p_values, y_pos, c=group_colours, s=18, zorder=3)
    for yp, pv in zip(y_pos, p_values):
        ax.plot([0, pv], [yp, yp], color="0.7", lw=0.4, zorder=1)
    ax.axvline(ALPHA, color="0.3", lw=0.6, ls="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(method_short)
    ax.set_xlim(0, 0.2)
    ax.set_xlabel("one-sided p-value")
    ax.set_title("a", loc="left", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel b -- null distributions of Kendall-tau
    ax = axes[1]
    positions = np.arange(1, len(methods) + 1)
    parts = ax.violinplot(
        [m[2][np.isfinite(m[2])] for m in methods],
        positions=positions,
        showextrema=False,
        showmedians=True,
        widths=0.7,
    )
    for body, colour in zip(parts["bodies"], group_colours):
        body.set_facecolor(colour)
        body.set_alpha(0.5)
        body.set_edgecolor("0.2")
        body.set_linewidth(0.4)
    if "cmedians" in parts:
        parts["cmedians"].set_color("0.2")
        parts["cmedians"].set_linewidth(0.6)
    ax.axhline(tau_obs, color="k", lw=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["i", "ii", "iii", "iv", "v", "vi", "vii"],
    )
    ax.set_xlabel("method")
    ax.set_ylabel(r"null Kendall $\tau$")
    ax.set_ylim(-1, 1)
    ax.set_title("b", loc="left", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG}  (exists: {OUT_FIG.exists()})")

    # ------------------------------------------------------------------ report
    print("\n" + "=" * 78)
    print("Final CSV contents:")
    print("=" * 78)
    print(df_out.to_string(index=False))
    print("\n" + "=" * 78)
    print("Final JSON summary:")
    print("=" * 78)
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
