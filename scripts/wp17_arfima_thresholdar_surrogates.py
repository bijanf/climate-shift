#!/usr/bin/env python
"""WP17 — ARFIMA(1, d, 0) and threshold-AR(1) surrogate FP-rate calibration.

Reviewer R2 Recommendation 7: stratify the surrogate false-positive rate
of the rolling-AR1 Kendall-tau pipeline by record length and by stronger
nulls than pure AR(1).  We add two new null processes:

1. ARFIMA(1, d, 0) — AR(1) coefficient ``phi_ar`` combined with fractional
   integration order ``d``.  Generated via Davies–Harte FFT embedding of
   the fractional-Gaussian-noise autocovariance, then passed through the
   AR(1) filter.
2. Threshold-AR(1) — regime-switching AR(1) with two coefficients
   ``(phi_1, phi_2)`` either side of a threshold ``c``.

For each null and for n_years in {25, 30, 35, 40} we run 1000 surrogates,
detrend (poly-2), compute rolling 10-yr AR1, take Kendall-tau, and tally
the fraction with p < 0.05.  We also estimate detection power for a
linearly drifting AR(1) coefficient.

Outputs
-------
glacier_outputs/paper/surrogate_fp_rate_stratified.csv
glacier_outputs/paper/surrogate_power_delta_phi_0p2.csv
paper/figures/fig_surrogate_comparison.pdf

References
----------
- Davies & Harte 1987, Biometrika — fast simulation of stationary
  Gaussian time series via circulant embedding.
- Beran 1994, Statistics for long-memory processes (ARFIMA gamma_k).
- Tong 1990, Non-linear time series — threshold autoregression.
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
from scipy.special import gammaln

REPO_ROOT = Path("/home/bijanf/Documents/climate_shift")
sys.path.insert(0, str(REPO_ROOT))

from glacier_toolkit.analyze.resilience import (
    csd_kendall_tau,
    detrend,
    rolling_ar1,
)

# ---------------------------------------------------------------------------
# Springer Nature figure rcParams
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

OUT_CSV_FP = REPO_ROOT / "glacier_outputs" / "paper" / "surrogate_fp_rate_stratified.csv"
OUT_CSV_POWER = REPO_ROOT / "glacier_outputs" / "paper" / "surrogate_power_delta_phi_0p2.csv"
OUT_FIG = REPO_ROOT / "paper" / "figures" / "fig_surrogate_comparison.pdf"

SEED = 42
N_SURROGATES = 1000
N_YEARS_GRID = [25, 30, 35, 40]
WINDOW = 10
ALPHA = 0.05


# ---------------------------------------------------------------------------
# 1. Davies–Harte FFT-based fractional-Gaussian-noise simulator
# ---------------------------------------------------------------------------


def fgn_autocov(n: int, d: float, sigma: float = 1.0) -> np.ndarray:
    """Autocovariance gamma_k of FI(d) noise for k = 0 .. n-1.

    gamma_k = sigma^2 * Gamma(k + d) * Gamma(1 - d)
                       / (Gamma(k + 1 - d) * Gamma(d))

    Computed via log-gamma for numerical stability across the lag range.
    For d == 0 this collapses to gamma_0 = sigma^2, gamma_k = 0 (k > 0)
    after the limit; we handle d == 0 explicitly.
    """
    k = np.arange(n)
    if abs(d) < 1e-12:
        out = np.zeros(n)
        out[0] = sigma**2
        return out
    # Log-gamma form: log(Gamma(k+d)) - log(Gamma(k+1-d))
    #                + log(Gamma(1-d)) - log(Gamma(d))
    log_g = gammaln(k + d) - gammaln(k + 1.0 - d) + gammaln(1.0 - d) - gammaln(d)
    return sigma**2 * np.exp(log_g)


def davies_harte_fgn(n: int, d: float, rng: np.random.Generator, sigma: float = 1.0) -> np.ndarray:
    """Generate a length-n fractional-Gaussian-noise (FI(d)) realisation.

    Uses Davies–Harte circulant embedding of size 2N where N is the next
    power of two >= n.  Requires d in (-0.5, 0.5).
    """
    if not (-0.5 < d < 0.5):
        raise ValueError("d must lie in (-0.5, 0.5)")
    # Next power of two >= n for FFT efficiency
    N = 1
    while n > N:
        N *= 2
    gamma = fgn_autocov(N + 1, d, sigma=sigma)
    # Build the circulant first row: [g_0, g_1, ..., g_N, g_{N-1}, ..., g_1]
    c = np.concatenate([gamma[: N + 1], gamma[1:N][::-1]])
    lam = np.fft.fft(c).real  # eigenvalues; must be non-negative for valid embedding
    if np.any(lam < -1e-8):
        raise RuntimeError("Davies–Harte embedding not non-negative-definite for d=%g" % d)
    lam = np.clip(lam, 0.0, None)
    M = len(c)  # = 2N
    # Two independent standard-Gaussian sequences
    W1 = rng.standard_normal(M)
    W2 = rng.standard_normal(M)
    # Complex Gaussian vector with the right symmetry (Wood–Chan 1994)
    Z = np.empty(M, dtype=complex)
    Z[0] = np.sqrt(lam[0]) * W1[0]
    Z[M // 2] = np.sqrt(lam[M // 2]) * W1[M // 2]
    k = np.arange(1, M // 2)
    Z[k] = np.sqrt(lam[k] / 2.0) * (W1[k] + 1j * W2[k])
    Z[M - k] = np.conj(Z[k])
    x = np.fft.ifft(Z).real * np.sqrt(M)
    return x[:n]


def arfima_1_d_0(
    n: int,
    phi_ar: float,
    d: float,
    rng: np.random.Generator,
    sigma: float = 1.0,
    burn: int = 200,
) -> np.ndarray:
    """ARFIMA(1, d, 0): FI(d) innovations passed through an AR(1) filter.

    x_t = phi_ar * x_{t-1} + epsilon_t,  epsilon ~ FI(d).

    A 200-step burn-in is applied to remove transients from the AR(1)
    recursion (the FI(d) noise itself is generated with stationary
    spectral structure by Davies–Harte and needs no burn-in).
    """
    eps = davies_harte_fgn(n + burn, d, rng, sigma=sigma)
    x = np.empty(n + burn)
    x[0] = eps[0] / np.sqrt(max(1.0 - phi_ar**2, 1e-6)) if abs(phi_ar) < 1 else eps[0]
    for t in range(1, n + burn):
        x[t] = phi_ar * x[t - 1] + eps[t]
    return x[burn:]


# ---------------------------------------------------------------------------
# 2. Threshold-AR(1) simulator
# ---------------------------------------------------------------------------


def tar1(
    n: int,
    phi_1: float,
    phi_2: float,
    c: float,
    rng: np.random.Generator,
    sigma: float = 1.0,
    burn: int = 200,
) -> np.ndarray:
    """Threshold AR(1):  x_t = phi_1 x_{t-1} 1{x_{t-1} <= c}
    + phi_2 x_{t-1} 1{x_{t-1} > c} + eps_t."""
    total = n + burn
    eps = rng.normal(0.0, sigma, size=total)
    x = np.zeros(total)
    for t in range(1, total):
        prev = x[t - 1]
        phi = phi_1 if prev <= c else phi_2
        x[t] = phi * prev + eps[t]
    return x[burn:]


# ---------------------------------------------------------------------------
# 3. Existing AR(1) (re-implemented locally so the SAME RNG sequence drives it
# as drives the new nulls, for fair seeded comparison)
# ---------------------------------------------------------------------------


def ar1_surrogate_local(
    n: int, phi: float, rng: np.random.Generator, sigma: float = 1.0
) -> np.ndarray:
    eps = rng.normal(0.0, sigma, size=n)
    x = np.empty(n)
    x[0] = eps[0] / np.sqrt(max(1.0 - phi**2, 1e-6)) if abs(phi) < 1 else eps[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


# ---------------------------------------------------------------------------
# 4. FP-rate driver
# ---------------------------------------------------------------------------


def fp_rate_for_generator(generator_fn, n_years: int, n_reps: int, seed: int) -> float:
    """Run ``n_reps`` surrogates of length ``n_years`` via ``generator_fn(n, rng)``,
    detrend (poly-2), compute Kendall-tau on rolling-10 AR1, and return
    the fraction with tau > 0 AND p < 0.05.

    This matches ``glacier_toolkit.analyze.resilience_mass.empirical_null_fp_rate``
    — a one-sided test against the alternative ``H1: tau > 0`` (rising
    autocorrelation = CSD), which is the actual decision rule used in the
    paper's regional Boers-2021 detections."""
    rng = np.random.default_rng(seed)
    pos = 0
    for _ in range(n_reps):
        x = generator_fn(n_years, rng)
        resid = detrend(x, method="poly2")
        _, ar1_vals = rolling_ar1(resid, window=WINDOW)
        tau, p = csd_kendall_tau(ar1_vals)
        if np.isfinite(tau) and tau > 0 and np.isfinite(p) and p < ALPHA:
            pos += 1
    return pos / n_reps


# ---------------------------------------------------------------------------
# 5. Power driver: AR(1) with linearly rising phi
# ---------------------------------------------------------------------------


def ar1_linear_drift(n: int, phi0: float, phi1: float, rng: np.random.Generator) -> np.ndarray:
    phis = np.linspace(phi0, phi1, n)
    eps = rng.normal(0.0, 1.0, size=n)
    x = np.empty(n)
    x[0] = eps[0] / np.sqrt(max(1.0 - phis[0] ** 2, 1e-6))
    for t in range(1, n):
        x[t] = phis[t] * x[t - 1] + eps[t]
    return x


def power_at_delta(n_years: int, delta: float, n_reps: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    pos = 0
    for _ in range(n_reps):
        x = ar1_linear_drift(n_years, 0.3, 0.3 + delta, rng)
        resid = detrend(x, method="poly2")
        _, ar1_vals = rolling_ar1(resid, window=WINDOW)
        tau, p = csd_kendall_tau(ar1_vals)
        if np.isfinite(p) and np.isfinite(tau) and tau > 0 and p < ALPHA:
            pos += 1
    return pos / n_reps


# ---------------------------------------------------------------------------
# 6. Validation: ARFIMA autocovariance sanity check
# ---------------------------------------------------------------------------


def _validate_davies_harte() -> None:
    """Sanity-check empirical lag-1..10 ACF for d=0 vs d=0.3."""
    rng = np.random.default_rng(SEED)
    # d=0 case: FI(0) noise should be approximately white
    n = 4096
    x0 = davies_harte_fgn(n, 0.0, rng)
    acf0 = [float(np.corrcoef(x0[:-k], x0[k:])[0, 1]) for k in range(1, 11)]
    x3 = davies_harte_fgn(n, 0.3, rng)
    acf3 = [float(np.corrcoef(x3[:-k], x3[k:])[0, 1]) for k in range(1, 11)]
    print("[validate] empirical ACF d=0.0 lags 1..10: " + ", ".join(f"{v:+.3f}" for v in acf0))
    print("[validate] empirical ACF d=0.3 lags 1..10: " + ", ".join(f"{v:+.3f}" for v in acf3))
    print(
        f"[validate] mean |ACF| d=0.0 -> {np.mean(np.abs(acf0)):.3f}  "
        f"d=0.3 -> {np.mean(np.abs(acf3)):.3f} (should be higher)"
    )


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("=" * 78)
    print("WP17 — ARFIMA & threshold-AR(1) surrogate FP-rate calibration")
    print("=" * 78)

    _validate_davies_harte()

    # Generator specs: (label, parameter dict, builder)
    specs = [
        ("AR1", {"phi": 0.5}, lambda n, rng: ar1_surrogate_local(n, 0.5, rng)),
        ("ARFIMA", {"phi_ar": 0.5, "d": 0.1}, lambda n, rng: arfima_1_d_0(n, 0.5, 0.1, rng)),
        ("ARFIMA", {"phi_ar": 0.5, "d": 0.2}, lambda n, rng: arfima_1_d_0(n, 0.5, 0.2, rng)),
        ("ARFIMA", {"phi_ar": 0.5, "d": 0.3}, lambda n, rng: arfima_1_d_0(n, 0.5, 0.3, rng)),
        (
            "TAR1",
            {"phi_1": 0.3, "phi_2": 0.7, "c": 0.0},
            lambda n, rng: tar1(n, 0.3, 0.7, 0.0, rng),
        ),
    ]

    fp_rows: list[dict] = []
    for s_idx, (label, params, builder) in enumerate(specs):
        for n_years in N_YEARS_GRID:
            # Distinct seed per (spec, n_years) so each cell has its own
            # 1000-surrogate sequence (still deterministic via SEED).
            seed = SEED + 1000 * s_idx + n_years
            rate = fp_rate_for_generator(builder, n_years, N_SURROGATES, seed)
            fp_rows.append(
                {
                    "surrogate_type": label,
                    "parameters_json": json.dumps(params),
                    "n_years": n_years,
                    "n_reps": N_SURROGATES,
                    "fp_rate_at_alpha_005": rate,
                }
            )
    fp_df = pd.DataFrame(fp_rows)
    OUT_CSV_FP.parent.mkdir(parents=True, exist_ok=True)
    fp_df.to_csv(OUT_CSV_FP, index=False)
    print("\nStratified FP-rate table (alpha = 0.05):")
    pivot = fp_df.pivot_table(
        index=["surrogate_type", "parameters_json"],
        columns="n_years",
        values="fp_rate_at_alpha_005",
    )
    print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))

    # --- Validation checks --------------------------------------------------
    ar1_40 = fp_df[(fp_df["surrogate_type"] == "AR1") & (fp_df["n_years"] == 40)][
        "fp_rate_at_alpha_005"
    ].iloc[0]
    ar1_25 = fp_df[(fp_df["surrogate_type"] == "AR1") & (fp_df["n_years"] == 25)][
        "fp_rate_at_alpha_005"
    ].iloc[0]
    mask_d03_40 = (
        (fp_df["surrogate_type"] == "ARFIMA")
        & (fp_df["n_years"] == 40)
        & fp_df["parameters_json"].apply(lambda s: json.loads(s).get("d") == 0.3)
    )
    arfima_d03_40 = fp_df.loc[mask_d03_40, "fp_rate_at_alpha_005"].iloc[0]
    print(f"\n[validate] AR(1) phi=0.5 n=40 FP rate = {ar1_40:.3f}  (expected ~0.225 +/- 0.030)")
    print(
        f"[validate] AR(1) phi=0.5 n=25 FP rate = {ar1_25:.3f}  "
        f"(must exceed n=40 value {ar1_40:.3f})"
    )
    print(
        f"[validate] ARFIMA d=0.3 n=40 FP rate = {arfima_d03_40:.3f}  "
        f"(must exceed AR(1) n=40 value {ar1_40:.3f})"
    )
    if not (abs(ar1_40 - 0.225) <= 0.030):
        print("WARNING: AR(1) n=40 baseline OUT of ±0.030 band")
    if not (ar1_25 > ar1_40):
        print("WARNING: record-length inflation NOT observed for AR(1)")
    if not (arfima_d03_40 > ar1_40):
        print("WARNING: ARFIMA d=0.3 did NOT exceed AR(1) at n=40")

    # --- Power table --------------------------------------------------------
    power_rows: list[dict] = []
    for d_idx, delta in enumerate([0.1, 0.2, 0.3]):
        seed = SEED + 50_000 + 1000 * d_idx
        pw = power_at_delta(40, delta, N_SURROGATES, seed)
        power_rows.append(
            {
                "delta_phi": delta,
                "n_years": 40,
                "n_reps": N_SURROGATES,
                "power": pw,
            }
        )
    power_df = pd.DataFrame(power_rows)
    power_df.to_csv(OUT_CSV_POWER, index=False)
    print("\nPower (AR(1) with phi linearly rising 0.3 -> 0.3 + delta over 40 yr):")
    print(power_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ----------------------------------------------------------------------
    # Figure
    # ----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 65 / 25.4))
    # Panel a: FP rate vs n_years
    ax = axes[0]
    spec_keys = []
    for label, params, _ in specs:
        key = (label, json.dumps(params))
        spec_keys.append(key)
    palette = [WONG["black"], WONG["skyblue"], WONG["blue"], WONG["vermillion"], WONG["green"]]
    for (label, pj), colour in zip(spec_keys, palette):
        sub = fp_df[
            (fp_df["surrogate_type"] == label) & (fp_df["parameters_json"] == pj)
        ].sort_values("n_years")
        # Compact legend label
        params = json.loads(pj)
        if label == "AR1":
            leg = f"AR(1) phi={params['phi']:.1f}"
        elif label == "ARFIMA":
            leg = f"ARFIMA phi={params['phi_ar']:.1f}, d={params['d']:.1f}"
        else:
            leg = "TAR(1) 0.3/0.7"
        ax.plot(
            sub["n_years"], sub["fp_rate_at_alpha_005"], "o-", color=colour, label=leg, lw=1.0, ms=3
        )
    ax.axhline(0.05, color="grey", lw=0.7, ls=":")
    ax.set_xlabel("Record length (years)")
    ax.set_ylabel("False-positive rate")
    ax.set_title("a  FP rate vs n", loc="left")
    ax.set_xticks(N_YEARS_GRID)
    ax.set_ylim(0, max(0.45, fp_df["fp_rate_at_alpha_005"].max() * 1.1))
    ax.legend(frameon=False, loc="upper right")

    # Panel b: Power vs delta_phi
    ax = axes[1]
    ax.plot(
        power_df["delta_phi"],
        power_df["power"],
        "o-",
        color=WONG["blue"],
        lw=1.0,
        ms=3,
        label="AR(1) drift, n=40",
    )
    ax.axhline(0.05, color="grey", lw=0.7, ls=":")
    ax.axhline(0.80, color="grey", lw=0.7, ls="--")
    ax.set_xlabel(r"$\Delta\varphi$ (40-yr linear drift)")
    ax.set_ylabel("Power")
    ax.set_title("b  Detection power", loc="left")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="lower right")

    # Panel c: bar n=25 vs n=40 by surrogate type
    ax = axes[2]
    short_labels = []
    rates_25 = []
    rates_40 = []
    for (label, pj), colour in zip(spec_keys, palette):
        params = json.loads(pj)
        if label == "AR1":
            short = "AR(1)"
        elif label == "ARFIMA":
            short = f"FI d={params['d']:.1f}"
        else:
            short = "TAR(1)"
        short_labels.append(short)
        rates_25.append(
            fp_df[
                (fp_df["surrogate_type"] == label)
                & (fp_df["parameters_json"] == pj)
                & (fp_df["n_years"] == 25)
            ]["fp_rate_at_alpha_005"].iloc[0]
        )
        rates_40.append(
            fp_df[
                (fp_df["surrogate_type"] == label)
                & (fp_df["parameters_json"] == pj)
                & (fp_df["n_years"] == 40)
            ]["fp_rate_at_alpha_005"].iloc[0]
        )
    x = np.arange(len(short_labels))
    w = 0.4
    ax.bar(x - w / 2, rates_25, w, color=WONG["vermillion"], label="n = 25")
    ax.bar(x + w / 2, rates_40, w, color=WONG["blue"], label="n = 40")
    ax.axhline(0.05, color="grey", lw=0.7, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=25, ha="right")
    ax.set_ylabel("False-positive rate")
    ax.set_title("c  Record-length effect", loc="left")
    ax.legend(frameon=False, loc="upper right")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    print("\nWrote:")
    print(f"  {OUT_CSV_FP}")
    print(f"  {OUT_CSV_POWER}")
    print(f"  {OUT_FIG}")


if __name__ == "__main__":
    main()
