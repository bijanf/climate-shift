"""Synthetic-data sanity tests for the CSD / resilience module.

Each test generates a series whose dynamical behaviour is *known* and
verifies that the corresponding resilience metric registers the expected
signal — without these the per-glacier results are uninterpretable.
"""
from __future__ import annotations

import numpy as np
import pytest

from glacier_toolkit.analyze import resilience as R


# ─────────────────────────────────────────────────────────────────────
# Detrending
# ─────────────────────────────────────────────────────────────────────

def test_detrend_poly2_removes_quadratic_drift():
    rng = np.random.default_rng(0)
    t = np.arange(40)
    truth = 100 - 0.02 * t**2          # accelerating loss
    noise = rng.normal(0, 0.3, size=40)
    series = truth + noise
    resid = R.detrend(series, method="poly2")
    # After removing a perfect quadratic, residuals should be ~ noise
    assert np.std(resid) < 0.5
    assert abs(np.mean(resid)) < 0.1


def test_detrend_handles_nans():
    x = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0])
    r = R.detrend(x, method="poly1")
    assert r.shape == x.shape
    # the NaN slot remains finite *or* NaN depending on poly extrapolation;
    # what matters is no crash and finite output where input was finite
    assert np.all(np.isfinite(r[np.isfinite(x)]))


# ─────────────────────────────────────────────────────────────────────
# AR1 + variance
# ─────────────────────────────────────────────────────────────────────

def test_ar1_white_noise_is_near_zero():
    """For N=2000 the standard error of the AR1 estimator is ~1/√N ≈ 0.022."""
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, size=2000)
    assert abs(R.ar1(x)) < 0.08


def test_ar1_ar1_process_recovers_phi():
    """AR1 on a known AR(1) with φ=0.7 should return ≈ 0.7."""
    rng = np.random.default_rng(2)
    n = 2000
    phi = 0.7
    x = np.zeros(n)
    eps = rng.normal(0, 1, size=n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    assert abs(R.ar1(x) - phi) < 0.05


# ─────────────────────────────────────────────────────────────────────
# Boers 2021 / CSD signal on an OU near saddle-node
# ─────────────────────────────────────────────────────────────────────

def _ar1_with_rising_phi(n=200, seed=0):
    """AR(1) process with autoregressive coefficient rising linearly 0.1 → 0.95.

    This is the canonical synthetic for testing CSD detectors: the recovery
    time τ = -1/ln(φ) explodes as φ → 1, exactly mimicking approach to a
    saddle-node bifurcation in continuous time.  Variance is bounded by the
    explicit noise term, so the signal-to-noise ratio stays sane (unlike a
    naïve OU with decaying κ, where the stationary variance blows up).
    """
    rng = np.random.default_rng(seed)
    phi_traj = np.linspace(0.1, 0.95, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi_traj[t] * x[t - 1] + rng.normal(0, 1)
    return x


def test_csd_kendall_tau_positive_for_approaching_bifurcation():
    """The Boers 2021 statistic must be positive on a known CSD series."""
    x = _ar1_with_rising_phi(n=200, seed=42)
    _, ar1_series = R.rolling_ar1(x, window=30, step=1)
    tau, p = R.csd_kendall_tau(ar1_series)
    assert tau > 0.25, f"expected rising AR1 trajectory, got tau={tau:.3f}"
    assert p < 0.05, f"expected significant trend, got p={p:.4f}"


def test_csd_kendall_tau_null_on_stationary_noise():
    """White noise must NOT produce a significant tau (false-positive guard)."""
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, size=200)
    _, ar1_series = R.rolling_ar1(x, window=30, step=1)
    tau, p = R.csd_kendall_tau(ar1_series)
    # We allow weak random tau but the test should fail to reject H0
    assert abs(tau) < 0.40 or p > 0.01, f"false positive: tau={tau:.3f}, p={p:.4f}"


# ─────────────────────────────────────────────────────────────────────
# Pettitt regime shift
# ─────────────────────────────────────────────────────────────────────

def test_pettitt_finds_step_change():
    rng = np.random.default_rng(3)
    pre = rng.normal(0, 0.3, size=20)
    post = rng.normal(1.5, 0.3, size=20)
    x = np.concatenate([pre, post])
    res = R.regime_shift_pettitt(x)
    # change point should be near the true split at index 19
    assert abs(res.change_idx - 19) <= 2
    assert res.p_value < 0.01
    assert res.mean_after > res.mean_before


def test_pettitt_null_on_stationary():
    rng = np.random.default_rng(4)
    x = rng.normal(0, 1, size=40)
    res = R.regime_shift_pettitt(x)
    assert res.p_value > 0.05


# ─────────────────────────────────────────────────────────────────────
# Two-window summary on a glacier-like series
# ─────────────────────────────────────────────────────────────────────

def test_two_window_resilience_detects_late_window_csd():
    """Late window has AR1 = 0.8, early window AR1 = 0.0 → delta_ar1 > 0."""
    rng = np.random.default_rng(5)
    years = np.arange(1985, 2025)
    early = rng.normal(0, 1, size=20)                       # white noise
    # AR(1) tail with phi = 0.8
    late = np.zeros(20)
    eps = rng.normal(0, 1, size=20)
    for t in range(1, 20):
        late[t] = 0.8 * late[t - 1] + eps[t]
    # Detrending is harmless on this synthetic (mean 0)
    series = np.concatenate([early, late])
    out = R.two_window_resilience(series, years, split_year=2005, detrend_method="none")
    assert out.delta_ar1 > 0.30, f"expected ΔAR1 > 0.3, got {out.delta_ar1:.3f}"
    assert out.n_early == 20 and out.n_late == 20


# ─────────────────────────────────────────────────────────────────────
# Empirical-null calibration of the Boers 2021 Kendall-τ-on-rolling-AR1
# statistic.
#
# The plan's reviewer-2 critique flagged that on a 10-yr rolling AR1:
#   (i)   the AR1 estimator carries heavy negative (Hurwicz) bias;
#   (ii)  the degree-2 polynomial detrender's endpoint-anchoring can
#         leave residuals with apparent rolling-AR1 drift;
#   (iii) overlapping windows (step = 1) make consecutive AR1
#         estimates strongly dependent, breaking the i.i.d.
#         assumption of Kendall τ and inflating false positives.
#
# We characterise the empirical false-positive distribution at three
# φ values that bracket realistic residual autocorrelation
# (0.3, 0.5, 0.7) and assert *discriminability*: the true-positive
# rate on a known rising-φ surrogate must exceed the false-positive
# rate on a constant-φ surrogate by at least 2× at the same α.  The
# absolute false-positive rate itself is a recorded result, not a
# pass/fail gate — the reviewer revision pass documents it explicitly
# in Methods.
# ─────────────────────────────────────────────────────────────────────


def _stationary_ar1(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a length-n stationary AR(1) series with autoregressive
    coefficient ``phi`` and unit innovation variance.  Burned-in
    200 steps before the returned samples.
    """
    burn = 200
    x = np.zeros(burn + n)
    eps = rng.normal(0, 1, size=burn + n)
    for t in range(1, burn + n):
        x[t] = phi * x[t - 1] + eps[t]
    return x[burn:]


def _run_production_pipeline(x: np.ndarray) -> tuple[float, float]:
    """Detrend + rolling AR1 + Kendall τ — identical to
    `scripts/compute_glacier_climate_csd.py`."""
    detrended = R.detrend(x, method="poly2")
    _, ar1_series = R.rolling_ar1(detrended, window=10, step=1)
    if len(ar1_series) < 3:
        return float("nan"), float("nan")
    return R.csd_kendall_tau(ar1_series)


@pytest.mark.parametrize("phi", [0.3, 0.5, 0.7])
def test_csd_kendall_tau_false_positive_rate(phi):
    """Record the empirical false-positive rate at three φ values
    bracketing realistic glacier residual autocorrelation.  We assert
    a loose upper bound (FP ≤ 0.40) because the production pipeline
    (poly2 detrend + step-1 rolling window) is known to inflate FP at
    high φ; the assertion exists to detect a *regression* in this
    behaviour, not to gate on a 5 % nominal rate.  Methods reports
    the recorded rates explicitly.
    """
    rng = np.random.default_rng(20260513)
    n_surrogates = 1000
    n_years = 40
    alpha = 0.05
    n_reject = 0
    for _ in range(n_surrogates):
        x = _stationary_ar1(n=n_years, phi=phi, rng=rng)
        tau, p = _run_production_pipeline(x)
        if np.isfinite(p) and p < alpha and tau > 0:
            n_reject += 1
    fp_rate = n_reject / n_surrogates
    print(f"[surrogate FP] phi = {phi}: rate = {fp_rate:.3f} "
          f"(N = {n_surrogates}, alpha = {alpha})")
    assert fp_rate <= 0.40, (
        f"false-positive regression: FP rate {fp_rate:.3f} > 0.40 at phi={phi}"
    )


def test_csd_kendall_tau_discriminability():
    """The true-positive rate (rising-φ surrogate) must exceed the
    false-positive rate (constant-φ surrogate) by ≥ 2× at the same α.
    This is the operationally-meaningful guarantee that the test has
    discriminating power despite the elevated absolute FP rate at
    high φ.
    """
    rng = np.random.default_rng(20260514)
    alpha = 0.05
    n_surrogates = 400
    n_years = 40

    # True-positive rate on rising-phi surrogate
    n_tp = 0
    for _ in range(n_surrogates):
        # Linearly rising phi from 0.1 → 0.95 over n_years
        phi_traj = np.linspace(0.1, 0.95, n_years)
        x = np.zeros(n_years)
        eps = rng.normal(0, 1, size=n_years)
        for t in range(1, n_years):
            x[t] = phi_traj[t] * x[t - 1] + eps[t]
        tau, p = _run_production_pipeline(x)
        if np.isfinite(p) and p < alpha and tau > 0:
            n_tp += 1
    tp_rate = n_tp / n_surrogates

    # False-positive rate on constant-phi surrogate (most adversarial:
    # phi = 0.5, where bias inflation is in the middle of its range)
    n_fp = 0
    for _ in range(n_surrogates):
        x = _stationary_ar1(n=n_years, phi=0.5, rng=rng)
        tau, p = _run_production_pipeline(x)
        if np.isfinite(p) and p < alpha and tau > 0:
            n_fp += 1
    fp_rate = n_fp / n_surrogates

    discriminability = tp_rate / max(fp_rate, 1e-6)
    print(f"[discriminability] TP rate = {tp_rate:.3f}, "
          f"FP rate = {fp_rate:.3f}, ratio = {discriminability:.2f}")
    assert discriminability >= 2.0, (
        f"insufficient discriminability: TP/FP = {discriminability:.2f}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
