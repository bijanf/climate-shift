"""Dynamical-systems metrics for the Cryospheric Resilience Loss (CRL) theory.

Implements the standard critical-slowing-down (CSD) toolkit applied to
per-glacier annual area time series — lag-1 autocorrelation, variance,
skewness, regime-shift detection, and the Kendall-tau trend on rolling
CSD indicators (the Boers 2021 statistic).

The CRL hypothesis: as a glacier approaches its critical accumulation-
area threshold the recovery time from snowfall perturbations grows, so
AR1 and variance of detrended area rise *before* the area itself
collapses.  Detect that rise across ~50 k glaciers and the climate
exit-from-Holocene story has a mechanistic signature behind it.

References
----------
- Scheffer et al. 2009, Nature — early warnings of critical transitions
- Dakos et al. 2012, PLOS One — robustness across detrending choices
- Boers 2021, PNAS — Kendall-tau on rolling AR1 in Greenland Ice Sheet
- Pettitt 1979, Appl. Stat. — non-parametric change-point test
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats

DetrendMethod = Literal["poly1", "poly2", "diff", "none"]


# ─────────────────────────────────────────────────────────────────────
# Detrending
# ─────────────────────────────────────────────────────────────────────

def detrend(series: np.ndarray, method: DetrendMethod = "poly2") -> np.ndarray:
    """Return the residuals of ``series`` after removing a slow trend.

    CSD theory requires *stationarised* fluctuations — the autocorrelation of
    the raw series is dominated by the trend, not by the recovery dynamics.

    Parameters
    ----------
    series : 1-D array
        Annual time series (NaNs allowed; they are passed through).
    method : str
        - ``"poly1"`` — least-squares straight line
        - ``"poly2"`` — least-squares quadratic (default; matches Boers 2021)
        - ``"diff"`` — first difference (∆x_t = x_t − x_{t-1})
        - ``"none"`` — return ``series`` unchanged
    """
    x = np.asarray(series, dtype=float)
    if method == "none":
        return x
    if method == "diff":
        out = np.full_like(x, np.nan)
        out[1:] = np.diff(x)
        return out

    deg = 1 if method == "poly1" else 2
    t = np.arange(len(x), dtype=float)
    mask = np.isfinite(x)
    if mask.sum() < deg + 2:
        return np.full_like(x, np.nan)
    coefs = np.polyfit(t[mask], x[mask], deg)
    trend = np.polyval(coefs, t)
    return x - trend


# ─────────────────────────────────────────────────────────────────────
# Point estimators (full window)
# ─────────────────────────────────────────────────────────────────────

def ar1(series: np.ndarray) -> float:
    """Lag-1 autocorrelation; NaNs are ignored pairwise."""
    x = np.asarray(series, dtype=float)
    a, b = x[:-1], x[1:]
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 4:
        return np.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def variance(series: np.ndarray) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return float(np.var(x, ddof=1))


def skewness(series: np.ndarray) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return np.nan
    return float(stats.skew(x, bias=False))


# ─────────────────────────────────────────────────────────────────────
# Rolling estimators
# ─────────────────────────────────────────────────────────────────────

def rolling(metric_fn, series: np.ndarray, window: int = 10, step: int = 1):
    """Apply ``metric_fn`` to sliding windows of ``series``.

    Returns ``(window_centers, values)`` — index of the centre of each
    window and the metric value computed on that window.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < window:
        return np.array([]), np.array([])
    centers = np.arange(window // 2, n - window // 2 + (1 if window % 2 else 0), step)
    vals = np.full(len(centers), np.nan)
    for i, c in enumerate(centers):
        lo = c - window // 2
        hi = lo + window
        if hi > n:
            break
        vals[i] = metric_fn(x[lo:hi])
    return centers, vals


def rolling_ar1(series, window=10, step=1):
    return rolling(ar1, series, window, step)


def rolling_variance(series, window=10, step=1):
    return rolling(variance, series, window, step)


def rolling_skewness(series, window=10, step=1):
    return rolling(skewness, series, window, step)


# ─────────────────────────────────────────────────────────────────────
# Pettitt change-point detection
# ─────────────────────────────────────────────────────────────────────

@dataclass
class PettittResult:
    change_idx: int          # 0-based index where the maximum |U_t| occurs
    K: float                  # max |U_t| statistic
    p_value: float            # Pettitt approximate p
    mean_before: float
    mean_after: float


def regime_shift_pettitt(series: np.ndarray) -> PettittResult:
    """Non-parametric Pettitt 1979 change-point test.

    Detects a single abrupt mean-shift in a time series under no normality
    assumption.  ``p_value`` is the standard exponential approximation
    valid for n ≳ 10.
    """
    x = np.asarray(series, dtype=float)
    mask = np.isfinite(x)
    x = x[mask]
    n = len(x)
    if n < 5:
        return PettittResult(-1, np.nan, np.nan, np.nan, np.nan)

    # Vectorised U_t computation via rank trick:
    # U_t = 2 * sum(rank_i for i<=t) - t*(n+1)
    ranks = stats.rankdata(x, method="average")
    cum = np.cumsum(ranks)
    t_idx = np.arange(1, n + 1)
    U = 2 * cum - t_idx * (n + 1)
    abs_U = np.abs(U)
    k_pos = int(np.argmax(abs_U))
    K = float(abs_U[k_pos])
    # Approximate two-sided p-value
    p = 2.0 * np.exp(-6.0 * K ** 2 / (n ** 3 + n ** 2))
    p = min(p, 1.0)
    mean_before = float(np.mean(x[: k_pos + 1]))
    mean_after = float(np.mean(x[k_pos + 1:]))
    return PettittResult(k_pos, K, p, mean_before, mean_after)


# ─────────────────────────────────────────────────────────────────────
# Boers 2021 statistic — Kendall tau on rolling CSD trajectories
# ─────────────────────────────────────────────────────────────────────

def csd_kendall_tau(metric_values: np.ndarray) -> tuple[float, float]:
    """Kendall-tau correlation between time index and a rolling CSD metric.

    Positive tau (with low p) is the canonical Boers 2021 / Lenton 2012
    fingerprint that the underlying CSD metric (AR1, variance) is rising —
    i.e. the system is losing resilience.
    """
    y = np.asarray(metric_values, dtype=float)
    mask = np.isfinite(y)
    if mask.sum() < 5:
        return np.nan, np.nan
    t = np.arange(len(y))[mask]
    y = y[mask]
    tau, p = stats.kendalltau(t, y)
    return float(tau), float(p)


# ─────────────────────────────────────────────────────────────────────
# Two-window summary: the headline H1 / H2 statistic
# ─────────────────────────────────────────────────────────────────────

@dataclass
class TwoWindowResilience:
    ar1_early: float
    ar1_late: float
    delta_ar1: float
    var_early: float
    var_late: float
    delta_var: float
    n_early: int
    n_late: int


def two_window_resilience(
    series: np.ndarray,
    years: np.ndarray,
    split_year: int = 2005,
    detrend_method: DetrendMethod = "poly2",
) -> TwoWindowResilience:
    """Compute AR1/variance separately in two halves.

    Convenience wrapper used to evaluate H1 (per-glacier ∆AR1) and H2 (per-
    glacier ∆ρ_glacier-climate) at scale.  Detrending is applied to the
    *full* series so the split halves share a common baseline.
    """
    x = np.asarray(series, dtype=float)
    yrs = np.asarray(years)
    resid = detrend(x, method=detrend_method)
    early_mask = yrs < split_year
    late_mask = yrs >= split_year
    a_e, a_l = ar1(resid[early_mask]), ar1(resid[late_mask])
    v_e, v_l = variance(resid[early_mask]), variance(resid[late_mask])
    return TwoWindowResilience(
        ar1_early=a_e,
        ar1_late=a_l,
        delta_ar1=a_l - a_e if np.isfinite(a_e + a_l) else np.nan,
        var_early=v_e,
        var_late=v_l,
        delta_var=v_l - v_e if np.isfinite(v_e + v_l) else np.nan,
        n_early=int(early_mask.sum()),
        n_late=int(late_mask.sum()),
    )
