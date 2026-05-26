"""Dual-metric CSD pipeline — apply the area-CSD primitives from
``resilience.py`` to per-glacier annual mass-balance (SMB) time series.

Same Boers-2021 statistic on the rolling AR1 of a poly-2-detrended series,
same Pettitt change-point, same two-window summary — only the input differs
(annual SMB in m w.e./yr from Dussaillant 2025, instead of annual area in km²
from the Landsat NDSI pipeline).

The rationale is methodological symmetry: reviewers see exactly one
estimator path with two inputs, and the cross-input contrast is the new
empirical finding (a "buffered" region can be null on area-CSD while
positive on mass-CSD, which is the empirical signature of mass-loss-masked
dynamics under thick debris cover).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .resilience import (
    csd_kendall_tau,
    detrend,
    regime_shift_pettitt,
    rolling_ar1,
    two_window_resilience,
)

DEFAULT_MASS_CSV = Path(
    "/home/bijanf/Documents/climate_shift/glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv"
)


# ─────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────

def load_mass_balance(path: Path = DEFAULT_MASS_CSV) -> pd.DataFrame:
    """Load the aligned per-glacier annual mass balance long table.

    Columns: ``glac_id, rgi_id, glacier_region, year, smb_m_we_yr, area_km2``.
    """
    df = pd.read_csv(path)
    df = df.sort_values(["glac_id", "year"]).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────
# Regional aggregation
# ─────────────────────────────────────────────────────────────────────
# Dussaillant 2025 temporally downscales using regional anomaly references,
# so per-glacier annual residuals are not independent — many glaciers in a
# region share the same inferred annual signal.  The honest unit of analysis
# is therefore the *regional* area-weighted mean SMB time series (one per
# RGI region), on which we run the same Boers-2021 CSD pipeline.  This
# parallels Boers's original Greenland-Ice-Sheet-wide application.

def regional_mean_smb(
    mass_df: pd.DataFrame,
    year_min: int = 1976,
    year_max: int = 2024,
) -> pd.DataFrame:
    """Area-weighted regional mean SMB per year.

    Output schema: ``glacier_region, year, smb_m_we_yr, n_glaciers, total_area_km2``.
    """
    sub = mass_df[(mass_df["year"] >= year_min) & (mass_df["year"] <= year_max)].copy()
    sub["weighted"] = sub["smb_m_we_yr"] * sub["area_km2"]
    agg = (
        sub.groupby(["glacier_region", "year"])
        .agg(
            weighted_sum=("weighted", "sum"),
            total_area=("area_km2", "sum"),
            n=("glac_id", "nunique"),
        )
        .reset_index()
    )
    agg["smb_m_we_yr"] = agg["weighted_sum"] / agg["total_area"]
    agg = agg.rename(columns={"n": "n_glaciers", "total_area": "total_area_km2"})
    return agg[["glacier_region", "year", "smb_m_we_yr", "n_glaciers", "total_area_km2"]]


def regional_mass_csd(
    mass_df: pd.DataFrame,
    window: int = 10,
    detrend_method: str = "poly2",
    split_year: int = 2005,
    year_min: int = 1976,
    year_max: int = 2024,
) -> pd.DataFrame:
    """Apply Boers-2021 CSD pipeline to each region's area-weighted mean SMB.

    Returns one row per region with kendall-τ on rolling AR1, p-value,
    Pettitt change-point year, two-window ΔAR1, etc.
    """
    reg = regional_mean_smb(mass_df, year_min=year_min, year_max=year_max)
    rows: list[dict] = []
    for region, g in reg.groupby("glacier_region"):
        g = g.sort_values("year")
        yrs = g["year"].to_numpy()
        smb = g["smb_m_we_yr"].to_numpy(dtype=float)
        if len(smb) < window + 5:
            continue
        stats = mass_csd_per_glacier(
            yrs, smb, window=window, detrend_method=detrend_method, split_year=split_year
        )
        stats["glacier_region"] = region
        stats["n_years"] = int(len(smb))
        stats["total_area_km2"] = float(g["total_area_km2"].mean())
        stats["n_glaciers"] = int(g["n_glaciers"].max())
        rows.append(stats)
    return pd.DataFrame(rows).sort_values("kendall_tau_ar1", ascending=False).reset_index(drop=True)


def per_glacier_series(
    mass_df: pd.DataFrame,
    year_min: int = 1976,
    year_max: int = 2024,
    min_years: int = 30,
) -> dict[str, tuple[np.ndarray, np.ndarray, str]]:
    """Return ``{glac_id: (years, smb, region)}`` for glaciers with ≥ ``min_years`` annual values."""
    out: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    sub = mass_df[(mass_df["year"] >= year_min) & (mass_df["year"] <= year_max)]
    for gid, g in sub.groupby("glac_id"):
        if len(g) < min_years:
            continue
        g = g.sort_values("year")
        out[gid] = (
            g["year"].to_numpy(),
            g["smb_m_we_yr"].to_numpy(dtype=float),
            g["glacier_region"].iloc[0],
        )
    return out


# ─────────────────────────────────────────────────────────────────────
# Per-glacier CSD on mass balance
# ─────────────────────────────────────────────────────────────────────

def mass_csd_per_glacier(
    years: np.ndarray,
    smb: np.ndarray,
    window: int = 10,
    detrend_method: str = "poly2",
    split_year: int = 2005,
) -> dict[str, float]:
    """Compute mass-CSD statistics for a single glacier's SMB time series.

    Returns the same fields the area pipeline produces — kendall-τ on
    rolling AR1, p-value, Pettitt change-point year, two-window ΔAR1, etc.
    """
    if not np.isfinite(smb).any():
        return {
            "kendall_tau_ar1": np.nan,
            "kendall_p_ar1": np.nan,
            "delta_ar1": np.nan,
            "n_years": 0,
            "regime_shift_year": np.nan,
            "regime_shift_p": np.nan,
        }
    resid = detrend(smb, method=detrend_method)
    _, ar1_vals = rolling_ar1(resid, window=window)
    tau, p = csd_kendall_tau(ar1_vals)
    two = two_window_resilience(smb, years, split_year=split_year, detrend_method=detrend_method)
    pet = regime_shift_pettitt(smb)
    cp_year = int(years[pet.change_idx]) if pet.change_idx >= 0 else np.nan
    return {
        "kendall_tau_ar1": tau,
        "kendall_p_ar1": p,
        "delta_ar1": two.delta_ar1,
        "delta_var_log": np.log(two.var_late / two.var_early) if (
            np.isfinite(two.var_late) and np.isfinite(two.var_early) and two.var_early > 0
        ) else np.nan,
        "ar1_early": two.ar1_early,
        "ar1_late": two.ar1_late,
        "n_years": int(np.isfinite(smb).sum()),
        "regime_shift_year": cp_year,
        "regime_shift_p": pet.p_value,
    }


def mass_csd_all_glaciers(
    mass_df: pd.DataFrame,
    window: int = 10,
    detrend_method: str = "poly2",
    split_year: int = 2005,
    year_min: int = 1976,
    year_max: int = 2024,
    min_years: int = 30,
) -> pd.DataFrame:
    """Apply ``mass_csd_per_glacier`` to every glacier.  Returns a wide
    one-row-per-glacier DataFrame matching the schema of the existing
    area-CSD per-glacier outputs (so the two can be merged on glac_id).
    """
    series = per_glacier_series(
        mass_df, year_min=year_min, year_max=year_max, min_years=min_years
    )
    rows: list[dict] = []
    for gid, (yrs, smb, region) in series.items():
        stats = mass_csd_per_glacier(
            yrs, smb, window=window, detrend_method=detrend_method, split_year=split_year
        )
        stats["glac_id"] = gid
        stats["glacier_region"] = region
        rows.append(stats)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────
# Empirical-null AR(1) surrogate calibration
# ─────────────────────────────────────────────────────────────────────

def ar1_surrogate(
    n: int,
    phi: float,
    rng: np.random.Generator,
    sigma: float = 1.0,
) -> np.ndarray:
    """Stationary AR(1) draw of length ``n`` with autoregressive coef ``phi``."""
    x = np.empty(n)
    eps = rng.normal(0.0, sigma, size=n)
    # Stationary initial condition
    x[0] = eps[0] / np.sqrt(1.0 - phi**2) if abs(phi) < 1 else eps[0]
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


# ─────────────────────────────────────────────────────────────────────
# Noise-generator helpers (used by WP19 pipeline-floor diagnostic)
# ─────────────────────────────────────────────────────────────────────

def _gen_iid_gaussian(n: int, rng: np.random.Generator) -> np.ndarray:
    """Length-``n`` iid Gaussian draw (mean 0, σ=1)."""
    return rng.normal(0.0, 1.0, size=n)


def _gen_iid_lognormal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Length-``n`` iid lognormal draw, mean-shifted so E[Y] ≈ 0.

    Y = exp(N(0,1)) - exp(0.5).  The mean of exp(N(0,1)) is exp(0.5), so
    subtracting that constant centres the marginal at zero.  The unit-σ
    contract is in *log* space (the underlying normal has σ=1).
    """
    z = rng.normal(0.0, 1.0, size=n)
    return np.exp(z) - np.exp(0.5)


def _gen_ar1(n: int, rng: np.random.Generator, phi: float) -> np.ndarray:
    """Length-``n`` stationary AR(1) draw with Gaussian innovations (σ=1)."""
    return ar1_surrogate(n, phi, rng, sigma=1.0)


def _detrend_extended(series: np.ndarray, kind: str) -> np.ndarray:
    """Detrend a 1-D series under one of {``linear``, ``poly2``, ``poly3``, ``loess``}.

    ``linear`` is an alias for ``poly1``; the rest delegate to the standard
    ``detrend()`` for poly2 and use ``np.polyfit(deg=3)`` for poly3.  LOESS
    uses ``statsmodels.nonparametric.smoothers_lowess.lowess`` with
    ``frac=0.4`` — the residual is ``series - smooth``.
    """
    x = np.asarray(series, dtype=float)
    if kind == "linear":
        return detrend(x, method="poly1")
    if kind == "poly2":
        return detrend(x, method="poly2")
    if kind == "poly3":
        t = np.arange(len(x), dtype=float)
        mask = np.isfinite(x)
        if mask.sum() < 5:
            return np.full_like(x, np.nan)
        coefs = np.polyfit(t[mask], x[mask], 3)
        trend = np.polyval(coefs, t)
        return x - trend
    if kind == "loess":
        from statsmodels.nonparametric.smoothers_lowess import lowess

        t = np.arange(len(x), dtype=float)
        mask = np.isfinite(x)
        if mask.sum() < 5:
            return np.full_like(x, np.nan)
        smooth = lowess(
            x[mask], t[mask], frac=0.4, return_sorted=False, it=0
        )
        out = np.full_like(x, np.nan)
        out[mask] = x[mask] - smooth
        return out
    raise ValueError(f"unknown detrend kind: {kind!r}")


def empirical_null_fp_rate(
    n_years: int = 49,
    phi: float = 0.5,
    n_surrogates: int = 1000,
    window: int = 10,
    detrend_method: str = "poly2",
    alpha: float = 0.05,
    seed: int = 7,
    noise_generator: Optional[Callable[[int, np.random.Generator], np.ndarray]] = None,
    detrend_kind: Optional[str] = None,
    window_length: Optional[int] = None,
) -> float:
    """Fraction of surrogates that emit a positive Kendall-τ on rolling AR1
    at p<``alpha`` — i.e., the empirical-null false-positive rate.

    By default, this reproduces the existing production behaviour
    bit-for-bit: AR(1) noise with the given ``phi``, ``detrend_method``,
    ``window`` — identical to the area-CSD calibration in
    ``tests/test_resilience.py``.

    For the WP19 pipeline-floor diagnostic, three optional knobs let the
    caller swap the noise model, detrending operator, and window length:

    Parameters
    ----------
    noise_generator : callable, optional
        Signature ``(n, rng) -> array``.  When supplied, this overrides the
        default AR(1) surrogate generator — used to sweep across iid
        Gaussian, iid lognormal, and AR(1) of varying φ in one place.
    detrend_kind : str, optional
        One of ``{"linear", "poly2", "poly3", "loess"}``.  Overrides
        ``detrend_method`` when supplied.
    window_length : int, optional
        Overrides ``window`` when supplied.
    """
    rng = np.random.default_rng(seed)
    if window_length is None:
        window_length = window
    pos = 0
    for _ in range(n_surrogates):
        if noise_generator is None:
            x = ar1_surrogate(n_years, phi, rng)
        else:
            x = noise_generator(n_years, rng)
        if detrend_kind is None:
            resid = detrend(x, method=detrend_method)
        else:
            resid = _detrend_extended(x, detrend_kind)
        _, ar1_vals = rolling_ar1(resid, window=window_length)
        tau, p = csd_kendall_tau(ar1_vals)
        if np.isfinite(tau) and tau > 0 and np.isfinite(p) and p < alpha:
            pos += 1
    return pos / n_surrogates
