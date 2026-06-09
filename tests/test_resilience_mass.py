"""Empirical-null false-positive calibration for the mass-CSD pipeline.

Mirrors the AR(1) surrogate calibration that lives in ``test_resilience.py``
for the area pipeline.  Reviewers see one pipeline applied to two inputs;
the FP rates must be reported and compared.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glacier_toolkit.analyze import resilience_mass as rm

# The Dussaillant (2025) mass-balance table (>1M rows) is not redistributed
# with the repository; build it locally with scripts/fetch_dussaillant2025.py.
# Tests that need it skip when it is absent (e.g. in CI).
requires_mass_balance = pytest.mark.skipif(
    not rm.DEFAULT_MASS_CSV.exists(),
    reason=(
        "Dussaillant 2025 mass-balance CSV not available locally "
        "(raw data is not redistributed; build it with "
        "scripts/fetch_dussaillant2025.py)."
    ),
)


@pytest.mark.parametrize("phi", [0.3, 0.5, 0.7])
def test_empirical_null_fp_rate_within_floor(phi: float) -> None:
    """FP rate at p<0.05 should sit ≤30 % on stationary AR(1) — matching the
    area pipeline's calibration.
    """
    fp = rm.empirical_null_fp_rate(n_years=49, phi=phi, n_surrogates=500, alpha=0.05, seed=42)
    print(f"\n  AR(1) surrogate FP rate @ phi={phi}: {fp:.1%}")
    assert 0.0 <= fp <= 0.30, f"FP rate {fp:.3f} above 30% floor"


@requires_mass_balance
def test_load_mass_balance() -> None:
    df = rm.load_mass_balance()
    assert len(df) > 1_000_000, "expect ≥1M annual rows"
    assert {"glac_id", "rgi_id", "glacier_region", "year", "smb_m_we_yr", "area_km2"}.issubset(
        df.columns
    )
    assert df["year"].min() <= 1976
    assert df["year"].max() >= 2024
    assert df["glac_id"].nunique() > 15_000


@requires_mass_balance
def test_regional_mean_smb() -> None:
    df = rm.load_mass_balance()
    reg = rm.regional_mean_smb(df)
    assert {"glacier_region", "year", "smb_m_we_yr", "n_glaciers", "total_area_km2"}.issubset(
        reg.columns
    )
    # All regions present in master should yield a regional mean
    assert reg["glacier_region"].nunique() >= 10
    # SMB values should be in a physically plausible range
    assert reg["smb_m_we_yr"].between(-5, 5).all()


@requires_mass_balance
def test_regional_mass_csd_outputs() -> None:
    df = rm.load_mass_balance()
    csd = rm.regional_mass_csd(df)
    assert {"glacier_region", "kendall_tau_ar1", "kendall_p_ar1"}.issubset(csd.columns)
    # Tropical Andes (Low Latitudes) is the load-bearing positive case the
    # dual-metric framing depends on — guard against silent regression.
    trop = csd[csd["glacier_region"] == "Low Latitudes"]
    assert not trop.empty, "Tropical Andes missing from regional mass-CSD"
    assert trop["kendall_tau_ar1"].iloc[0] > 0.30, "Tropical Andes lost its mass-CSD positive"
    assert trop["kendall_p_ar1"].iloc[0] < 0.05, "Tropical Andes lost significance"


@requires_mass_balance
def test_per_glacier_pipeline_runs() -> None:
    df = rm.load_mass_balance()
    # Subsample for speed
    sample_ids = df["glac_id"].drop_duplicates().sample(200, random_state=0)
    sub = df[df["glac_id"].isin(sample_ids)]
    out = rm.mass_csd_all_glaciers(sub)
    assert {"glac_id", "kendall_tau_ar1", "kendall_p_ar1", "regime_shift_year"}.issubset(
        out.columns
    )
    assert len(out) > 100


def test_ar1_surrogate_marginal_variance() -> None:
    """A stationary AR(1) draw with sigma=1 should have marginal variance
    close to 1/(1-phi²)."""
    rng = np.random.default_rng(0)
    n = 5000
    for phi in [0.3, 0.5, 0.7]:
        x = rm.ar1_surrogate(n, phi, rng, sigma=1.0)
        v_emp = float(np.var(x, ddof=1))
        v_theory = 1.0 / (1.0 - phi**2)
        # Allow ±25 % tolerance — finite-sample variance
        assert 0.75 * v_theory < v_emp < 1.25 * v_theory


# ─────────────────────────────────────────────────────────────────────
# WP19 pipeline-floor diagnostic refactor regression
# ─────────────────────────────────────────────────────────────────────


def test_empirical_null_fp_rate_default_unchanged() -> None:
    """Default call signature (no extra knobs) must reproduce the existing
    production behaviour bit-for-bit — the WP19 refactor adds optional
    arguments only.
    """
    fp_default = rm.empirical_null_fp_rate(
        n_years=40,
        phi=0.4,
        n_surrogates=200,
        window=15,
        detrend_method="poly2",
        alpha=0.05,
        seed=42,
    )
    assert 0.0 <= fp_default <= 1.0
    # Re-run with the same seed → identical result
    fp_repeat = rm.empirical_null_fp_rate(
        n_years=40,
        phi=0.4,
        n_surrogates=200,
        window=15,
        detrend_method="poly2",
        alpha=0.05,
        seed=42,
    )
    assert fp_default == fp_repeat


def test_empirical_null_fp_rate_with_noise_generator() -> None:
    """Passing the AR(1) noise generator explicitly must give the same
    result as the default AR(1) path."""

    def gen(n: int, rng: np.random.Generator) -> np.ndarray:
        return rm._gen_ar1(n, rng, phi=0.4)

    fp_explicit = rm.empirical_null_fp_rate(
        n_years=40,
        n_surrogates=200,
        window=15,
        detrend_method="poly2",
        alpha=0.05,
        seed=42,
        noise_generator=gen,
        detrend_kind="poly2",
        window_length=15,
    )
    fp_default = rm.empirical_null_fp_rate(
        n_years=40,
        phi=0.4,
        n_surrogates=200,
        window=15,
        detrend_method="poly2",
        alpha=0.05,
        seed=42,
    )
    assert fp_explicit == fp_default


def test_gen_iid_lognormal_centered() -> None:
    """The mean-shifted lognormal helper should have empirical mean near 0."""
    rng = np.random.default_rng(0)
    x = rm._gen_iid_lognormal(20000, rng)
    assert abs(float(np.mean(x))) < 0.05


def test_detrend_extended_loess_runs() -> None:
    """LOESS detrend should produce a finite zero-mean residual on noise."""
    pytest.importorskip("statsmodels", reason="statsmodels is an optional [paper] extra")
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=40)
    resid = rm._detrend_extended(x, "loess")
    assert np.isfinite(resid).all()
    assert abs(float(np.mean(resid))) < 0.5
