"""Tests for multi-pathway decomposition of the T → retreat relationship."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glacier_toolkit.analyze.indirect_pathways import (
    bivariate_regression,
    mediation_decomposition,
    partial_spearman_with_controls,
    per_region_multipathway,
)


class TestBivariateRegression:
    def test_recovers_known_coefficients_standardized(self):
        rng = np.random.default_rng(0)
        n = 500
        x1 = rng.normal(0, 1, n)
        x2 = rng.normal(0, 1, n)
        # True: y = -2·x1 + 1·x2 + noise
        y = -2.0 * x1 + 1.0 * x2 + rng.normal(0, 0.2, n)
        df = pd.DataFrame(
            {
                "retreat_rate_km2_per_year": y,
                "warming_rate_c_per_decade": x1,
                "precip_trend_mm_per_decade": x2,
            }
        )
        res = bivariate_regression(df, standardize=True)
        # Standardised betas depend on variance ratio; since inputs are
        # already unit variance, betas should be close to ±2 and +1 scaled
        # to standardised y variance. Check signs and relative magnitudes.
        b1 = res["warming_rate_c_per_decade"]["beta"]
        b2 = res["precip_trend_mm_per_decade"]["beta"]
        assert b1 < 0  # T coefficient is negative
        assert b2 > 0  # P coefficient is positive
        assert abs(b1) > abs(b2)  # T effect stronger than P effect
        assert res["r_squared"] > 0.9  # high explanatory power

    def test_handles_insufficient_data(self):
        df = pd.DataFrame(
            {
                "retreat_rate_km2_per_year": [1, 2, 3],
                "warming_rate_c_per_decade": [1, 2, 3],
                "precip_trend_mm_per_decade": [1, 2, 3],
            }
        )
        res = bivariate_regression(df)
        assert "error" in res


class TestPartialSpearmanWithControls:
    def test_removes_spurious_correlation_from_confounder(self):
        """If x and y both correlate with a confounder z, controlling for z
        should reduce the ρ(x,y) toward zero."""
        rng = np.random.default_rng(1)
        n = 400
        z = rng.normal(0, 1, n)
        x = 0.9 * z + rng.normal(0, 0.3, n)  # x driven mostly by z
        y = 0.9 * z + rng.normal(0, 0.3, n)  # y driven mostly by z
        df = pd.DataFrame({"x": x, "y": y, "z": z})

        controlled = partial_spearman_with_controls(df, "x", "y", controls=["z"])
        # With z controlled for, spurious correlation should collapse toward 0
        # Passing no controls: fall back. Handle empty controls branch.
        # (The function expects at least one control — test with dummy.)
        assert abs(controlled["r"]) < 0.2

    def test_insufficient_data_safe(self):
        df = pd.DataFrame({"x": [1, 2], "y": [1, 2], "z": [1, 2]})
        res = partial_spearman_with_controls(df, "x", "y", controls=["z"])
        assert np.isnan(res["r"])


class TestMediationDecomposition:
    def test_full_mediation_recovered(self):
        """Construct x → m → y with no direct effect. Direct should be ~0;
        proportion mediated should be ~1."""
        rng = np.random.default_rng(2)
        n = 800
        x = rng.normal(0, 1, n)
        m = 2.0 * x + rng.normal(0, 0.3, n)  # m depends on x
        y = 1.5 * m + rng.normal(0, 0.3, n)  # y depends on m only
        df = pd.DataFrame(
            {
                "warming_rate_c_per_decade": x,
                "precip_trend_mm_per_decade": m,
                "retreat_rate_km2_per_year": y,
            }
        )
        res = mediation_decomposition(df)
        # Direct effect of x on y should be close to zero
        assert abs(res["direct_effect"]) < 0.2
        # Indirect effect = c1·a2 = 2·1.5 = 3
        assert res["indirect_effect"] == pytest.approx(3.0, abs=0.3)
        # Sobel should be significant
        assert res["sobel_p"] < 0.001
        # Proportion mediated ~1
        assert res["proportion_mediated"] == pytest.approx(1.0, abs=0.15)

    def test_no_mediation_when_m_independent(self):
        rng = np.random.default_rng(3)
        n = 500
        x = rng.normal(0, 1, n)
        m = rng.normal(0, 1, n)  # m independent of x
        y = -2.0 * x + rng.normal(0, 0.3, n)
        df = pd.DataFrame(
            {
                "warming_rate_c_per_decade": x,
                "precip_trend_mm_per_decade": m,
                "retreat_rate_km2_per_year": y,
            }
        )
        res = mediation_decomposition(df)
        # Indirect effect should be near zero
        assert abs(res["indirect_effect"]) < 0.2
        # Direct effect should match total
        assert res["direct_effect"] == pytest.approx(res["total_effect"], rel=0.1)


class TestPerRegionMultipathway:
    def _synth(self):
        rng = np.random.default_rng(4)
        rows = []
        for region, sign in [("A", -1.0), ("B", +1.0)]:
            for _ in range(80):
                T = rng.normal(0.3, 0.1)
                P = rng.normal(0, 10)
                retreat = sign * T + 0.02 * P + rng.normal(0, 0.1)
                rows.append(
                    {
                        "glacier_region": region,
                        "retreat_rate_km2_per_year": retreat,
                        "warming_rate_c_per_decade": T,
                        "precip_trend_mm_per_decade": P,
                    }
                )
        return pd.DataFrame(rows)

    def test_sign_flip_recovered(self):
        df = self._synth()
        table = per_region_multipathway(df, min_n=20)
        assert set(table["region"]) == {"A", "B"}
        sign_A = table[table["region"] == "A"]["biv_std_beta_T"].iloc[0]
        sign_B = table[table["region"] == "B"]["biv_std_beta_T"].iloc[0]
        assert sign_A < 0 and sign_B > 0
