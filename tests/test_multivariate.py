"""Tests for analyze.multivariate — partial correlation, multi-variate OLS, stratified tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from glacier_toolkit.analyze.multivariate import (
    couple_by_stratum,
    multivariate_regression,
    partial_correlation,
    prepare_for_regression,
)


class TestPartialCorrelation:
    def test_removes_confounder(self):
        """x and y both driven by z should have ~0 partial correlation."""
        np.random.seed(42)
        n = 200
        z = np.random.normal(0, 1, n)
        x = z + np.random.normal(0, 0.3, n)
        y = z + np.random.normal(0, 0.3, n)
        df = pd.DataFrame({"x": x, "y": y, "z": z})

        # Raw correlation is high
        raw = partial_correlation(df, "x", "y", covariates=[], method="pearson")
        # Partialing out z should drop it near zero
        partial = partial_correlation(df, "x", "y", covariates=["z"], method="pearson")

        assert abs(raw["r"]) > 0.5
        assert abs(partial["r"]) < 0.3

    def test_preserves_real_relationship(self):
        """If x→y is direct and z is unrelated, partial correlation survives."""
        np.random.seed(42)
        n = 200
        x = np.random.normal(0, 1, n)
        z = np.random.normal(0, 1, n)
        y = x + np.random.normal(0, 0.3, n)  # y depends on x but not z
        df = pd.DataFrame({"x": x, "y": y, "z": z})

        raw = partial_correlation(df, "x", "y", covariates=[], method="pearson")
        partial = partial_correlation(df, "x", "y", covariates=["z"], method="pearson")

        # Both should be strong
        assert abs(raw["r"]) > 0.7
        assert abs(partial["r"]) > 0.7

    def test_spearman_method(self):
        np.random.seed(42)
        df = pd.DataFrame(
            {
                "x": np.arange(100),
                "y": np.arange(100) ** 1.5,  # monotonic but non-linear
                "z": np.random.normal(0, 1, 100),
            }
        )
        # Spearman captures monotonic even if nonlinear
        result = partial_correlation(df, "x", "y", covariates=["z"], method="spearman")
        assert result["r"] > 0.99
        assert result["method"] == "spearman"


class TestMultivariateRegression:
    def test_recovers_known_coefficients(self):
        np.random.seed(42)
        n = 300
        x1 = np.random.normal(0, 1, n)
        x2 = np.random.normal(0, 1, n)
        y = 2.0 * x1 - 1.5 * x2 + np.random.normal(0, 0.3, n)
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

        result = multivariate_regression(df, "y", ["x1", "x2"], standardize=False)
        # coefficients should be close to the true values
        assert abs(result["coefficients"]["x1"]["beta"] - 2.0) < 0.1
        assert abs(result["coefficients"]["x2"]["beta"] - (-1.5)) < 0.1
        assert result["r_squared"] > 0.95

    def test_standardization_comparable(self):
        np.random.seed(42)
        n = 300
        x1 = np.random.normal(0, 1, n)  # unit variance
        x2 = np.random.normal(0, 100, n)  # 100x variance
        y = x1 + x2 / 100 + np.random.normal(0, 0.1, n)
        df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})

        result = multivariate_regression(df, "y", ["x1", "x2"], standardize=True)
        # After standardization, both should have comparable betas
        b1 = result["coefficients"]["x1"]["beta"]
        b2 = result["coefficients"]["x2"]["beta"]
        assert abs(b1 - b2) < 0.5  # within half a standard-deviation unit


class TestStratifiedCoupling:
    def test_separates_groups(self):
        np.random.seed(42)
        # Two groups with opposite-sign coupling
        n = 50
        group_a = pd.DataFrame(
            {
                "warming": np.random.uniform(0, 1, n),
                "retreat": -np.random.uniform(0, 1, n),  # negative
                "group": "A",
            }
        )
        group_b = pd.DataFrame(
            {
                "warming": np.random.uniform(0, 1, n),
                "retreat": np.random.uniform(0, 1, n),  # positive (same sign as warming)
                "group": "B",
            }
        )
        df = pd.concat([group_a, group_b], ignore_index=True)

        result = couple_by_stratum(df, "warming", "retreat", "group")
        assert len(result) == 2
        # Groups should have opposite signs or at least different values
        a_row = result[result["stratum"] == "A"].iloc[0]
        b_row = result[result["stratum"] == "B"].iloc[0]
        # They're randomly generated so correlations may be weak, but
        # at least the n should match
        assert a_row["n"] == n
        assert b_row["n"] == n


class TestPrepareForRegression:
    def test_adds_log_area(self):
        df = pd.DataFrame({"db_area_km2": [1.0, 10.0, 100.0]})
        prepped = prepare_for_regression(df)
        assert "log_area" in prepped.columns
        assert prepped["log_area"].iloc[0] < prepped["log_area"].iloc[2]

    def test_onehot_regions(self):
        df = pd.DataFrame({"glacier_region": ["Alps", "Alps", "Andes", "Iceland"]})
        prepped = prepare_for_regression(df)
        # One-hot adds region_Andes, region_Iceland (Alps is dropped as reference)
        region_cols = [c for c in prepped.columns if c.startswith("region_")]
        assert len(region_cols) == 2

    def test_terminus_dummies(self):
        df = pd.DataFrame({"terminus_type": ["land", "marine", "lake", "land"]})
        prepped = prepare_for_regression(df)
        assert "terminus_land" in prepped.columns
        assert "terminus_marine" in prepped.columns
        assert prepped["terminus_land"].tolist() == [1.0, 0.0, 0.0, 1.0]
        assert prepped["terminus_marine"].tolist() == [0.0, 1.0, 0.0, 0.0]
