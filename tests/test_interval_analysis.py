"""Tests for interval_analysis.py — 5-year decomposition of coupling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glacier_toolkit.analyze.interval_analysis import (
    compute_interval_means,
    couple_glacier_by_interval,
    first_difference_regression,
    make_intervals,
    per_interval_cross_glacier_regression,
    stacked_within_glacier_regression,
)


class TestMakeIntervals:
    def test_default_1985_2024_is_8_intervals_of_5(self):
        ivs = make_intervals(1985, 2024, 5)
        assert len(ivs) == 8
        assert ivs[0] == (1985, 1989)
        assert ivs[-1] == (2020, 2024)

    def test_non_divisible_range_clips_last_interval(self):
        ivs = make_intervals(1985, 2023, 5)
        assert ivs[-1] == (2020, 2023)

    def test_ten_year_windows(self):
        ivs = make_intervals(2000, 2029, 10)
        assert ivs == [(2000, 2009), (2010, 2019), (2020, 2029)]

    def test_invalid_interval_raises(self):
        with pytest.raises(ValueError):
            make_intervals(1985, 2024, 0)


class TestComputeIntervalMeans:
    def _make_annual(self, slope=-0.1, intercept=50, start=1985, end=2024, noise=0.0):
        rng = np.random.default_rng(0)
        years = np.arange(start, end + 1)
        vals = intercept + slope * (years - start) + rng.normal(0, noise, size=len(years))
        return pd.DataFrame({"year": years, "area_km2": vals})

    def test_mean_matches_within_window(self):
        df = self._make_annual(slope=0, intercept=42)
        out = compute_interval_means(df, "area_km2")
        assert out["mean_area_km2"].tolist() == pytest.approx([42] * 8, abs=1e-6)
        assert (out["n_years"] == 5).all()

    def test_slope_recovered_within_interval(self):
        df = self._make_annual(slope=-0.1, intercept=50)
        out = compute_interval_means(df, "area_km2")
        assert out["slope_area_km2_per_year"].mean() == pytest.approx(-0.1, abs=1e-6)

    def test_drops_too_short_intervals(self):
        df = self._make_annual(start=1985, end=2021)
        out = compute_interval_means(df, "area_km2", min_years_per_interval=3)
        # 2020-2024 → only 2020, 2021 → dropped
        assert 2020 not in out["interval_start"].values


class TestCouplingByInterval:
    def test_couples_area_and_temp_on_matched_intervals(self):
        years = np.arange(1985, 2025)
        area = pd.DataFrame({"year": years, "area_km2": 100 - 0.5 * (years - 1985)})
        temp = pd.DataFrame({"year": years, "temp_c": 10 + 0.03 * (years - 1985)})
        merged = couple_glacier_by_interval(area, temp)
        assert len(merged) == 8
        # Area should strictly decrease
        assert merged["mean_area_km2"].is_monotonic_decreasing
        # Temp should strictly increase
        assert merged["mean_temp_c"].is_monotonic_increasing


class TestPerIntervalCrossGlacier:
    def test_strengthening_coupling_shows_up_per_interval(self):
        rng = np.random.default_rng(1)
        rows = []
        for g in range(60):
            base_temp = rng.uniform(5, 12)
            base_area = rng.uniform(5, 50)
            for i, istart in enumerate(range(1985, 2025, 5)):
                # Late intervals: stronger coupling
                coupling = -2.0 * (i / 7)
                temp_i = base_temp + 0.05 * i + rng.normal(0, 0.2)
                area_i = base_area + coupling * (temp_i - base_temp) + rng.normal(0, 0.5)
                rows.append(
                    {
                        "glac_id": g,
                        "interval_start": istart,
                        "mean_area_km2": area_i,
                        "mean_temp_c": temp_i,
                    }
                )
        panel = pd.DataFrame(rows)
        result = per_interval_cross_glacier_regression(panel, min_n_per_interval=10)
        # Late interval should have more-negative ρ than early interval
        assert result.iloc[-1]["spearman_r"] < result.iloc[0]["spearman_r"]


class TestWithinGlacierRegression:
    def test_recovers_coupling_coefficient_after_demeaning(self):
        rng = np.random.default_rng(42)
        true_slope = -3.5
        rows = []
        for g in range(80):
            # Each glacier has its own base (size + climate regime)
            base_area = rng.uniform(10, 200)
            base_temp = rng.uniform(-5, 15)
            for istart in range(1985, 2025, 5):
                temp_anom = rng.normal(0, 0.8)
                temp = base_temp + temp_anom
                area = base_area + true_slope * temp_anom + rng.normal(0, 0.5)
                rows.append(
                    {
                        "glac_id": g,
                        "interval_start": istart,
                        "mean_area_km2": area,
                        "mean_temp_c": temp,
                    }
                )
        panel = pd.DataFrame(rows)
        result = stacked_within_glacier_regression(panel)
        assert result["slope_km2_per_c"] == pytest.approx(true_slope, abs=0.3)
        assert result["p_value"] < 1e-20

    def test_handles_missing_data(self):
        panel = pd.DataFrame(
            {
                "glac_id": [1, 2],
                "interval_start": [1985, 1985],
                "mean_area_km2": [10, np.nan],
                "mean_temp_c": [5, 6],
            }
        )
        result = stacked_within_glacier_regression(panel)
        assert result["n_obs"] == 1


class TestFirstDifferenceRegression:
    def test_consistent_with_within_glacier_slope(self):
        rng = np.random.default_rng(7)
        true_slope = -4.0
        rows = []
        for g in range(100):
            base = rng.uniform(20, 100)
            for i, istart in enumerate(range(1985, 2025, 5)):
                # Random-walk temperature with shock
                temp = 8 + 0.05 * i + rng.normal(0, 0.5)
                area = base + true_slope * (temp - 8) + rng.normal(0, 0.3)
                rows.append(
                    {
                        "glac_id": g,
                        "interval_start": istart,
                        "mean_area_km2": area,
                        "mean_temp_c": temp,
                    }
                )
        panel = pd.DataFrame(rows)
        result = first_difference_regression(panel)
        assert result["slope_km2_per_c"] == pytest.approx(true_slope, abs=0.4)
