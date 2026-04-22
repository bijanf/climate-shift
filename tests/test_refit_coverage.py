"""Tests for the coverage-filter refit pipeline."""

from __future__ import annotations

import pandas as pd
import pytest

from glacier_toolkit.pipelines.refit_with_coverage_filter import refit_region


@pytest.fixture
def synthetic_areas_results(tmp_path):
    """Two glaciers: one clean, one with cloud-zero years that should bias the slope."""
    # Clean glacier: smoothly retreating from 10 -> 8 km² over 1985-2024
    years = list(range(1985, 2025))
    clean_areas = [10.0 - 0.05 * (y - 1985) for y in years]
    rows_clean = [
        {"glac_id": "CLEAN", "year": y, "ice_area_km2": a, "db_area": 10.0}
        for y, a in zip(years, clean_areas, strict=False)
    ]
    # Bad glacier: same db_area, but first 10 years are cloud-zero, then linearly retreating
    bad_areas = [0.0] * 10 + [10.0 - 0.05 * (y - 1995) for y in years[10:]]
    rows_bad = [
        {"glac_id": "BAD", "year": y, "ice_area_km2": a, "db_area": 10.0}
        for y, a in zip(years, bad_areas, strict=False)
    ]
    areas = pd.DataFrame(rows_clean + rows_bad)

    # Synthetic results CSV with raw (uncleaned) slopes
    results = pd.DataFrame(
        [
            {
                "glac_id": "CLEAN",
                "retreat_rate_km2_per_year": -0.05,
                "warming_rate_c_per_decade": 0.3,
                "db_area_km2": 10.0,
            },
            {
                "glac_id": "BAD",
                # Raw slope on the [0]*10 + linearly-retreating series is positive
                # because the early zeros pull the regression up
                "retreat_rate_km2_per_year": +0.20,
                "warming_rate_c_per_decade": 0.3,
                "db_area_km2": 10.0,
            },
        ]
    )

    areas_path = tmp_path / "global_areas_region_99.csv"
    results_path = tmp_path / "global_results_region_99.csv"
    areas.to_csv(areas_path, index=False)
    results.to_csv(results_path, index=False)
    return areas_path, results_path


def test_clean_glacier_slope_preserved(synthetic_areas_results):
    """A glacier with no cloud-contamination keeps its original slope."""
    areas_path, results_path = synthetic_areas_results
    out = refit_region(areas_path, results_path, threshold_frac=0.30, min_years=10)
    clean = out[out["glac_id"] == "CLEAN"].iloc[0]
    assert clean["retreat_rate_km2_per_year"] == pytest.approx(-0.05, abs=1e-6)
    assert clean["retreat_rate_km2_per_year_raw"] == pytest.approx(-0.05, abs=1e-6)


def test_cloud_contaminated_glacier_slope_corrected(synthetic_areas_results):
    """A glacier with first-10-years zeros has its slope refit using only valid years."""
    areas_path, results_path = synthetic_areas_results
    out = refit_region(areas_path, results_path, threshold_frac=0.30, min_years=10)
    bad = out[out["glac_id"] == "BAD"].iloc[0]
    # Cleaned slope should be the true slope of the post-1995 segment (-0.05),
    # NOT the bias-inflated +0.20 in the raw column.
    assert bad["retreat_rate_km2_per_year"] == pytest.approx(-0.05, abs=1e-6)
    assert bad["retreat_rate_km2_per_year_raw"] == pytest.approx(0.20, abs=1e-6)


def test_glacier_with_too_few_valid_years_dropped(tmp_path):
    """A glacier with <min_years valid observations is dropped from the output."""
    years = list(range(1985, 2025))
    # Only 5 valid years, rest are zero
    areas_vals = [0.0] * 35 + [10.0, 9.0, 8.0, 7.0, 6.0]
    areas = pd.DataFrame(
        [
            {"glac_id": "SHORT", "year": y, "ice_area_km2": a, "db_area": 10.0}
            for y, a in zip(years, areas_vals, strict=False)
        ]
    )
    results = pd.DataFrame(
        [
            {
                "glac_id": "SHORT",
                "retreat_rate_km2_per_year": +0.30,
                "warming_rate_c_per_decade": 0.3,
                "db_area_km2": 10.0,
            }
        ]
    )
    areas_path = tmp_path / "global_areas_region_99.csv"
    results_path = tmp_path / "global_results_region_99.csv"
    areas.to_csv(areas_path, index=False)
    results.to_csv(results_path, index=False)
    out = refit_region(areas_path, results_path, threshold_frac=0.30, min_years=10)
    assert len(out) == 0  # SHORT dropped because only 5 valid years (need 10)


def test_threshold_fraction_controls_strictness(synthetic_areas_results):
    """A more permissive threshold keeps more years; verify on the BAD glacier."""
    areas_path, results_path = synthetic_areas_results
    # With threshold 0.0, all 40 years are kept including the cloud-zeros
    permissive = refit_region(
        areas_path, results_path, threshold_frac=0.0, min_years=10
    )
    bad_permissive = permissive[permissive["glac_id"] == "BAD"].iloc[0]
    # With zeros included, the slope rebounds toward positive
    assert bad_permissive["retreat_rate_km2_per_year"] > 0
