"""Tests for validate.hugonnet_validation — RGI matching, centroid matching, statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glacier_toolkit.validate.hugonnet_validation import (
    _find_rgi_column,
    _normalize_rgi_id,
    match_glaciers_by_centroid,
    match_glaciers_by_rgi,
    validate_retreat_vs_mass_balance,
)


class TestNormalizeRGI:
    def test_canonical_passthrough(self):
        assert _normalize_rgi_id("RGI60-11.01450") == "RGI60-11.01450"

    def test_nan_returns_none(self):
        assert _normalize_rgi_id(np.nan) is None

    def test_empty_returns_none(self):
        assert _normalize_rgi_id("") is None

    def test_strips_whitespace(self):
        assert _normalize_rgi_id("  RGI60-11.01450  ") == "RGI60-11.01450"


class TestFindRGIColumn:
    def test_finds_rgi_id(self):
        df = pd.DataFrame({"rgi_id": ["RGI60-11.01"], "other": [1]})
        assert _find_rgi_column(df) == "rgi_id"

    def test_finds_rgiid(self):
        df = pd.DataFrame({"rgiid": ["RGI60-11.01"]})
        assert _find_rgi_column(df) == "rgiid"

    def test_returns_none_if_missing(self):
        df = pd.DataFrame({"foo": [1], "bar": [2]})
        assert _find_rgi_column(df) is None


class TestMatchByRGI:
    def test_basic_match(self):
        ours = pd.DataFrame(
            {
                "rgi_id": ["RGI60-11.01", "RGI60-11.02", "RGI60-11.03"],
                "retreat_rate_km2_per_year": [-0.5, -0.3, -0.1],
                "lat": [46.4, 46.5, 46.6],
                "lon": [8.0, 8.1, 8.2],
            }
        )
        hugo = pd.DataFrame(
            {
                "rgiid": ["RGI60-11.01", "RGI60-11.02", "RGI60-99.99"],
                "dmdtda": [-0.8, -0.5, -0.1],
            }
        )
        merged = match_glaciers_by_rgi(ours, hugo)
        assert len(merged) == 2  # only the two matching IDs

    def test_empty_when_no_rgi(self):
        ours = pd.DataFrame({"foo": [1, 2]})
        hugo = pd.DataFrame({"rgiid": ["RGI60-11.01"]})
        merged = match_glaciers_by_rgi(ours, hugo)
        assert merged.empty


class TestMatchByCentroid:
    def test_basic_spatial_match(self):
        ours = pd.DataFrame(
            {
                "glac_id": ["A", "B"],
                "lat": [46.5, 46.5],
                "lon": [8.0, 8.0],
                "retreat_rate_km2_per_year": [-0.5, -0.5],
            }
        )
        hugo = pd.DataFrame(
            {
                "rgiid": ["RGI60-11.01"],
                "lat": [46.51],
                "lon": [8.01],
                "dmdtda": [-0.8],
            }
        )
        merged = match_glaciers_by_centroid(ours, hugo, tolerance_km=5.0)
        assert len(merged) == 2  # both our glaciers match the one hugonnet entry

    def test_respects_tolerance(self):
        ours = pd.DataFrame(
            {
                "glac_id": ["A"],
                "lat": [0.0],
                "lon": [0.0],
            }
        )
        hugo = pd.DataFrame(
            {
                "rgiid": ["X"],
                "lat": [10.0],  # ~1110 km away
                "lon": [0.0],
            }
        )
        merged = match_glaciers_by_centroid(ours, hugo, tolerance_km=5.0)
        assert merged.empty


class TestValidateRetreatVsMassBalance:
    def test_positive_correlation_detected(self):
        # Synthetic: retreat and dmdtda both negative and correlated
        np.random.seed(42)
        n = 100
        retreat = np.random.normal(-0.5, 0.2, n)
        dmdtda = retreat * 1.5 + np.random.normal(0, 0.05, n)  # linear w/ noise
        df = pd.DataFrame(
            {
                "retreat_rate_km2_per_year": retreat,
                "dmdtda": dmdtda,
            }
        )
        result = validate_retreat_vs_mass_balance(df, n_boot=200)
        assert result["n_matched"] == n
        assert result["pearson_r"] > 0.7
        assert result["spearman_r"] > 0.7
        assert result["pearson_p"] < 0.001

    def test_too_few_rows(self):
        df = pd.DataFrame(
            {
                "retreat_rate_km2_per_year": [-0.1, -0.2],
                "dmdtda": [-0.1, -0.2],
            }
        )
        result = validate_retreat_vs_mass_balance(df)
        assert result["n_matched"] == 2
        assert "error" in result

    def test_bootstrap_ci_brackets_estimate(self):
        np.random.seed(42)
        n = 50
        retreat = np.random.normal(-0.5, 0.2, n)
        dmdtda = retreat * 1.5 + np.random.normal(0, 0.3, n)
        df = pd.DataFrame(
            {
                "retreat_rate_km2_per_year": retreat,
                "dmdtda": dmdtda,
            }
        )
        result = validate_retreat_vs_mass_balance(df, n_boot=500)
        assert result["bootstrap_ci_lower"] < result["pearson_r"]
        assert result["pearson_r"] < result["bootstrap_ci_upper"]
