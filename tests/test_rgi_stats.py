"""Tests for acquire.rgi_stats — RGI v6 loader + GLIMS/RGI join + terminus simplification."""

from __future__ import annotations

import pandas as pd

from glacier_toolkit.acquire.rgi_stats import (
    TERMINUS_MAP,
    enrich_with_rgi,
    simplify_terminus_type,
)


class TestSimplifyTerminusType:
    def test_land_terminating(self):
        assert simplify_terminus_type("Land-terminating") == "land"

    def test_tidewater(self):
        assert simplify_terminus_type("Tidewater") == "marine"
        assert simplify_terminus_type("Marine-terminating") == "marine"

    def test_lake_terminating(self):
        assert simplify_terminus_type("Lake-terminating") == "lake"

    def test_shelf_terminating(self):
        assert simplify_terminus_type("Shelf-terminating") == "marine"

    def test_unknown_defaults_to_land(self):
        # Conservative default: unknown glaciers classified as land
        assert simplify_terminus_type("Unknown") == "land"
        assert simplify_terminus_type("Something weird") == "land"

    def test_nan_defaults_to_land(self):
        import numpy as np

        assert simplify_terminus_type(np.nan) == "land"


class TestTerminusMap:
    def test_all_values_are_valid_categories(self):
        valid = {"land", "marine", "lake"}
        for _raw, simplified in TERMINUS_MAP.items():
            assert simplified in valid


class TestEnrichWithRGI:
    def _fake_rgi(self):
        return pd.DataFrame(
            [
                {
                    "RGIId": "RGI60-11.01",
                    "GLIMSId": "G008032E46504N",
                    "CenLat": 46.49,
                    "CenLon": 8.02,
                    "TerminusType": "Land-terminating",
                    "IsTidewater": False,
                    "Area": 105.6,
                    "Zmin": 1560,
                    "Zmax": 4158,
                    "Zmed": 2950,
                    "Slope": 15.0,
                    "Aspect": 180.0,
                    "Lmax": 22000,
                    "O1Region": 11,
                },
                {
                    "RGIId": "RGI60-01.12345",
                    "GLIMSId": "G213000E60000N",
                    "CenLat": 60.0,
                    "CenLon": -147.0,
                    "TerminusType": "Tidewater",
                    "IsTidewater": True,
                    "Area": 800.0,
                    "Zmin": 0,
                    "Zmax": 3000,
                    "Zmed": 1200,
                    "Slope": 8.0,
                    "Aspect": 90.0,
                    "Lmax": 50000,
                    "O1Region": 1,
                },
            ]
        )

    def test_basic_enrich(self):
        our = pd.DataFrame(
            {
                "glac_id": ["G008032E46504N", "G213000E60000N", "GZZZZUNKNOWN"],
                "retreat_rate_km2_per_year": [-0.8, -30.5, -0.1],
            }
        )
        enriched = enrich_with_rgi(our, rgi_df=self._fake_rgi())
        assert len(enriched) == 3
        # The two matched rows should have rgi_id populated
        assert enriched["rgi_id"].notna().sum() == 2
        # Unmatched row should still be present
        assert enriched.iloc[2]["rgi_id"] is None or pd.isna(enriched.iloc[2]["rgi_id"])

    def test_terminus_type_propagates(self):
        our = pd.DataFrame(
            {
                "glac_id": ["G008032E46504N", "G213000E60000N"],
                "retreat_rate_km2_per_year": [-0.8, -30.5],
            }
        )
        enriched = enrich_with_rgi(our, rgi_df=self._fake_rgi())
        # Alps Aletsch should be land; Alaska calving one should be marine
        alps = enriched[enriched["glac_id"] == "G008032E46504N"].iloc[0]
        alaska = enriched[enriched["glac_id"] == "G213000E60000N"].iloc[0]
        assert alps["terminus_type"] == "land"
        assert alaska["terminus_type"] == "marine"

    def test_preserves_user_overrides(self):
        """If our dataframe has a non-default terminus_type, don't clobber."""
        our = pd.DataFrame(
            {
                "glac_id": ["G008032E46504N"],
                "retreat_rate_km2_per_year": [-0.8],
                "terminus_type": ["marine"],  # user override (e.g. for a dataset with extra info)
            }
        )
        enriched = enrich_with_rgi(our, rgi_df=self._fake_rgi())
        # Our non-default override is preserved
        assert enriched.iloc[0]["terminus_type"] == "marine"

    def test_replaces_default_land(self):
        """If our terminus_type is the default 'land', let RGI override."""
        our = pd.DataFrame(
            {
                "glac_id": ["G213000E60000N"],
                "retreat_rate_km2_per_year": [-30.5],
                "terminus_type": ["land"],  # placeholder default
            }
        )
        enriched = enrich_with_rgi(our, rgi_df=self._fake_rgi())
        # RGI says this glacier is actually Tidewater → marine
        assert enriched.iloc[0]["terminus_type"] == "marine"

    def test_adds_elevation_columns(self):
        our = pd.DataFrame({"glac_id": ["G008032E46504N"]})
        enriched = enrich_with_rgi(our, rgi_df=self._fake_rgi())
        for col in (
            "rgi_id",
            "rgi_area_km2",
            "elevation_min_m",
            "elevation_max_m",
            "elevation_median_m",
            "slope_deg",
            "aspect_deg",
            "lmax_m",
            "o1_region",
        ):
            assert col in enriched.columns
