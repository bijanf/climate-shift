"""
RGI v6 stats loader — the master glacier-metadata table.

The ``rgi62_stats.csv`` file (provided alongside the Hugonnet 2021 data)
carries the mapping that ties our pipeline to the rest of the glaciological
community:

  - RGIId (``RGI60-XX.XXXXX``) — canonical RGI v6 glacier identifier
  - GLIMSId (``G042097E43196N``) — matches our ``glac_id`` from GLIMS/current
  - CenLon, CenLat — glacier centroids
  - TerminusType — "Land-terminating", "Tidewater", "Lake-terminating",
    "Dry calving", "Regenerated", "Shelf-terminating", "Unknown"
  - IsTidewater — boolean convenience flag
  - Zmin, Zmax, Zmed, Slope, Aspect — hypsometric and geometric covariates
  - Area — area in km² at the time of RGI v6 compilation
  - O1Region, O2Region — RGI level-1 and level-2 region codes
  - Surging, Connect, Form — classification flags

This module provides convenience loaders + joins so that our per-region
NDSI results can be enriched with RGI metadata and then cross-validated
against Hugonnet 2021.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..canonical import resolve_rgi_link
from ..config import PROJECT_ROOT

DEFAULT_RGI_STATS_PATH = PROJECT_ROOT / "glacier_data" / "hugonnet" / "rgi62_stats.csv"


# Map RGI TerminusType text to our simplified {'land', 'marine', 'lake'} codes.
# RGI v6 terminology: https://www.glims.org/RGI/rgi60_dl.html
TERMINUS_MAP = {
    "Land-terminating": "land",
    "Land-terminating (dry-land)": "land",
    "Tidewater": "marine",
    "Marine-terminating": "marine",
    "Lake-terminating": "lake",
    "Dry calving": "lake",
    "Regenerated": "land",
    "Shelf-terminating": "marine",
    "Unknown": "land",  # conservative default
}


@lru_cache(maxsize=1)
def load_rgi_stats(path=None):
    """Load the RGI v6.2 stats CSV with sensible dtypes.

    Cached via lru_cache — called many times in a session is free.

    Parameters
    ----------
    path : str or Path, optional
        Defaults to DEFAULT_RGI_STATS_PATH.

    Returns
    -------
    pandas.DataFrame
        216,503 rows with: RGIId, GLIMSId, CenLon, CenLat, TerminusType,
        IsTidewater, Zmin, Zmax, Zmed, Slope, Aspect, Area, O1Region, O2Region,
        Surging, Connect, Form, GlacierType, Status, Linkages, BgnDate,
        EndDate, Lmax, IsNominal, Name.
    """
    if path is None:
        path = DEFAULT_RGI_STATS_PATH
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"RGI stats file not found: {path}\nExpected alongside the Hugonnet 2021 data download."
        )
    return pd.read_csv(path)


def get_terminus_type_map():
    """Return the RGI → simplified terminus type map (copy)."""
    return dict(TERMINUS_MAP)


def simplify_terminus_type(rgi_terminus_type):
    """Map an RGI TerminusType string to 'land' / 'marine' / 'lake'."""
    if pd.isna(rgi_terminus_type):
        return "land"
    return TERMINUS_MAP.get(str(rgi_terminus_type).strip(), "land")


# ──────────────────────────────────────────────────────────────────────────────
# Enrichment: add RGI metadata to our per-glacier results
# ──────────────────────────────────────────────────────────────────────────────


def enrich_with_rgi(our_df, rgi_df=None, glims_col="glac_id"):
    """Join our per-glacier results with RGI v6 metadata.

    Adds the following columns to our DataFrame (in-place safe; returns a copy):

      - rgi_id            — from RGIId
      - rgi_terminus      — from TerminusType (raw)
      - terminus_type     — simplified to 'land'/'marine'/'lake'
      - is_tidewater      — from IsTidewater
      - rgi_area_km2      — from Area
      - elevation_min_m, elevation_max_m, elevation_median_m — from Z{min,max,med}
      - slope_deg         — from Slope
      - aspect_deg        — from Aspect
      - o1_region         — from O1Region
      - lmax_m            — longest flowline length

    Parameters
    ----------
    our_df : pandas.DataFrame
        Must have a GLIMS identifier column (default: ``glac_id``).
    rgi_df : pandas.DataFrame, optional
        Override the auto-loaded RGI stats.
    glims_col : str
        Name of the GLIMS ID column in our_df.

    Returns
    -------
    pandas.DataFrame
        Our dataframe with the added columns. Rows with no RGI match keep
        the original values and get NaN in the new columns.
    """
    if rgi_df is None:
        rgi_df = load_rgi_stats()

    if glims_col not in our_df.columns:
        raise KeyError(f"Column '{glims_col}' not in our_df")

    # Slim down rgi_df to the columns we care about + the join key
    keep = [
        "RGIId",
        "GLIMSId",
        "CenLat",
        "CenLon",
        "TerminusType",
        "IsTidewater",
        "Area",
        "Zmin",
        "Zmax",
        "Zmed",
        "Slope",
        "Aspect",
        "Lmax",
        "O1Region",
    ]
    rgi_slim = rgi_df[[c for c in keep if c in rgi_df.columns]].copy()

    # Canonicalize column names for downstream consumers.
    # The new terminus column is named `terminus_type_rgi` to avoid clobbering
    # any existing `terminus_type` the caller may already have.
    rgi_slim = rgi_slim.rename(
        columns={
            "RGIId": "rgi_id",
            "GLIMSId": "_glims_join_key",
            "TerminusType": "rgi_terminus",
            "IsTidewater": "is_tidewater",
            "Area": "rgi_area_km2",
            "Zmin": "elevation_min_m",
            "Zmax": "elevation_max_m",
            "Zmed": "elevation_median_m",
            "Slope": "slope_deg",
            "Aspect": "aspect_deg",
            "Lmax": "lmax_m",
            "O1Region": "o1_region",
        }
    )
    rgi_slim["terminus_type_rgi"] = rgi_slim["rgi_terminus"].apply(simplify_terminus_type)

    # RGI is 1:many on GLIMSId (109 GLIMS ids fan out globally, 8 inside our
    # glacier set, up to 6 polygons each). Left-merging without collapsing that
    # duplicates our rows, so resolve to one RGI polygon per GLIMS id first
    # (rule R4: largest Area, ties broken lexicographically on RGIId).
    rgi_slim = resolve_rgi_link(
        rgi_slim, glims_col="_glims_join_key", id_col="rgi_id", area_col="rgi_area_km2"
    )

    n_before = len(our_df)
    merged = pd.merge(
        our_df,
        rgi_slim,
        left_on=glims_col,
        right_on="_glims_join_key",
        how="left",
        suffixes=("", "_rgi"),
    ).drop(columns=["_glims_join_key"])
    if len(merged) != n_before:
        raise AssertionError(
            f"RGI decoration changed the row count ({n_before} -> {len(merged)}); "
            "the GLIMS->RGI link is not 1:1."
        )

    if "terminus_type_rgi" in merged.columns:
        if "terminus_type" in merged.columns:
            # Our_df already has a terminus_type. Overwrite only the default "land"
            # placeholder with the RGI-derived value; preserve user overrides
            # (marine/lake) exactly.
            rgi_has_value = merged["terminus_type_rgi"].notna()
            default_placeholder = (merged["terminus_type"] == "land") | merged[
                "terminus_type"
            ].isna()
            to_overwrite = rgi_has_value & default_placeholder
            merged.loc[to_overwrite, "terminus_type"] = merged.loc[
                to_overwrite, "terminus_type_rgi"
            ]
        else:
            # Our_df did not have a terminus_type column — seed it from RGI.
            merged["terminus_type"] = merged["terminus_type_rgi"]

    return merged


def get_rgi_summary(rgi_df=None):
    """Return a summary of RGI v6 by region and terminus type.

    Useful for writing the Methods section of the paper — tells you how
    many glaciers of each type exist globally and per region.
    """
    if rgi_df is None:
        rgi_df = load_rgi_stats()

    rgi = rgi_df.copy()
    rgi["terminus_type"] = rgi["TerminusType"].apply(simplify_terminus_type)

    summary = rgi.groupby(["O1Region", "terminus_type"]).size().unstack(fill_value=0).reset_index()
    return summary
