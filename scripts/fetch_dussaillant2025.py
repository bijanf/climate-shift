"""Align Dussaillant et al. 2025 per-glacier annual mass balance (1976-2024)
to our existing master Z-fold table.

The Dussaillant archive ships one wide-format CSV per RGI region (20 region
codes; columns are years).  We pivot to long format, restrict to the RGI
v6 IDs present in our master, and write a single consolidated long CSV.

For our ~20k master glaciers, about 64 % carry an explicit ``rgi_id`` column
from the global-results raw tables; the remaining 36 % are matched to
Dussaillant by nearest-neighbour on (lat, lon) within a 0.05 deg (~5 km)
tolerance to recover small-region populations like Svalbard / Caucasus that
were ingested without an RGI cross-reference.

Output: ``glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv``
Columns: glac_id, rgi_id, glacier_region, year, smb_m_we_yr.
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd
from scipy.spatial import cKDTree

from glacier_toolkit.canonical import assert_unique, deduplicate

ROOT = Path("/home/bijanf/Documents/climate_shift")
DUSS_DIR = (
    ROOT
    / "glacier_data/dussaillant2025/Dussaillant_etal_2025_datasets/individual_glacier_annual_mass_change_time_series_fog-2025-01"
)
MASTER = ROOT / "glacier_outputs/paper/glacier_zfold_master.csv"
RAW_GLOB = ROOT / "glacier_outputs/paper/global_results_region_*_raw.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv"
COORD_TOL_DEG = 0.05  # ~5 km at mid-lats

# RGI v6 first-order region -> Dussaillant 3-letter code(s).  Some RGI regions
# are split in Dussaillant (e.g. 17 -> SA1/SA2 wet/dry sub-Andes).
REGION_MAP: dict[int, list[str]] = {
    1: ["ALA"],
    3: ["ACN"],
    4: ["ACS"],
    5: ["GRL"],
    6: ["ISL"],
    7: ["SJM"],
    8: ["SCA"],
    11: ["CEU"],
    12: ["CAU"],
    13: ["ASC"],
    14: ["ASW"],
    15: ["ASE"],
    16: ["TRP"],
    17: ["SA1", "SA2"],
    18: ["NZL"],
}


def load_master_with_coords() -> pd.DataFrame:
    """Master glaciers joined with lat/lon and rgi_id (where present)."""
    master = pd.read_csv(MASTER, usecols=["glac_id", "glacier_region"])
    raws = pd.concat(
        [
            pd.read_csv(f, usecols=["glac_id", "rgi_id", "region_id", "lat", "lon"])
            for f in sorted(glob.glob(str(RAW_GLOB)))
        ],
        ignore_index=True,
    ).drop_duplicates(subset="glac_id", keep="first")
    out = master.merge(raws, on="glac_id", how="left")
    return out


def load_dussaillant_region(code: str) -> pd.DataFrame:
    """Long-format (RGIId, year, smb_m_we_yr, Area, CenLat, CenLon) for a
    Dussaillant region code.

    Most region files use ``RGIId`` as the glacier identifier; Caucasus uses
    ``GLIMS_ID``.  We rename the latter to ``RGIId`` so downstream matching
    is uniform — coord matching is the real workhorse anyway.

    Area is carried through so the regional-mean aggregation can be
    area-weighted in ``resilience_mass.py``.
    """
    path = DUSS_DIR / f"{code}_gla_MEAN-CAL-mass-change-series_obs_unobs.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    wide = pd.read_csv(path)
    if "RGIId" not in wide.columns and "GLIMS_ID" in wide.columns:
        wide = wide.rename(columns={"GLIMS_ID": "RGIId"})
    year_cols = [c for c in wide.columns if c.isdigit()]
    long = wide.melt(
        id_vars=["RGIId", "REGION", "CenLat", "CenLon", "Area"],
        value_vars=year_cols,
        var_name="year",
        value_name="smb_m_we_yr",
    )
    long["year"] = long["year"].astype(int)
    long = long.dropna(subset=["smb_m_we_yr"])
    long = long.rename(columns={"Area": "area_km2"})
    return long


def match_by_rgi(master: pd.DataFrame, duss_long: pd.DataFrame) -> pd.DataFrame:
    """Direct RGI-ID join for glaciers that have rgi_id populated."""
    sub = master.dropna(subset=["rgi_id"]).rename(columns={"rgi_id": "RGIId"})
    merged = duss_long.merge(
        sub[["glac_id", "glacier_region", "RGIId"]],
        on="RGIId",
        how="inner",
    )
    return merged[["glac_id", "RGIId", "glacier_region", "year", "smb_m_we_yr", "area_km2"]]


def match_by_coords(
    master: pd.DataFrame,
    duss_long: pd.DataFrame,
    region_id: int,
    duss_codes: list[str],
) -> pd.DataFrame:
    """Coord-nearest-neighbour join for master rows missing rgi_id within a
    given RGI v6 first-order region.

    Dussaillant CenLat/CenLon vs master lat/lon, tolerance ``COORD_TOL_DEG``.
    """
    miss = master[(master["region_id"] == region_id) & master["rgi_id"].isna()].copy()
    miss = miss.dropna(subset=["lat", "lon"])
    if miss.empty:
        return pd.DataFrame(
            columns=["glac_id", "RGIId", "glacier_region", "year", "smb_m_we_yr", "area_km2"]
        )
    duss_meta = duss_long.drop_duplicates(subset="RGIId")[["RGIId", "CenLat", "CenLon"]]
    if duss_meta.empty:
        return pd.DataFrame(
            columns=["glac_id", "RGIId", "glacier_region", "year", "smb_m_we_yr", "area_km2"]
        )
    tree = cKDTree(duss_meta[["CenLat", "CenLon"]].values)
    dist, idx = tree.query(miss[["lat", "lon"]].values, k=1)
    matched = miss.assign(RGIId=duss_meta["RGIId"].values[idx], dist=dist)
    matched = matched[matched["dist"] < COORD_TOL_DEG]
    merged = duss_long.merge(
        matched[["glac_id", "glacier_region", "RGIId"]],
        on="RGIId",
        how="inner",
    )
    return merged[["glac_id", "RGIId", "glacier_region", "year", "smb_m_we_yr", "area_km2"]]


def main() -> None:
    print("=== Loading master + raw region tables ===")
    master = load_master_with_coords()
    print(f"  master: {len(master)} glaciers, {master['rgi_id'].notna().sum()} with rgi_id")

    all_pieces: list[pd.DataFrame] = []
    for region_id, codes in REGION_MAP.items():
        if region_id not in master["region_id"].unique():
            continue
        duss_long = pd.concat([load_dussaillant_region(c) for c in codes], ignore_index=True)
        rgi_match = match_by_rgi(master[master["region_id"] == region_id], duss_long)
        coord_match = match_by_coords(master, duss_long, region_id, codes)
        n_master = (master["region_id"] == region_id).sum()
        n_rgi = rgi_match["glac_id"].nunique()
        n_coord = coord_match["glac_id"].nunique()
        print(
            f"  region {region_id:02d} ({'+'.join(codes)}): master={n_master:5d} "
            f"rgi-match={n_rgi:5d} coord-match={n_coord:5d}"
        )
        all_pieces.append(rgi_match)
        # Avoid double-counting glaciers matched both ways
        if not coord_match.empty:
            coord_match = coord_match[~coord_match["glac_id"].isin(rgi_match["glac_id"])]
            all_pieces.append(coord_match)

    out = pd.concat(all_pieces, ignore_index=True)
    out = out.rename(columns={"RGIId": "rgi_id"})
    out = deduplicate(out, extra_keys=("year",), context="dussaillant")
    assert_unique(out, keys=("glac_id", "year"), context="dussaillant")
    out = out.sort_values(["glac_id", "year"]).reset_index(drop=True)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print()
    print(f"=== Wrote {OUT_CSV} ===")
    print(f"  rows: {len(out):,}")
    print(f"  unique glaciers: {out['glac_id'].nunique():,}")
    print(f"  year range: {out['year'].min()} – {out['year'].max()}")
    print(f"  master coverage: {out['glac_id'].nunique() / master['glac_id'].nunique():.1%}")
    print()
    print("  per-region:")
    print(out.groupby("glacier_region")["glac_id"].nunique().sort_values(ascending=False))


if __name__ == "__main__":
    main()
