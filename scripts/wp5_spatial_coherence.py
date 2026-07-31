"""WP5 — Spatial coherence of detrended glacier-area residuals.

Donangelo, Dakos & Carpenter (2010 *Phys. Rev. E*) and Kéfi et al. (2014
*PLOS ONE*) showed that, as a spatially extended system approaches a
saddle-node bifurcation, the spatial correlation between neighbouring
elements *increases*: stochastic perturbations are damped less quickly
near the threshold, so they synchronise across neighbours.  This is the
spatial complement of the temporal CSD signal already measured in WP3.

For each glacier we

  1. detrend the annual ice-area series with a degree-2 polynomial
     (consistent with `glacier_toolkit.analyze.resilience.detrend`);
  2. find the K = 10 nearest neighbours within a 50 km great-circle
     radius using a BallTree with the haversine metric;
  3. compute the Spearman correlation between the focal glacier's
     residuals and each neighbour's residuals, in two non-overlapping
     17-year windows (1985–2001 and 2008–2024);
  4. average the pairwise correlations within each window to get the
     glacier's local coherence early / late;
  5. ΔCoherence = late − early.

Output
------
    glacier_outputs/paper/wp5_spatial_coherence.csv
        per-glacier: glac_id, lat, lon, region, n_neighbours,
                     coherence_early, coherence_late, delta_coherence
    glacier_outputs/paper/wp5_spatial_coherence_regional.csv
        per-region summary (median Δ, IQR, fraction with positive Δ)
    glacier_outputs/paper/fig_spatial_coherence.{pdf,png}
        global hexbin map of ΔCoherence
"""

from __future__ import annotations

import sys
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import BallTree

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.analyze.resilience import detrend
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
RES = ROOT / "glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "wp5_spatial_coherence.csv"
OUT_REGION = ROOT / "wp5_spatial_coherence_regional.csv"

WINDOW_EARLY = (1985, 2001)
WINDOW_LATE = (2008, 2024)
K_NEIGHBOURS = 10
RADIUS_KM = 50.0
EARTH_R_KM = 6371.0


def load_annual_areas() -> pd.DataFrame:
    """Concat per-region annual-area CSVs into a single long table."""
    rows = []
    for path in sorted(ROOT.glob("global_areas_region_*.csv")):
        try:
            df = pd.read_csv(
                path,
                usecols=[
                    "glac_id",
                    "year",
                    "ice_area_km2",
                    "centroid_lat",
                    "centroid_lon",
                    "gtng_o1reg",
                ],
            )
        except ValueError:
            df = pd.read_csv(path)
            df = df[
                ["glac_id", "year", "ice_area_km2", "centroid_lat", "centroid_lon", "gtng_o1reg"]
            ]
        df["region"] = path.stem.split("_")[-1]
        rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out = out.rename(columns={"centroid_lat": "lat", "centroid_lon": "lon"})
    return out


def to_wide(long_df: pd.DataFrame, years: range) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (areas_wide, meta) — wide form indexed by glac_id."""
    long_df = long_df[long_df["year"].between(years[0], years[-1])]
    wide = long_df.pivot_table(
        index="glac_id", columns="year", values="ice_area_km2", aggfunc="mean"
    ).reindex(columns=list(years))
    meta = (
        long_df.groupby("glac_id")[["lat", "lon"]]
        .first()
        .join(long_df.groupby("glac_id")["region"].first())
    )
    return wide, meta


def detrend_rows(wide: pd.DataFrame, min_valid: int = 25) -> pd.DataFrame:
    """Detrend each row (glacier) in place; drop rows with insufficient data."""
    yrs = np.array(wide.columns, dtype=float)
    out = np.full(wide.shape, np.nan, dtype=np.float32)
    kept_idx = []
    arr = wide.values
    for i, row in enumerate(arr):
        valid = np.isfinite(row)
        if valid.sum() < min_valid:
            continue
        try:
            resid = detrend(row.astype(float), method="poly2")
        except Exception:
            continue
        out[i] = resid
        kept_idx.append(i)
    res = pd.DataFrame(out, index=wide.index, columns=wide.columns)
    return res.iloc[kept_idx]


def coherence_in_window(
    focal: np.ndarray, neighbours: np.ndarray, lo: int, hi: int, years: np.ndarray
) -> float:
    """Mean pairwise Spearman between focal and each neighbour in [lo, hi]."""
    mask = (years >= lo) & (years <= hi)
    f = focal[mask]
    valid_f = np.isfinite(f)
    if valid_f.sum() < 6:
        return np.nan
    cors = []
    for nb in neighbours:
        v = nb[mask]
        common = valid_f & np.isfinite(v)
        if common.sum() < 6:
            continue
        try:
            rho, _ = stats.spearmanr(f[common], v[common])
        except Exception:
            continue
        if np.isfinite(rho):
            cors.append(rho)
    return float(np.nanmean(cors)) if cors else np.nan


def main() -> None:
    t0 = time()
    print("Loading annual areas …")
    long_df = load_annual_areas()
    print(f"  {len(long_df):,} (glacier, year) rows  in {time() - t0:.1f}s")

    years = range(1985, 2025)
    wide, meta = to_wide(long_df, years)
    print(f"  {wide.shape[0]:,} glaciers  ×  {wide.shape[1]} years")

    print("Detrending …")
    t1 = time()
    resid = detrend_rows(wide, min_valid=25)
    print(f"  kept {len(resid):,} glaciers (≥25 valid years)  in {time() - t1:.1f}s")

    meta = meta.loc[resid.index]
    meta = meta.dropna(subset=["lat", "lon"])
    resid = resid.loc[meta.index]

    print("Building BallTree (haversine) …")
    t2 = time()
    coords = np.deg2rad(meta[["lat", "lon"]].values)
    tree = BallTree(coords, metric="haversine")
    # Radius in radians corresponds to RADIUS_KM at the Earth's surface.
    radius_rad = RADIUS_KM / EARTH_R_KM
    print(f"  tree ready  in {time() - t2:.1f}s")

    yrs_arr = np.array(resid.columns, dtype=int)
    R = resid.values.astype(np.float32)

    print("Computing K-NN spatial coherence …")
    t3 = time()
    n = R.shape[0]
    coh_early = np.full(n, np.nan, dtype=np.float32)
    coh_late = np.full(n, np.nan, dtype=np.float32)
    n_used = np.zeros(n, dtype=np.int16)

    dists, nbrs = tree.query(coords, k=K_NEIGHBOURS + 1)
    # First column is the glacier itself (distance 0)
    nbrs_idx = nbrs[:, 1:]
    nbrs_dist = dists[:, 1:] * EARTH_R_KM  # → km

    report_every = 5000
    for i in range(n):
        keep = nbrs_dist[i] < RADIUS_KM
        if keep.sum() < 3:
            continue
        idx = nbrs_idx[i][keep]
        focal = R[i]
        neighbours = R[idx]
        coh_early[i] = coherence_in_window(focal, neighbours, *WINDOW_EARLY, yrs_arr)
        coh_late[i] = coherence_in_window(focal, neighbours, *WINDOW_LATE, yrs_arr)
        n_used[i] = int(keep.sum())
        if (i + 1) % report_every == 0:
            print(f"  {i + 1:>6,}/{n:,}  elapsed {time() - t3:.1f}s")
    print(f"  finished {n:,} glaciers in {time() - t3:.1f}s")

    out = pd.DataFrame(
        {
            "glac_id": meta.index,
            "lat": meta["lat"].values,
            "lon": meta["lon"].values,
            "region": meta["region"].values,
            "n_neighbours": n_used,
            "coherence_early": coh_early,
            "coherence_late": coh_late,
            "delta_coherence": coh_late - coh_early,
        }
    )
    out.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV}  ({len(out):,} rows)")

    valid = out.dropna(subset=["delta_coherence"])
    print(f"\nGlobal Δcoherence:  n={len(valid):,}")
    print(f"  median = {valid.delta_coherence.median():+.3f}")
    print(
        f"  IQR    = [{valid.delta_coherence.quantile(0.25):+.3f},  "
        f"{valid.delta_coherence.quantile(0.75):+.3f}]"
    )
    print(f"  share with Δ > 0 = {(valid.delta_coherence > 0).mean() * 100:.1f}%")

    # Merge with regional resilience metrics for regional breakdown
    res_meta = pd.read_csv(RES, usecols=["glac_id", "glacier_region"])
    assert_unique(res_meta, context="wp5 resilience metrics")
    merged = valid.merge(res_meta, on="glac_id", how="left")
    grp = merged.dropna(subset=["glacier_region"]).groupby("glacier_region")
    region = grp["delta_coherence"].agg(
        [
            "count",
            "median",
            lambda s: s.quantile(0.25),
            lambda s: s.quantile(0.75),
            lambda s: (s > 0).mean(),
        ]
    )
    region.columns = ["n", "median_dc", "q25_dc", "q75_dc", "frac_pos"]
    region = region.sort_values("median_dc", ascending=False)
    region.to_csv(OUT_REGION)
    print(f"\nwrote {OUT_REGION}")
    print(region.to_string(float_format=lambda x: f"{x:+.3f}"))


if __name__ == "__main__":
    main()
