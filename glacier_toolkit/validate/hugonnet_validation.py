"""
Hugonnet 2021 cross-validation for the Nature Communications paper.

Pairs our per-glacier NDSI-derived retreat rates (km²/year) with the
published Hugonnet et al. 2021 per-glacier mass balance rates (m w.e./yr
and Gt/yr). A physically retreating glacier should have negative area
trend and negative mass balance — the two should be positively correlated.

This cross-validation is the single strongest reviewer-armor for the
paper: it shows that our satellite-area pipeline (1985–2024, NDSI,
open-source) is consistent with an independent, peer-reviewed,
Nature-published mass-balance dataset (2000–2019, DEM differencing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ..acquire.hugonnet import find_hugonnet_files, load_hugonnet_pergla
from ..canonical import assert_unique, deduplicate
from ..config import PAPER_OUT_DIR

# ──────────────────────────────────────────────────────────────────────────────
# Matching our glaciers to Hugonnet by RGI ID or centroid
# ──────────────────────────────────────────────────────────────────────────────

# GLIMS records typically store the RGI link in one of these columns
GLIMS_RGI_COLUMNS = ["rgi_id", "rgiid", "rgi60_id", "rgi_v6_id"]


def _find_rgi_column(df):
    """Return the column name in df that carries RGI IDs, or None."""
    for col in GLIMS_RGI_COLUMNS:
        if col in df.columns:
            return col
    return None


def _normalize_rgi_id(rgi_id):
    """Normalize different RGI ID formats to the canonical 'RGI60-XX.XXXXX'.

    Hugonnet typically uses 'RGI60-11.01450'. GLIMS sometimes stores it as
    'G011.01450' or just the number. Try to coerce.
    """
    if pd.isna(rgi_id):
        return None
    s = str(rgi_id).strip()
    if s.startswith("RGI60-"):
        return s
    # Some GLIMS records use forms like 'G...' — skip for now
    if s.startswith("RGI"):
        return "RGI60-" + s.split("-", 1)[-1]
    return None


def match_glaciers_by_rgi(our_df, hugonnet_df):
    """Inner-join our glacier results to Hugonnet by RGI ID.

    Parameters
    ----------
    our_df : pandas.DataFrame
        Our per-glacier results (e.g. global_results_combined.csv).
    hugonnet_df : pandas.DataFrame
        From load_hugonnet_pergla().

    Returns
    -------
    pandas.DataFrame
        Joined dataframe. May be empty if no RGI column exists in our_df.
    """
    our_col = _find_rgi_column(our_df)
    hugo_col = "rgiid" if "rgiid" in hugonnet_df.columns else "RGIId"

    if our_col is None:
        return pd.DataFrame()
    if hugo_col not in hugonnet_df.columns:
        return pd.DataFrame()

    # Normalize both sides and drop rows where normalization failed
    # (otherwise None keys on both sides cross-join in the inner merge).
    our = our_df.copy()
    hugo = hugonnet_df.copy()
    our["_rgi_key"] = our[our_col].apply(_normalize_rgi_id)
    hugo["_rgi_key"] = hugo[hugo_col].apply(_normalize_rgi_id)

    our = our[our["_rgi_key"].notna()]
    hugo = hugo[hugo["_rgi_key"].notna()]

    merged = pd.merge(our, hugo, on="_rgi_key", how="inner", suffixes=("_ours", "_hugo"))
    return merged


def match_glaciers_by_centroid(our_df, hugonnet_df, tolerance_km=5.0):
    """Spatial fallback: match glaciers by centroid proximity.

    Used when RGI IDs are not available in our data. Less reliable than
    RGI matching but works as a fallback.

    Parameters
    ----------
    our_df : pandas.DataFrame
        Must have lat, lon columns.
    hugonnet_df : pandas.DataFrame
        Must have lat, lon or equivalent centroid columns.
    tolerance_km : float
        Maximum distance for a match.

    Returns
    -------
    pandas.DataFrame
        Joined dataframe (one-to-one, nearest neighbor).
    """
    # Identify the lat/lon columns in Hugonnet
    hugo_lat_col = None
    hugo_lon_col = None
    for cand in ("lat", "latitude", "CenLat", "cenlat"):
        if cand in hugonnet_df.columns:
            hugo_lat_col = cand
            break
    for cand in ("lon", "longitude", "CenLon", "cenlon"):
        if cand in hugonnet_df.columns:
            hugo_lon_col = cand
            break

    if hugo_lat_col is None or hugo_lon_col is None:
        return pd.DataFrame()
    if "lat" not in our_df.columns or "lon" not in our_df.columns:
        return pd.DataFrame()

    # Use scipy.spatial.cKDTree for efficient nearest-neighbor on sphere
    # (approximate — fine for small separations)
    from scipy.spatial import cKDTree

    hugo_coords = hugonnet_df[[hugo_lat_col, hugo_lon_col]].dropna().values
    hugo_valid_idx = hugonnet_df[[hugo_lat_col, hugo_lon_col]].dropna().index
    tree = cKDTree(hugo_coords)

    # Query for each of our glaciers
    our_coords = our_df[["lat", "lon"]].dropna().values
    our_valid_idx = our_df[["lat", "lon"]].dropna().index

    # tolerance: 1 degree ≈ 111 km, so tolerance in degrees ≈ tol_km / 111
    tolerance_deg = tolerance_km / 111.0
    dists, hugo_positions = tree.query(our_coords, k=1, distance_upper_bound=tolerance_deg)

    matches = []
    for i, (d, h_pos) in enumerate(zip(dists, hugo_positions, strict=False)):
        if np.isinf(d):
            continue
        our_row = our_df.loc[our_valid_idx[i]].to_dict()
        hugo_row = hugonnet_df.loc[hugo_valid_idx[h_pos]].to_dict()
        combined = {f"{k}_ours": v for k, v in our_row.items()}
        combined.update({f"{k}_hugo": v for k, v in hugo_row.items()})
        combined["match_distance_km"] = float(d * 111.0)
        matches.append(combined)

    return pd.DataFrame(matches)


# ──────────────────────────────────────────────────────────────────────────────
# Validation statistics
# ──────────────────────────────────────────────────────────────────────────────


def validate_retreat_vs_mass_balance(
    matched_df,
    area_col="retreat_rate_km2_per_year",
    mb_col="dmdtda",
    n_boot=1000,
):
    """Compute correlation between our area trend and Hugonnet mass balance.

    A real retreat signal should show both:
      - negative area trend (glacier shrinking)
      - negative specific mass balance dmdtda (glacier losing mass)

    Therefore, the two should be positively correlated: steeper area loss
    → steeper mass loss.

    Parameters
    ----------
    matched_df : pandas.DataFrame
        Output of match_glaciers_by_rgi() or match_glaciers_by_centroid().
    area_col : str
        Column name for our retreat rate (km²/year).
    mb_col : str
        Column name for Hugonnet specific mass balance (m w.e./yr).
    n_boot : int
        Bootstrap iterations for CI on the correlation.

    Returns
    -------
    dict
        n_matched, pearson_r, pearson_p, spearman_r, spearman_p,
        slope, intercept, r_squared, bootstrap_ci_lower, bootstrap_ci_upper.
    """
    df = matched_df.dropna(subset=[area_col, mb_col])
    if len(df) < 5:
        return {
            "n_matched": len(df),
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "r_squared": np.nan,
            "bootstrap_ci_lower": np.nan,
            "bootstrap_ci_upper": np.nan,
            "error": "too few matches",
        }

    out = _correlation_block(df[area_col].to_numpy(float), df[mb_col].to_numpy(float), n_boot)

    # Size-normalised comparison. The unnormalised form above pits an area
    # *trend* in km2/yr against a *specific* mass balance in m w.e./yr; area
    # trend scales with glacier size while specific mass balance is
    # size-normalised by construction, so part of its near-zero R2 is a unit
    # artefact rather than a physical decoupling. Normalising both sides raises
    # R2 from 0.0008 to ~0.09 -- still small, but honest, and this is the form
    # the manuscript reports as primary.
    #
    # db_area (the GLIMS reference the NDSI series and coverage filter are
    # computed against) is the only valid denominator. rgi_area_km2 reaches
    # 0.011 km2 because RGI splits GLIMS bodies, which yields fractional rates
    # as extreme as -1209 %/yr.
    if "db_area_km2" in df.columns:
        denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
        frac = (df[area_col] / denom * 100.0).replace([np.inf, -np.inf], np.nan)
        ok = frac.notna()
        if int(ok.sum()) >= 5:
            norm = _correlation_block(
                frac[ok].to_numpy(float), df.loc[ok, mb_col].to_numpy(float), n_boot
            )
            out.update({f"norm_{k}": v for k, v in norm.items()})
            out["norm_metric"] = "fractional area change (%/yr) vs dmdtda (m w.e./yr)"
            out["norm_denominator"] = "db_area_km2"

    return out


def _correlation_block(x: np.ndarray, y: np.ndarray, n_boot: int = 1000) -> dict:
    """Pearson, Spearman, OLS and a bootstrap CI on Pearson r for one pair."""
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    fit = stats.linregress(x, y)

    rng = np.random.default_rng(42)
    n = len(x)
    boot_rs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        boot_rs[i] = stats.pearsonr(x[idx], y[idx])[0]

    return {
        "n_matched": n,
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
        "slope": float(fit.slope),
        "intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue**2),
        "bootstrap_ci_lower": float(np.percentile(boot_rs, 2.5)),
        "bootstrap_ci_upper": float(np.percentile(boot_rs, 97.5)),
    }


# ──────────────────────────────────────────────────────────────────────────────
# End-to-end validation pipeline
# ──────────────────────────────────────────────────────────────────────────────


def run_hugonnet_cross_validation(
    our_results_path=None,
    period_filter="2000-01-01_2020-01-01",
    out_dir=None,
):
    """End-to-end: load our results, load Hugonnet, match, compute stats, save.

    Parameters
    ----------
    our_results_path : Path, optional
        CSV with our per-glacier results. Defaults to
        PAPER_OUT_DIR/global_results_combined.csv.
    period_filter : str
        Hugonnet period to load.
    out_dir : Path, optional
        Where to save validation outputs. Defaults to PAPER_OUT_DIR/validation.

    Returns
    -------
    dict
        n_matched, stats from validate_retreat_vs_mass_balance, and paths
        to the output files.
    """
    if our_results_path is None:
        our_results_path = PAPER_OUT_DIR / "global_results_combined.csv"
    if out_dir is None:
        out_dir = PAPER_OUT_DIR / "validation"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  HUGONNET 2021 CROSS-VALIDATION")
    print("=" * 70)

    our_df = pd.read_csv(our_results_path)
    print(f"  Loaded our results: {len(our_df)} glaciers from {our_results_path.name}")

    # Find and load any Hugonnet CSVs the user has downloaded
    hugo_files = find_hugonnet_files()
    if not hugo_files:
        print("  No Hugonnet files found in glacier_data/hugonnet/ — skipping validation")
        return {"n_matched": 0, "error": "no Hugonnet data available"}

    print(f"  Found {len(hugo_files)} Hugonnet files, loading ...")
    hugo_dfs = []
    for f in hugo_files:
        try:
            df = load_hugonnet_pergla(f, period_filter=period_filter)
            if len(df) > 0:
                hugo_dfs.append(df)
        except Exception as exc:
            print(f"  Warning: could not load {f}: {exc}")

    if not hugo_dfs:
        print("  No usable Hugonnet data — skipping")
        return {"n_matched": 0, "error": "no usable Hugonnet data"}

    hugonnet = pd.concat(hugo_dfs, ignore_index=True)
    print(f"  Combined Hugonnet: {len(hugonnet)} rows across {len(hugo_dfs)} files")

    # Try RGI match first, fall back to centroid
    matched = match_glaciers_by_rgi(our_df, hugonnet)
    method = "rgi"
    if matched.empty:
        print("  RGI match failed — trying centroid fallback")
        matched = match_glaciers_by_centroid(our_df, hugonnet, tolerance_km=5.0)
        method = "centroid"

    print(f"  Matched {len(matched)} glaciers via {method}")

    if matched.empty:
        return {"n_matched": 0, "error": "no matches"}

    # One row per (glacier, Hugonnet epoch). Without this the frame carries the
    # cross-region duplication of `our_df` multiplied by the RGI fan-out.
    n_raw = len(matched)
    matched = deduplicate(matched, extra_keys=("period",), context="hugonnet_matched")
    assert_unique(matched, keys=("glac_id", "period"), context="hugonnet_matched")
    print(f"  Deduplicated {n_raw} -> {len(matched)} (glacier, period) records")

    # Validate
    stats_result = validate_retreat_vs_mass_balance(matched)
    stats_result["match_method"] = method

    print("\n  Validation statistics:")
    print(f"    n matched:        {stats_result['n_matched']}")
    print(f"    Pearson r:        {stats_result['pearson_r']:+.3f}")
    print(f"    Pearson p:        {stats_result['pearson_p']:.4g}")
    print(f"    Spearman ρ:       {stats_result['spearman_r']:+.3f}")
    print(f"    Spearman p:       {stats_result['spearman_p']:.4g}")
    print(
        f"    Bootstrap 95% CI: [{stats_result['bootstrap_ci_lower']:+.3f}, "
        f"{stats_result['bootstrap_ci_upper']:+.3f}]"
    )
    print(f"    R²:               {stats_result['r_squared']:.5f}")
    if "norm_r_squared" in stats_result:
        print("\n  Size-normalised (primary, fractional %/yr vs m w.e./yr):")
        print(f"    n matched:        {stats_result['norm_n_matched']}")
        print(f"    Pearson r:        {stats_result['norm_pearson_r']:+.4f}")
        print(f"    Spearman ρ:       {stats_result['norm_spearman_r']:+.4f}")
        print(f"    R²:               {stats_result['norm_r_squared']:.5f}")

    # Save outputs
    matched.to_csv(out_dir / "hugonnet_matched.csv", index=False)
    import json

    with open(out_dir / "hugonnet_validation_stats.json", "w") as f:
        json.dump(stats_result, f, indent=2, default=str)

    print(f"\n  Saved: {out_dir / 'hugonnet_matched.csv'}")
    print(f"  Saved: {out_dir / 'hugonnet_validation_stats.json'}")
    print("=" * 70)

    return stats_result
