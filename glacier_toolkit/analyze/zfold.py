"""Shared helpers for the empirical fold-bifurcation (Z-fold) figure family.

This module powers:
    - Fig 2  (scripts/make_fig_zfold_empirical.py)        — main empirical Z-fold
    - Fig 9  (scripts/make_fig_committed_cone.py)         — probability cone
    - Fig S  (scripts/make_supp_fig_iconic_collage.py)    — iconic-glacier collage
    - Fig 1c (scripts/make_fig_concept.py)                — theoretical schematic

The single source of truth for the theoretical normal form T(A) = A - A^3/3
lives in `theoretical_zfold()` so all four figures plot the same guide curve.

The master per-glacier table glacier_zfold_master.csv carries one row per
glacier with the (delta_T, A_rel, is_classical, region) coordinates that
feed every empirical-Z-fold figure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..canonical import assert_region_consistent, assert_unique, deduplicate, shard_members

PAPER = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
MASTER_CSV = PAPER / "glacier_zfold_master.csv"

REGION_FILES = sorted(PAPER.glob("global_areas_region_*.csv"))
CLIMATE_PARQUET = PAPER / "global_annual_climate.parquet"
PETTITT_CSV = PAPER / "pettitt_l5_only.csv"
RESILIENCE_CSV = PAPER / "glacier_resilience_metrics.csv"


def _per_glacier_area(
    df: pd.DataFrame,
    *,
    n_anchor: int = 3,
    early_years=(1985, 1986, 1987, 1988, 1989),
    late_years=(2020, 2021, 2022, 2023, 2024),
) -> pd.DataFrame:
    """Reduce an annual (glac_id, year, ice_area_km2) DataFrame to one row
    per glacier with A_early, A_late, and A_rel.

    A_early / A_late are means over the first / last `n_anchor`
    finite observations within the early / late year windows.  Glaciers
    with fewer than n_anchor finite observations in either window are
    dropped.
    """
    # Restrict to valid area observations
    df = df.loc[
        df["ice_area_km2"].notna() & (df["ice_area_km2"] > 0), ["glac_id", "year", "ice_area_km2"]
    ]

    early = df.loc[df["year"].isin(early_years)]
    late = df.loc[df["year"].isin(late_years)]

    a_early = (
        early.groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "A_early", "count": "n_early"})
    )
    a_late = (
        late.groupby("glac_id")["ice_area_km2"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "A_late", "count": "n_late"})
    )

    out = a_early.join(a_late, how="inner")
    out = out.loc[(out["n_early"] >= n_anchor) & (out["n_late"] >= n_anchor)]
    out["A_rel"] = out["A_late"] / out["A_early"]
    return out.reset_index()


def _per_glacier_climate(
    parquet_path: Path = CLIMATE_PARQUET, split_year: int = 2005
) -> pd.DataFrame:
    """Per-glacier 40-yr warming anomaly delta_T = mean(T[year>=2005])
    - mean(T[year<2005])."""
    # Region labels come from the canonical index (via the Pettitt merge),
    # not from the parquet — its per-row tags predate the dedup relabelling.
    df = pd.read_parquet(parquet_path, columns=["glac_id", "year", "t_mean_C"])
    df = df.loc[df["t_mean_C"].notna()]
    df["half"] = np.where(df["year"] >= split_year, "late", "early")

    pivot = df.groupby(["glac_id", "half"])["t_mean_C"].mean().unstack("half")
    pivot.columns.name = None
    pivot = pivot.reset_index()
    pivot["delta_T"] = pivot["late"] - pivot["early"]
    pivot["T_late"] = pivot["late"]
    pivot["T_early"] = pivot["early"]
    return pivot[["glac_id", "T_early", "T_late", "delta_T"]]


def _per_glacier_pettitt(pettitt_path: Path = PETTITT_CSV) -> pd.DataFrame:
    df = pd.read_csv(
        pettitt_path, usecols=["glac_id", "cp_year_l5", "regime_shift_year", "is_classical"]
    )
    # Some glaciers appear in multiple regional Pettitt batches; keep
    # the first row (analyses are deterministic across batches).
    # keep="first" here took whichever region shard the glacier was seen in
    # first, which is exactly how the wrong region labels propagated (defect B).
    df = deduplicate(df, context="zfold")
    return df


def _per_glacier_resilience(resilience_path: Path = RESILIENCE_CSV) -> pd.DataFrame:
    """Pull per-glacier resilience metrics — the dynamical-state
    variables that carry the critical-slowing-down signature."""
    df = pd.read_csv(
        resilience_path,
        usecols=[
            "glac_id",
            "ar1_early",
            "ar1_late",
            "delta_ar1",
            "delta_var_log",
            "ar1_kendall_tau",
        ],
    )
    assert_unique(df, context="zfold_resilience")
    return df


def build_master_table(write_csv: bool = True) -> pd.DataFrame:
    """Concatenate all 16 area shards, merge with climate + Pettitt, and
    return one row per glacier with the Z-fold coordinates.

    Columns: glac_id, glacier_region, A_early, A_late, A_rel,
             T_early, T_late, delta_T, cp_year_l5, regime_shift_year,
             is_classical.
    """
    print(f"Found {len(REGION_FILES)} regional area shards.")
    if not REGION_FILES:
        raise FileNotFoundError(f"No global_areas_region_*.csv files in {PAPER}")
    parts = []
    for f in REGION_FILES:
        tail = f.stem.split("_")[-1]
        if not tail.isdigit():
            continue
        # Each glacier is taken from its canonical (home) shard only, so
        # cross-region bounding-box duplicates never mix into the anchors.
        members = shard_members(int(tail))
        if not members:
            continue
        df = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2"], low_memory=False)
        parts.append(df.loc[df["glac_id"].isin(members)])
    areas = pd.concat(parts, ignore_index=True)
    print(
        f"  loaded {len(areas):,} glacier-year area records "
        f"from {areas['glac_id'].nunique():,} glaciers."
    )

    area_summary = _per_glacier_area(areas)
    print(f"  {len(area_summary):,} glaciers survive area-window filter.")

    climate = _per_glacier_climate()
    print(f"  {len(climate):,} glaciers with climate anomaly.")

    pettitt = _per_glacier_pettitt()
    print(f"  {len(pettitt):,} glaciers with Pettitt regime classification.")

    resilience = _per_glacier_resilience()
    print(f"  {len(resilience):,} glaciers with resilience metrics.")

    merged = (
        area_summary.merge(climate, on="glac_id", how="inner")
        .merge(pettitt, on="glac_id", how="inner")
        .merge(resilience, on="glac_id", how="left")
    )
    print(
        f"  {len(merged):,} glaciers in final master table "
        f"({merged['delta_ar1'].notna().sum():,} with resilience metrics)."
    )
    assert_unique(merged, context="zfold_master")
    assert_region_consistent(merged, context="zfold_master")

    if write_csv:
        MASTER_CSV.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(MASTER_CSV, index=False)
        print(f"  wrote {MASTER_CSV}")

    return merged


def load_master_table() -> pd.DataFrame:
    """Read the cached master table if present; else build it."""
    if MASTER_CSV.exists():
        return pd.read_csv(MASTER_CSV)
    return build_master_table(write_csv=True)


def theoretical_zfold(
    n_points: int = 400,
    A_upper_range: tuple[float, float] = (1.0, 1.75),
    A_lower_range: tuple[float, float] = (-2.20, -1.0),
    A_unstable_range: tuple[float, float] = (-1.0, 1.0),
) -> dict:
    """Return the canonical Z-fold normal-form T(A) = A - A^3/3, sampled
    on three branches (upper-stable, lower-stable, unstable middle).

    Folds at A = +/-1, T = +/-2/3.  Stable branches |A| > 1.

    Returns a dict with keys:
        A_up, T_up    — upper-stable branch points
        A_lo, T_lo    — lower-stable branch points
        A_un, T_un    — unstable middle branch points
        fold_right    — (T, A) tuple of the right fold (saddle-node)
        fold_left     — (T, A) tuple of the left fold
    """
    A_up = np.linspace(*A_upper_range, n_points)
    A_lo = np.linspace(*A_lower_range, n_points)
    A_un = np.linspace(*A_unstable_range, n_points)
    T_up = A_up - A_up**3 / 3.0
    T_lo = A_lo - A_lo**3 / 3.0
    T_un = A_un - A_un**3 / 3.0
    return {
        "A_up": A_up,
        "T_up": T_up,
        "A_lo": A_lo,
        "T_lo": T_lo,
        "A_un": A_un,
        "T_un": T_un,
        "fold_right": (2.0 / 3.0, 1.0),
        "fold_left": (-2.0 / 3.0, -1.0),
    }


if __name__ == "__main__":
    df = build_master_table()
    print()
    print("Sample rows:")
    print(df.head(3).to_string())
    print()
    print("A_rel quantiles:", df["A_rel"].quantile([0.05, 0.5, 0.95]).to_dict())
    print("delta_T quantiles:", df["delta_T"].quantile([0.05, 0.5, 0.95]).to_dict())
