"""WP26 — Adjacent-glacier sign-concordance of per-glacier AR1 indicators.

User question (R13): if the per-glacier AR1 signal in Fig 2 is real
climate-driven CSD, neighbouring glaciers should carry the same sign.
If it is noise-dominated, neighbour signs are at chance (50/50).

For each glacier g with a "significant" rolling-AR1 trend at
alpha = 0.05 (Kendall-tau two-sided), we find its k=5 nearest spatial
neighbours within R=30 km, restrict to neighbours that are themselves
"significant", and count the fraction that carry the OPPOSITE sign.
Aggregate globally and per-RGI-region.

Two null distributions for comparison:

    (A) Spatial-shuffle null: keep glacier positions fixed, randomly
        permute the sign labels (preserving per-glacier total).  Repeat
        2000 times.  Empirical p-value = fraction of shuffles with
        adjacent-sign discordance <= observed.

    (B) iid-noise null: pure noise prediction.  The published per-
        glacier FP rate at our pipeline parameters is ~0.23 in either
        sign direction (Boettiger & Hastings 2012; manuscript L456),
        so under noise alone the expected number of rising / falling
        glaciers per region is balanced and the expected adjacent-sign
        discordance is 0.50 (chance level for a binary).  We compare
        observed against this analytical reference, not a Monte-Carlo
        simulation (which would be expensive at 49k-glacier scale).

Output: glacier_outputs/paper/wp26_neighbor_concordance.{csv,json}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, "/home/bijanf/Documents/climate_shift")
from glacier_toolkit.canonical import assert_unique

ROOT = Path("/home/bijanf/Documents/climate_shift")
RES_CSV = ROOT / "glacier_outputs/paper/glacier_resilience_metrics.csv"
OUT_CSV = ROOT / "glacier_outputs/paper/wp26_neighbor_concordance.csv"
OUT_JSON = ROOT / "glacier_outputs/paper/wp26_neighbor_concordance.json"

ALPHA = 0.05
K_NEIGHBORS = 5
RADIUS_KM = 30.0
N_SHUFFLE = 2000
SEED = 42

EARTH_R_KM = 6371.0


def lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Convert spherical (lon, lat) in degrees to unit-sphere xyz.
    cKDTree on xyz gives haversine-equivalent nearest-neighbours for
    short distances when we filter by chord-length corresponding to
    `RADIUS_KM`."""
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.column_stack([x, y, z])


def chord_for_radius_km(radius_km: float) -> float:
    """Chord length on unit sphere corresponding to a great-circle arc
    of `radius_km` kilometres."""
    theta = radius_km / EARTH_R_KM
    return float(2.0 * np.sin(theta / 2.0))


def compute_neighbor_discordance(
    glacier_id: np.ndarray,
    region: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    sign: np.ndarray,
    significant: np.ndarray,
    k: int,
    radius_km: float,
) -> pd.DataFrame:
    """For each significant glacier g, find up to k significant
    neighbours within radius_km.  Return a per-glacier table with
    n_neighbors_in_radius, n_significant_neighbors,
    n_opposite_sign, fraction_opposite."""
    xyz = lonlat_to_xyz(lon, lat)
    tree = cKDTree(xyz)
    chord = chord_for_radius_km(radius_km)

    rows = []
    sig_idx = np.where(significant)[0]
    for i in sig_idx:
        # Query k+1 nearest (we'll drop self)
        dists, neighbours = tree.query(xyz[i], k=k + 1, distance_upper_bound=chord)
        # Drop self and any infinite distances (beyond chord).
        #
        # Excluding only the self *row index* was not enough while the input
        # carried duplicate rows for the same glacier: the copies sit at
        # distance exactly 0 with an identical sign, so they were always picked
        # first by the k-nearest query and always counted as concordant. That
        # is what produced the published 16% discordance in place of 24%.
        # Guard on the glacier identity so the function is correct regardless
        # of whether its caller deduplicated.
        valid = np.isfinite(dists)
        neighbours = neighbours[valid]
        neighbours = neighbours[glacier_id[neighbours] != glacier_id[i]]
        if len(neighbours) == 0:
            rows.append(
                {
                    "glac_id": glacier_id[i],
                    "glacier_region": region[i],
                    "n_neighbors_in_radius": 0,
                    "n_significant_neighbors": 0,
                    "n_opposite_sign": 0,
                    "fraction_opposite": np.nan,
                    "self_sign": int(sign[i]),
                }
            )
            continue
        # Restrict to significant neighbours
        sig_mask = significant[neighbours]
        sig_neighbours = neighbours[sig_mask]
        n_sig = len(sig_neighbours)
        if n_sig == 0:
            rows.append(
                {
                    "glac_id": glacier_id[i],
                    "glacier_region": region[i],
                    "n_neighbors_in_radius": len(neighbours),
                    "n_significant_neighbors": 0,
                    "n_opposite_sign": 0,
                    "fraction_opposite": np.nan,
                    "self_sign": int(sign[i]),
                }
            )
            continue
        opp = int(np.sum(sign[sig_neighbours] != sign[i]))
        rows.append(
            {
                "glac_id": glacier_id[i],
                "glacier_region": region[i],
                "n_neighbors_in_radius": len(neighbours),
                "n_significant_neighbors": n_sig,
                "n_opposite_sign": opp,
                "fraction_opposite": opp / n_sig,
                "self_sign": int(sign[i]),
            }
        )
    return pd.DataFrame(rows)


def spatial_shuffle_null(
    glacier_id: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    sign: np.ndarray,
    significant: np.ndarray,
    k: int,
    radius_km: float,
    n_shuffle: int,
    seed: int,
) -> np.ndarray:
    """Spatial-shuffle null: permute signs across the (significant)
    glaciers, recompute the mean adjacent-sign discordance, return the
    null distribution of N_shuffle values."""
    rng = np.random.default_rng(seed)
    sig_idx = np.where(significant)[0]
    n_sig = len(sig_idx)

    # Pre-compute the neighbour lookup once (positions don't move).
    xyz = lonlat_to_xyz(lon, lat)
    tree = cKDTree(xyz)
    chord = chord_for_radius_km(radius_km)

    # For each significant glacier, find its significant neighbour
    # indices and cache them.
    neighbours_cache: list[np.ndarray] = []
    for i in sig_idx:
        _, neighbours = tree.query(xyz[i], k=k + 1, distance_upper_bound=chord)
        neighbours = neighbours[(neighbours != i) & (neighbours != tree.n)]
        # Restrict to significant ones
        sig_mask = significant[neighbours]
        neighbours_cache.append(neighbours[sig_mask])

    null_means = np.empty(n_shuffle)
    for s in range(n_shuffle):
        permuted_signs = sign.copy()
        permuted_signs[sig_idx] = rng.permutation(sign[sig_idx])
        fracs = []
        for j, i in enumerate(sig_idx):
            sig_n = neighbours_cache[j]
            if len(sig_n) == 0:
                continue
            fracs.append(np.mean(permuted_signs[sig_n] != permuted_signs[i]))
        null_means[s] = np.mean(fracs) if fracs else np.nan
    return null_means


def main() -> int:
    print("=" * 78)
    print("WP26  Adjacent-glacier sign-concordance of per-glacier AR1")
    print("=" * 78)

    df = pd.read_csv(RES_CSV)
    assert_unique(df, context="wp26 metrics")
    # Require non-null AR1 Kendall tau and lat/lon
    df = df.dropna(subset=["ar1_kendall_tau", "ar1_kendall_p", "lat", "lon"]).copy()
    print(f"Glaciers with valid AR1 + position: {len(df):,}")

    # Sign and significance
    df["sign"] = np.sign(df["ar1_kendall_tau"]).astype(int)
    df["significant"] = (df["ar1_kendall_p"] < ALPHA) & (df["sign"] != 0)
    print(f"  positive AR1, p<0.05: {int(((df['sign'] == 1) & df['significant']).sum()):,}")
    print(f"  negative AR1, p<0.05: {int(((df['sign'] == -1) & df['significant']).sum()):,}")
    print(f"  total significant   : {int(df['significant'].sum()):,}")

    glacier_id = df["glac_id"].to_numpy()
    region = df["glacier_region"].to_numpy()
    lon = df["lon"].to_numpy(dtype=float)
    lat = df["lat"].to_numpy(dtype=float)
    sign = df["sign"].to_numpy(dtype=int)
    significant = df["significant"].to_numpy(dtype=bool)

    # ---------- per-glacier neighbour discordance ----------
    print(f"\nComputing neighbour discordance (k={K_NEIGHBORS}, R={RADIUS_KM} km)...")
    nd = compute_neighbor_discordance(
        glacier_id,
        region,
        lon,
        lat,
        sign,
        significant,
        k=K_NEIGHBORS,
        radius_km=RADIUS_KM,
    )

    # ---------- summarise globally and per region ----------
    valid = nd.dropna(subset=["fraction_opposite"])
    print(
        f"\n{len(valid):,} significant glaciers have >=1 significant neighbour in {RADIUS_KM} km."
    )
    global_mean = float(valid["fraction_opposite"].mean())
    global_median = float(valid["fraction_opposite"].median())
    print(f"\nGlobal mean fraction of OPPOSITE-sign neighbours: {global_mean:.4f}")
    print(f"Global median:                                     {global_median:.4f}")
    print("Chance reference (random sign labels):             0.5000")

    per_region = (
        valid.groupby("glacier_region")
        .agg(
            n=("glac_id", "size"),
            mean_frac_opposite=("fraction_opposite", "mean"),
            median_frac_opposite=("fraction_opposite", "median"),
        )
        .reset_index()
        .sort_values("mean_frac_opposite")
    )
    print("\nPer-region mean fraction of opposite-sign neighbours:")
    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        200,
        "display.float_format",
        lambda v: f"{v:.4f}",
    ):
        print(per_region.to_string(index=False))

    # ---------- spatial-shuffle null ----------
    print(f"\nSpatial-shuffle null ({N_SHUFFLE} permutations)...")
    null_means = spatial_shuffle_null(
        glacier_id,
        lon,
        lat,
        sign,
        significant,
        k=K_NEIGHBORS,
        radius_km=RADIUS_KM,
        n_shuffle=N_SHUFFLE,
        seed=SEED,
    )
    null_means = null_means[np.isfinite(null_means)]
    p_lower = float((null_means <= global_mean).sum() + 1) / (len(null_means) + 1)
    print(
        f"  Null distribution: mean = {null_means.mean():.4f}, "
        f"sd = {null_means.std():.4f}, "
        f"q05 = {np.percentile(null_means, 5):.4f}, "
        f"q95 = {np.percentile(null_means, 95):.4f}"
    )
    print(f"  Empirical one-sided p-value (observed <= null): p = {p_lower:.4f}")
    print("    interpretation: probability of finding adjacent-sign discordance")
    print("    this LOW under random sign placement")

    # ---------- output ----------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    per_region.to_csv(OUT_CSV, index=False)

    summary = {
        "metadata": {
            "script": "scripts/wp26_neighbor_concordance.py",
            "k_neighbors": K_NEIGHBORS,
            "radius_km": RADIUS_KM,
            "alpha": ALPHA,
            "n_shuffle": N_SHUFFLE,
            "seed": SEED,
        },
        "n_significant_total": int(significant.sum()),
        "n_with_significant_neighbour": len(valid),
        "global_mean_fraction_opposite_sign": global_mean,
        "global_median_fraction_opposite_sign": global_median,
        "chance_reference": 0.5,
        "spatial_shuffle_null_mean": float(null_means.mean()),
        "spatial_shuffle_null_q05": float(np.percentile(null_means, 5)),
        "spatial_shuffle_null_q95": float(np.percentile(null_means, 95)),
        "empirical_p_lower_one_sided": p_lower,
        "interpretation": (
            "Under noise-dominated signs the expected mean fraction of "
            "opposite-sign neighbours is 0.50.  Under climate-coherent "
            "signals the expected fraction is much lower (0.05-0.20 from "
            "spatial autocorrelation of regional climate forcing).  The "
            "observed global mean and the per-region breakdown locate the "
            "data between these limits."
        ),
        "per_region": per_region.to_dict(orient="records"),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(
            summary,
            f,
            indent=2,
            default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else v,
        )

    print()
    print(f"Wrote {OUT_CSV}")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
