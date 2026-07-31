#!/usr/bin/env python3
"""Stage A / A1.3b — how the exchangeability p-value depends on the null model.

A1.3 gives two answers for the same observed statistic: P = 0.0006 under an
iid label shuffle and P = 0.925 under a 1-degree blocked shuffle. Neither is
self-evidently right. The iid null destroys all spatial structure, so any
spatial autocorrelation in either variable is read as regional physics. The
blocked null preserves structure but builds pseudo-regions out of whole cells,
so a small region assembled from few cells carries extra sampling noise, which
inflates the null spread for a reason that has nothing to do with geography.

The honest presentation is neither number but the curve between them. This
sweeps the block size from 0 (iid) upward and reports the p-value at each,
together with a diagnostic -- the median number of blocks a pseudo-region is
assembled from -- that says how much of the inflation is small-sample noise.

Output: glacier_outputs/stage_a/a1_3b_block_size_sweep.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "stage_a"))

from a1_3_exchangeability import (  # noqa: E402
    MATCHED,
    MIN_GLACIERS_PER_REGION,
    blocked_null,
    iid_null,
    p_value,
    regional_rhos,
)

OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_3b_block_size_sweep.json"

SEED = 42
N_PERM = 2_000
BLOCK_SIZES = [0.25, 0.5, 1.0, 2.0, 5.0]


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def blocks_per_region(block_ids, codes, uniq) -> float:
    """Median distinct blocks contributing to an observed region."""
    counts = [len(np.unique(block_ids[codes == c])) for c in uniq]
    return float(np.median(counts))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(MATCHED, low_memory=False)
    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_rate_pct_yr", "dmdtda", "glacier_region", "CenLat", "CenLon"])
    df = df[np.isfinite(df["frac_rate_pct_yr"]) & np.isfinite(df["dmdtda"])].copy()
    counts = df["glacier_region"].value_counts()
    df = df[df["glacier_region"].isin(counts[counts >= MIN_GLACIERS_PER_REGION].index)].copy()

    cat = pd.Categorical(df["glacier_region"])
    codes = cat.codes.astype(np.int32)
    uniq = np.unique(codes)
    x = df["frac_rate_pct_yr"].to_numpy(float)
    y = df["dmdtda"].to_numpy(float)
    observed, _ = regional_rhos(codes, x, y, uniq)

    print(f"[a1.3b] n = {len(df):,} glaciers, {len(uniq)} regions, "
          f"observed spread = {observed:.4f}, {N_PERM:,} permutations per null\n")
    print(f"  {'block (deg)':>12s} {'n blocks':>9s} {'blocks/region':>14s} "
          f"{'null median':>12s} {'p':>9s}")

    rows = []
    null = iid_null(codes, x, y, uniq, rng, N_PERM)
    p, n_exc, n_fin = p_value(null, observed)
    med = float(np.median(null[np.isfinite(null)]))
    print(f"  {'0 (iid)':>12s} {len(df):>9d} {1.0:>14.1f} {med:>12.4f} {p:>9.4f}")
    rows.append({"block_deg": 0.0, "scheme": "iid", "n_blocks": int(len(df)),
                 "median_blocks_per_region": 1.0, "null_median": med,
                 "p_empirical": p, "n_exceedances": n_exc, "n_finite": n_fin})

    for deg in BLOCK_SIZES:
        block = (
            np.floor(df["CenLat"] / deg).astype(int).astype(str)
            + "_"
            + np.floor(df["CenLon"] / deg).astype(int).astype(str)
        ).to_numpy()
        n_blocks = int(len(np.unique(block)))
        bpr = blocks_per_region(block, codes, uniq)
        null = blocked_null(block, codes, x, y, uniq, rng, N_PERM)
        p, n_exc, n_fin = p_value(null, observed)
        med = float(np.median(null[np.isfinite(null)]))
        print(f"  {deg:>12.2f} {n_blocks:>9d} {bpr:>14.1f} {med:>12.4f} {p:>9.4f}")
        rows.append({"block_deg": deg, "scheme": "blocked", "n_blocks": n_blocks,
                     "median_blocks_per_region": bpr, "null_median": med,
                     "p_empirical": p, "n_exceedances": n_exc, "n_finite": n_fin})

    OUT_JSON.write_text(json.dumps({
        "provenance": {
            "script": "scripts/stage_a/a1_3b_block_size_sweep.py",
            "git_sha": git_sha(),
            "n_glaciers": int(len(df)),
            "n_regions": int(len(uniq)),
            "n_permutations": N_PERM,
            "seed": SEED,
        },
        "observed_spread": observed,
        "sweep": rows,
    }, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
