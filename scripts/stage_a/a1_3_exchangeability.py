#!/usr/bin/env python3
"""Stage A / A1.3 — the exchangeability test, on the statistic the text claims.

main_sciadv.tex:52-53 (abstract), :185-189 and :517-520 (Fig. 2D caption) all
report that "permuting region labels rejects a common area--mass coupling at
P < 10^-4 (observed spread 0.48 versus null median 0.13)".

scripts/wp14_permutation_regions.py:128 loads exactly four columns --
``glac_id, glacier_region, delta_ar1, frac_loss`` -- and permutes the regional
spread of Spearman rho(delta_ar1, frac_loss). ``delta_ar1`` is the change in
rolling lag-1 autocorrelation of *area*; ``frac_loss`` is cumulative fractional
*area* loss. No mass-balance quantity enters the computation at any point.
The published spread of 0.48 is that statistic's: its per-region rho runs from
-0.158 (Caucasus) to +0.321 (Greenland Periphery), a spread of 0.479. It is not
the spread of the area--mass correlations quoted in the same sentence, which
run 0.02 to 0.40 -- a spread of 0.38.

This script runs the test the sentences describe: the regional spread of
Spearman rho(fractional area change rate, specific mass balance), on the
24,941 glaciers matched to Hugonnet et al. (2021), under two nulls.

  IID null      region labels shuffled independently across glaciers. This is
                wp14's null. It assumes glaciers are exchangeable given their
                region label, which spatial autocorrelation in either variable
                violates: neighbouring glaciers share weather, sensor epochs
                and DEM errors, so regional rho heterogeneity can arise with no
                regional physics at all.

  BLOCKED null  glaciers are grouped into 1-degree cells; whole cells are
                assigned to regions until each region's observed glacier count
                is filled. Spatial structure survives inside a cell, so the
                null distribution of the spread absorbs the heterogeneity that
                autocorrelation alone can manufacture. SI Sect. S11 already
                reports a spatial random-shuffle null elsewhere in the paper.

Output: glacier_outputs/stage_a/a1_3_exchangeability.json
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_3_exchangeability.json"

MATCHED = PAPER / "validation" / "hugonnet_matched.csv"

SEED = 42
N_PERM = 10_000
MIN_GLACIERS_PER_REGION = 30  # wp14's cut
BLOCK_DEG = 1.0


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def regional_rhos(codes: np.ndarray, x: np.ndarray, y: np.ndarray, uniq: np.ndarray):
    """Per-region Spearman rho; returns (spread, {code: rho})."""
    rhos: dict[int, float] = {}
    for code in uniq:
        m = codes == code
        if m.sum() < 3:
            continue
        xi, yi = x[m], y[m]
        if np.all(xi == xi[0]) or np.all(yi == yi[0]):
            continue
        rho, _ = spearmanr(xi, yi)
        if not np.isnan(rho):
            rhos[int(code)] = float(rho)
    if not rhos:
        return float("nan"), rhos
    v = np.fromiter(rhos.values(), dtype=float)
    return float(v.max() - v.min()), rhos


def iid_null(codes, x, y, uniq, rng, n_perm):
    perm = codes.copy()
    out = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(perm)
        out[i], _ = regional_rhos(perm, x, y, uniq)
    return out


def blocked_null(block_ids, codes, x, y, uniq, rng, n_perm):
    """Assign whole 1-degree cells to regions, matching observed region sizes.

    Cells are visited in random order and each is given to whichever region has
    the largest remaining quota. Region sample sizes are therefore reproduced
    exactly (up to the granularity of the last cell), while every glacier in a
    cell keeps its neighbours' label -- so spatial autocorrelation survives into
    the null instead of being destroyed by it.
    """
    blocks, block_index = np.unique(block_ids, return_inverse=True)
    block_sizes = np.bincount(block_index)
    quotas_obs = np.array([(codes == c).sum() for c in uniq], dtype=np.int64)

    out = np.empty(n_perm)
    n_blocks = len(blocks)
    for i in range(n_perm):
        order = rng.permutation(n_blocks)
        remaining = quotas_obs.astype(np.float64).copy()
        block_to_region = np.empty(n_blocks, dtype=np.int64)
        for b in order:
            r = int(np.argmax(remaining))
            block_to_region[b] = r
            remaining[r] -= block_sizes[b]
        perm_codes = uniq[block_to_region[block_index]]
        out[i], _ = regional_rhos(perm_codes, x, y, uniq)
    return out


def p_value(null: np.ndarray, observed: float) -> tuple[float, int, int]:
    finite = np.isfinite(null)
    n_fin = int(finite.sum())
    n_exceed = int((null[finite] >= observed).sum())
    return float((1 + n_exceed) / (1 + n_fin)), n_exceed, n_fin


def summarise(null: np.ndarray, observed: float, label: str) -> dict:
    p, n_exceed, n_fin = p_value(null, observed)
    fin = null[np.isfinite(null)]
    print(f"\n[a1.3] {label}")
    print(f"    observed spread = {observed:.4f}")
    print(f"    null median     = {np.median(fin):.4f}   95th = {np.percentile(fin, 95):.4f}"
          f"   99th = {np.percentile(fin, 99):.4f}   max = {fin.max():.4f}")
    print(f"    exceedances     = {n_exceed} / {n_fin}")
    print(f"    p               = {p:.5f}")
    return {
        "observed_spread": observed,
        "p_empirical": p,
        "n_exceedances": n_exceed,
        "n_permutations_finite": n_fin,
        "null_percentiles": {
            "1%": float(np.percentile(fin, 1)),
            "5%": float(np.percentile(fin, 5)),
            "50%": float(np.median(fin)),
            "95%": float(np.percentile(fin, 95)),
            "99%": float(np.percentile(fin, 99)),
            "max": float(fin.max()),
        },
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(MATCHED, low_memory=False)
    print(f"[a1.3] {MATCHED.name}: {len(df):,} rows")

    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_rate_pct_yr", "dmdtda", "glacier_region", "CenLat", "CenLon"])
    df = df[np.isfinite(df["frac_rate_pct_yr"]) & np.isfinite(df["dmdtda"])].copy()
    print(f"[a1.3] {len(df):,} glaciers with both fractional area rate and dmdtda")

    counts = df["glacier_region"].value_counts()
    keep = counts[counts >= MIN_GLACIERS_PER_REGION].index
    dropped = sorted(set(counts.index) - set(keep))
    df = df[df["glacier_region"].isin(keep)].copy()
    print(f"[a1.3] {len(keep)} regions at >= {MIN_GLACIERS_PER_REGION} glaciers "
          f"({len(df):,} glaciers); dropped {dropped or 'none'}")

    cat = pd.Categorical(df["glacier_region"])
    codes = cat.codes.astype(np.int32)
    names = list(cat.categories)
    uniq = np.unique(codes)

    x = df["frac_rate_pct_yr"].to_numpy(float)
    y = df["dmdtda"].to_numpy(float)

    observed, rho_by_code = regional_rhos(codes, x, y, uniq)
    rho_by_region = {names[c]: r for c, r in rho_by_code.items()}
    print("\n[a1.3] per-region Spearman rho(fractional area rate, dmdtda):")
    for region, rho in sorted(rho_by_region.items(), key=lambda kv: kv[1]):
        print(f"    {region:<28s} n={int((df.glacier_region == region).sum()):6d}  rho = {rho:+.4f}")
    print(f"    spread (max - min) = {observed:.4f}")

    block = (
        (np.floor(df["CenLat"] / BLOCK_DEG).astype(int).astype(str))
        + "_"
        + (np.floor(df["CenLon"] / BLOCK_DEG).astype(int).astype(str))
    ).to_numpy()
    n_blocks = len(np.unique(block))
    print(f"\n[a1.3] {n_blocks:,} spatial blocks at {BLOCK_DEG} deg "
          f"({len(df) / n_blocks:.1f} glaciers per block)")

    print(f"[a1.3] running {N_PERM:,} permutations under each null (seed {SEED}) ...")
    null_iid = iid_null(codes, x, y, uniq, rng, N_PERM)
    res_iid = summarise(null_iid, observed, "IID null (wp14's null, applied to the area-mass rho)")

    null_blk = blocked_null(block, codes, x, y, uniq, rng, N_PERM)
    res_blk = summarise(null_blk, observed, f"BLOCKED null ({BLOCK_DEG} deg cells)")

    published = json.loads((PAPER / "permutation_test_regions.json").read_text())

    summary = {
        "provenance": {
            "script": "scripts/stage_a/a1_3_exchangeability.py",
            "git_sha": git_sha(),
            "input_table": "glacier_outputs/paper/validation/hugonnet_matched.csv",
            "test_statistic": (
                "max - min over regions of Spearman rho("
                "retreat_rate_km2_per_year / db_area_km2 * 100, dmdtda)"
            ),
            "n_glaciers": int(len(df)),
            "n_regions": int(len(uniq)),
            "regions_dropped_below_min": dropped,
            "n_permutations": N_PERM,
            "seed": SEED,
            "block_degrees": BLOCK_DEG,
            "n_blocks": int(n_blocks),
        },
        "published_test_being_replaced": {
            "path": "glacier_outputs/paper/permutation_test_regions.json",
            "script": "scripts/wp14_permutation_regions.py",
            "statistic": "max - min over regions of Spearman rho(delta_ar1, frac_loss)",
            "contains_mass_balance_data": False,
            "observed_spread": published["observed_test_statistic"],
            "p_empirical": published["p_empirical"],
            "n_regions": published["n_regions"],
            "per_region_rho": published["observed_per_region_rho"],
        },
        "observed_per_region_rho": rho_by_region,
        "observed_spread": observed,
        "iid_null": res_iid,
        "blocked_null": res_blk,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
