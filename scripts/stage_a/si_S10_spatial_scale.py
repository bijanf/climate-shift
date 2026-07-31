#!/usr/bin/env python3
"""SI Sect. S10 — independent recomputation of the spatial-scale ladder.

The ladder (pooled -> region-demeaned -> 10-degree-cell-demeaned ->
2-degree-cell-demeaned rank correlation between the fractional area-change
rate and the specific mass balance) is the central quantitative claim of
main_sciadv_v2.tex.  Its archived source is
``glacier_outputs/stage_a/verify_A2.1_incremental_r2_1.json`` (block
``demeaned_association``).  That block is the output of a verifier whose
shipped .py no longer contains the code that produced it, so this script
recomputes the ladder from the matched table directly, under both demeaning
conventions, and reports the numbers in R^2 as well as rho form.

Nothing here is new science.  It exists so that every number quoted in SI
Sect. S10 has a script in the tree that regenerates it.

Output: glacier_outputs/stage_a/si_S10_spatial_scale.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
MATCHED = ROOT / "glacier_outputs" / "paper" / "validation" / "hugonnet_matched.csv"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "si_S10_spatial_scale.json"


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def demean(v: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Subtract the group mean of ``g`` from ``v``."""
    s = pd.Series(v)
    return (s - s.groupby(pd.Series(g)).transform("mean")).to_numpy()


def between_share(v: np.ndarray, g: np.ndarray) -> float:
    """Share of the total variance of ``v`` carried by the group means."""
    s = pd.Series(v)
    grp = s.groupby(pd.Series(g))
    within = (s - grp.transform("mean")).to_numpy()
    return float(1.0 - np.var(within) / np.var(v))


def ladder(x: np.ndarray, y: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    out = {
        "pooled": {
            "n": int(len(x)),
            "spearman": float(spearmanr(x, y).statistic),
            "pearson": float(pearsonr(x, y).statistic),
            "pearson_r2": float(pearsonr(x, y).statistic ** 2),
        }
    }
    for name, g in groups.items():
        xd, yd = demean(x, g), demean(y, g)
        # convention A: demean the values, then rank-correlate
        rho_values = float(spearmanr(xd, yd).statistic)
        # convention B: rank globally, then demean the ranks, then correlate
        rx, ry = rankdata(x), rankdata(y)
        rho_ranks = float(pearsonr(demean(rx, g), demean(ry, g)).statistic)
        r = float(pearsonr(xd, yd).statistic)
        out[name] = {
            "n_groups": int(pd.Series(g).nunique()),
            "spearman_demeaned_values": rho_values,
            "spearman_demeaned_ranks": rho_ranks,
            "pearson_demeaned": r,
            "pearson_demeaned_r2": r * r,
            "between_share_of_dmdtda_variance": between_share(y, g),
            "between_share_of_frac_rate_variance": between_share(x, g),
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MATCHED, low_memory=False)
    n_rows = len(df)

    denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
    df["frac_rate_pct_yr"] = df["retreat_rate_km2_per_year"] / denom * 100.0
    df = df.dropna(subset=["frac_rate_pct_yr", "dmdtda", "glacier_region", "CenLat", "CenLon"])
    df = df[np.isfinite(df["frac_rate_pct_yr"]) & np.isfinite(df["dmdtda"])].copy()

    for s in (2, 10):
        df[f"cell{s}"] = (
            np.floor(df["CenLat"] / s).astype(int).astype(str)
            + "_"
            + np.floor(df["CenLon"] / s).astype(int).astype(str)
        )

    x = df["frac_rate_pct_yr"].to_numpy(float)
    y = df["dmdtda"].to_numpy(float)
    groups = {
        "region": df["glacier_region"].to_numpy(),
        "cell10": df["cell10"].to_numpy(),
        "cell2": df["cell2"].to_numpy(),
    }
    full = ladder(x, y, groups)

    # the archived verifier dropped 8 glaciers carrying a -9 sentinel in lmax_m
    sub = df[df["lmax_m"] != -9.0].copy()
    xs = sub["frac_rate_pct_yr"].to_numpy(float)
    ys = sub["dmdtda"].to_numpy(float)
    gsub = {
        "region": sub["glacier_region"].to_numpy(),
        "cell10": sub["cell10"].to_numpy(),
        "cell2": sub["cell2"].to_numpy(),
    }
    excl = ladder(xs, ys, gsub)

    # group-size diagnostics: singleton groups contribute exactly zero to a
    # demeaned correlation, so report how many there are.
    sizes = {
        name: pd.Series(g).value_counts()
        for name, g in groups.items()
    }
    size_diag = {
        name: {
            "n_groups": int(len(s)),
            "n_singletons": int((s == 1).sum()),
            "share_of_glaciers_in_singletons": float((s[s == 1].sum()) / len(x)),
            "median_group_size": float(s.median()),
        }
        for name, s in sizes.items()
    }

    payload = {
        "provenance": {
            "script": "scripts/stage_a/si_S10_spatial_scale.py",
            "git_sha": git_sha(),
            "input_table": "glacier_outputs/paper/validation/hugonnet_matched.csv",
            "rows_in_file": int(n_rows),
            "response": "dmdtda (specific mass balance, m w.e. yr^-1, Hugonnet 2000-2020)",
            "predictor": "retreat_rate_km2_per_year / db_area_km2 * 100 (% yr^-1)",
            "cells": "floor(CenLat/s)_floor(CenLon/s), s in {2, 10} degrees",
            "compares_against": (
                "glacier_outputs/stage_a/verify_A2.1_incremental_r2_1.json"
                " -> demeaned_association"
            ),
        },
        "all_matched_finite": full,
        "excluding_lmax_sentinel": excl,
        "group_size_diagnostics": size_diag,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, default=float))

    print(f"n = {full['pooled']['n']:,}  pooled rho = {full['pooled']['spearman']:.4f}")
    for k in ("region", "cell10", "cell2"):
        b = full[k]
        print(
            f"  {k:>7s}  groups = {b['n_groups']:>5d}  "
            f"rho_dem(values) = {b['spearman_demeaned_values']:.4f}  "
            f"rho_dem(ranks) = {b['spearman_demeaned_ranks']:.4f}  "
            f"R2_dem = {b['pearson_demeaned_r2']:.4f}  "
            f"between = {b['between_share_of_dmdtda_variance']:.4f}"
        )
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
