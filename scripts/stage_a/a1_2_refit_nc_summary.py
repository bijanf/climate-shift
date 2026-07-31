#!/usr/bin/env python3
"""Stage A / A1.2 — refit the R3 multivariate model on the deduplicated table.

The abstract's claim that "ice-body size outweighs the local warming rate as a
predictor of area loss by a factor of twenty" (main_sciadv.tex:56-58, :213)
comes from ``glacier_outputs/paper/nc_paper_summary.json``. That file is
byte-identical to its pre-deduplication snapshot (md5 e0f875e8...), carries
``n = 68,132``, and predates the deduplication by ten weeks. The Methods
(main:341-344) state that all statistics were recomputed after the dedup.

This script recomputes the same model on the table the manuscript actually
describes -- ``global_results_combined.csv``, 48,285 deduplicated glaciers of
at least 1 km^2 -- using the same estimator the pipeline uses, and additionally
under the fractional response that SI Sect. S2 mandates. It writes a new file
rather than overwriting the stale one, so the audit trail survives.

Three specifications:

  S1  absolute   retreat_rate_km2_per_year   ~ warming + log_area + region + terminus
  S2  fractional retreat_rate / ice_area_1990 ~ (same)
  S3  fractional retreat_rate / db_area_km2   ~ (same)

S1 reproduces the manuscript's specification on the correct population. S2 and
S3 answer the question the manuscript asks in words -- whether *size* or
*warming* explains how fast a glacier shrinks -- without the km^2 yr^-1
response, in which a larger glacier loses more area almost by construction.

Output: glacier_outputs/stage_a/a1_2_nc_summary_refit.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glacier_toolkit.analyze.multivariate import (  # noqa: E402
    multivariate_regression,
    prepare_for_regression,
)
from glacier_toolkit.canonical import assert_unique  # noqa: E402

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "a1_2_nc_summary_refit.json"

STALE = PAPER / "nc_paper_summary.json"


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def build_predictors(prepped: pd.DataFrame) -> list[str]:
    """The predictor set run_nc_paper.py:165-180 assembles.

    run_nc_paper.py selects region dummies by the string test
    ``c.startswith("region_") and c != "region_id"``. On the current combined
    table that also matches ``region_source`` -- a string column added by
    refit_with_coverage_filter.py -- which crashes the float cast. The dummy
    list is therefore built from the actual region categories instead of by
    prefix, which is what the prefix test was meant to express.
    """
    regions = [c for c in prepped["glacier_region"].dropna().unique()]
    region_cols = [c for c in prepped.columns if c in {f"region_{r}" for r in regions}]
    string_terminus = {"terminus_type", "terminus_type_rgi"}
    terminus_cols = [
        c for c in prepped.columns if c.startswith("terminus_") and c not in string_terminus
    ]
    return ["warming_rate_c_per_decade", "log_area"] + sorted(region_cols) + terminus_cols


def ratio(result: dict) -> dict:
    """|beta(log_area)| / |beta(warming)| -- the abstract's 'factor of twenty'."""
    coefs = result.get("coefficients", {})
    b_area = coefs.get("log_area", {}).get("beta")
    b_warm = coefs.get("warming_rate_c_per_decade", {}).get("beta")
    if b_area is None or b_warm is None or b_warm == 0:
        return {"ratio": None}
    return {
        "beta_log_area": float(b_area),
        "se_log_area": float(coefs["log_area"].get("se", float("nan"))),
        "beta_warming": float(b_warm),
        "se_warming": float(coefs["warming_rate_c_per_decade"].get("se", float("nan"))),
        "ratio_abs": float(abs(b_area) / abs(b_warm)),
        "size_and_warming_same_sign": bool(b_area * b_warm > 0),
    }


def fit(df: pd.DataFrame, response: str, label: str) -> dict:
    prepped = prepare_for_regression(df)
    predictors = build_predictors(prepped)
    res = multivariate_regression(prepped, response, predictors, standardize=True)
    out = {
        "label": label,
        "response": response,
        "n": res.get("n"),
        "r_squared": res.get("r_squared"),
        **ratio(res),
        "coefficients": res.get("coefficients", {}),
    }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    assert_unique(df, context="a1_2 combined")

    n_all = len(df)
    n_ge1 = int((df["db_area_km2"] >= 1).sum())
    print(f"[a1.2] global_results_combined.csv: {n_all:,} glaciers, {n_ge1:,} at >= 1 km^2")
    print(f"[a1.2] regions: {df['glacier_region'].nunique()}")

    # Fractional responses. ice_area_1990 is the first-epoch classified area;
    # db_area_km2 is the inventory reference area. Both are reported so the
    # result cannot be an artefact of one normalisation.
    df = df.copy()
    for denom in ("ice_area_1990", "db_area_km2"):
        safe = df[denom].where(df[denom] > 0)
        df[f"frac_rate_per_{denom}"] = df["retreat_rate_km2_per_year"] / safe

    specs = [
        ("S1_absolute_manuscript_spec", "retreat_rate_km2_per_year"),
        ("S2_fractional_of_ice_area_1990", "frac_rate_per_ice_area_1990"),
        ("S3_fractional_of_db_area_km2", "frac_rate_per_db_area_km2"),
    ]

    fits = {}
    for label, response in specs:
        print(f"\n[a1.2] fitting {label}  (y = {response})")
        out = fit(df, response, label)
        fits[label] = out
        r = out.get("ratio_abs")
        print(f"        n = {out['n']:,}   R^2 = {out['r_squared']:.4f}")
        print(
            f"        beta(log_area) = {out.get('beta_log_area'):+.5f}   "
            f"beta(warming) = {out.get('beta_warming'):+.5f}"
        )
        print(f"        |size| / |warming| = {r:.2f}" if r else "        ratio undefined")

    stale = json.loads(STALE.read_text())
    stale_mv = stale["multivariate"]
    stale_ratio = abs(stale_mv["coefficients"]["log_area"]["beta"]) / abs(
        stale_mv["coefficients"]["warming_rate_c_per_decade"]["beta"]
    )

    summary = {
        "provenance": {
            "script": "scripts/stage_a/a1_2_refit_nc_summary.py",
            "git_sha": git_sha(),
            "input_table": "glacier_outputs/paper/global_results_combined.csv",
            "n_input_rows": n_all,
            "n_ge_1km2": n_ge1,
        },
        "stale_file_being_replaced": {
            "path": "glacier_outputs/paper/nc_paper_summary.json",
            "n_glaciers_total": stale["n_glaciers_total"],
            "multivariate_n": stale_mv["n"],
            "multivariate_r_squared": stale_mv["r_squared"],
            "beta_log_area": stale_mv["coefficients"]["log_area"]["beta"],
            "beta_warming": stale_mv["coefficients"]["warming_rate_c_per_decade"]["beta"],
            "ratio_abs": stale_ratio,
            "note": (
                "byte-identical to glacier_outputs/paper_prededup_2026-07-28/"
                "nc_paper_summary.json; mtime 2026-05-12, ten weeks before the "
                "deduplication the Methods say all statistics were recomputed after"
            ),
        },
        "refits": fits,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, default=float))

    print("\n" + "=" * 74)
    print(f"  manuscript claim (main:56-58, :213)      size beats warming by ~22")
    print(f"  stale file ratio    (n = {stale_mv['n']:,})          {stale_ratio:.2f}")
    for label, _ in specs:
        r = fits[label].get("ratio_abs")
        n = fits[label]["n"]
        print(f"  {label:<38s} (n = {n:,})  {r:.2f}" if r else f"  {label}: undefined")
    print("=" * 74)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
