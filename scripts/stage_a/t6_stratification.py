#!/usr/bin/env python3
"""Stage A / T6 — silent recoding and missing stratification.

Four checks, each of which asks whether a stratum the manuscript relies on is
the stratum the code actually built.

T6.1  ``terminus_type_rgi`` is NaN for 47% of the analysis population and every
      one of those glaciers carries ``terminus_type == "land"``. Locate the
      recoding in the code, count it, and refit the A1.2 multivariate model
      under encodings that do and do not hide the unknown category.

T6.2  ``surge_type`` is carried in the GLIMS per-region tables for 100% of the
      population and is never read by any analysis script. Count the flagged
      glaciers, locate the provenance of the asserted "731 High Mountain Asia"
      figure, and recompute the headline area-mass rank correlation with
      surge-type glaciers removed.

T6.3  Marine-terminating glaciers are asserted to lose classified area about
      twice as fast at the same specific mass balance. Fit the interaction,
      pooled and with region fixed effects.

T6.4  SI S6's debris proxy (``scripts/si_supporting_analyses.py:141``) is
      asserted to remove zero High Mountain Asia glaciers. Verify, and report
      which regions it does remove.

Read-only. Writes glacier_outputs/stage_a/t6_stratification.json.
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from glacier_toolkit.analyze.multivariate import (  # noqa: E402
    multivariate_regression,
    prepare_for_regression,
)

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "t6_stratification.json"

COMBINED = PAPER / "global_results_combined.csv"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"
RGI_STATS = ROOT / "glacier_data" / "hugonnet" / "rgi62_stats.csv"

HMA = ["Central Asia", "South Asia West", "South Asia East"]
SURGE_CODES = (1, 2, 3)  # GLIMS/RGI: 1 possible, 2 probable, 3 observed; 0 none, 9 n/a
RNG_SEED = 20260731
N_BOOT = 2000


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def p(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- loaders ----
def load_glims_meta() -> tuple[pd.DataFrame, dict]:
    """One row per glac_id with GLIMS surge_type / term_type.

    The per-region annual tables carry the full GLIMS attribute block. A glacier
    can appear in more than one region file (that is what the deduplication
    fixed), so resolve conflicts explicitly rather than silently: surge_type
    takes the maximum code present, term_type takes the first non-9 value.
    """
    frames = []
    for path in sorted(glob.glob(str(PAPER / "global_areas_region_*.csv"))):
        parts = []
        for chunk in pd.read_csv(
            path, usecols=["glac_id", "surge_type", "term_type"], chunksize=2_000_000,
            low_memory=False,
        ):
            parts.append(chunk.drop_duplicates("glac_id"))
        d = pd.concat(parts).drop_duplicates("glac_id")
        d["region_file"] = os.path.basename(path)[-6:-4]
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)

    nun = raw.groupby("glac_id")[["surge_type", "term_type"]].nunique()
    conflicts = {
        "n_rows_across_region_files": int(len(raw)),
        "n_unique_glac_id": int(raw["glac_id"].nunique()),
        "n_glaciers_conflicting_surge_type": int((nun["surge_type"] > 1).sum()),
        "n_glaciers_conflicting_term_type": int((nun["term_type"] > 1).sum()),
    }

    surge = raw.groupby("glac_id")["surge_type"].max()

    def first_known(s: pd.Series):
        known = s[s != 9]
        return known.iloc[0] if len(known) else 9

    term = raw.groupby("glac_id")["term_type"].apply(first_known)
    meta = pd.concat([surge, term], axis=1).reset_index()
    return meta, {"raw": raw, "conflicts": conflicts}


def load_population() -> pd.DataFrame:
    return pd.read_csv(COMBINED, low_memory=False)


def load_matched() -> pd.DataFrame:
    m = pd.read_csv(MATCHED, low_memory=False)
    denom = m["db_area_km2"].where(m["db_area_km2"] > 0)
    m["frac_area_pct_yr"] = m["retreat_rate_km2_per_year"] / denom * 100.0
    m = m.dropna(subset=["frac_area_pct_yr", "dmdtda"])
    m = m[np.isfinite(m["frac_area_pct_yr"]) & np.isfinite(m["dmdtda"])].copy()
    return m


# ------------------------------------------------------------- statistics ----
def rho_r2(x: np.ndarray, y: np.ndarray) -> dict:
    r, _ = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    return {"n": int(len(x)), "pearson_r": float(r), "spearman_rho": float(rho),
            "r_squared": float(r * r)}


def boot_rho_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = RNG_SEED):
    rng = np.random.default_rng(seed)
    n = len(x)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = stats.spearmanr(x[idx], y[idx])[0]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def boot_rho_diff(x: np.ndarray, y: np.ndarray, keep: np.ndarray,
                  n_boot: int = N_BOOT, seed: int = RNG_SEED) -> dict:
    """Bootstrap rho(all) - rho(subset) on the same resampled glaciers."""
    rng = np.random.default_rng(seed)
    n = len(x)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb, kb = x[idx], y[idx], keep[idx]
        if kb.sum() < 50:
            diffs[b] = np.nan
            continue
        diffs[b] = stats.spearmanr(xb, yb)[0] - stats.spearmanr(xb[kb], yb[kb])[0]
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"mean_diff": float(diffs.mean()), "ci95": [float(lo), float(hi)],
            "n_boot_used": int(len(diffs))}


def ols(df: pd.DataFrame, y: str, preds: list[str]) -> dict:
    """Unstandardised OLS with HC1 standard errors — for the interaction test."""
    clean = df[[y] + preds].replace([np.inf, -np.inf], np.nan).dropna()
    X = np.column_stack([np.ones(len(clean))] + [clean[c].to_numpy(float) for c in preds])
    yv = clean[y].to_numpy(float)
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ yv
    resid = yv - X @ beta
    n, k = X.shape
    meat = (X * (resid ** 2)[:, None]).T @ X
    cov = xtx_inv @ meat @ xtx_inv * (n / (n - k))  # HC1
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tvals), n - k))
    names = ["(intercept)"] + preds
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    return {
        "n": int(n),
        "r_squared": float(1 - (resid ** 2).sum() / ss_tot) if ss_tot > 0 else None,
        "coefficients": {
            nm: {"beta": float(b), "se_hc1": float(s), "t": float(t), "p": float(pp)}
            for nm, b, s, t, pp in zip(names, beta, se, tvals, pvals)
        },
    }


# --------------------------------------------------------------- T6.1 --------
def t6_1_terminus(df: pd.DataFrame, meta: pd.DataFrame) -> dict:
    p("\n" + "=" * 78)
    p("T6.1  terminus_type_rgi NaN -> 'land'")
    p("=" * 78)

    quotes = [
        {
            "file": "glacier_toolkit/acquire/rgi_stats.py",
            "lines": "86-90",
            "code": (
                'def simplify_terminus_type(rgi_terminus_type):\n'
                '    """Map an RGI TerminusType string to \'land\' / \'marine\' / \'lake\'."""\n'
                "    if pd.isna(rgi_terminus_type):\n"
                '        return "land"\n'
                '    return TERMINUS_MAP.get(str(rgi_terminus_type).strip(), "land")'
            ),
            "what_it_does": (
                "NaN -> 'land'; any unrecognised string -> 'land' via the dict default. "
                "Applied at rgi_stats.py:173 to the RGI slim table."
            ),
        },
        {
            "file": "glacier_toolkit/acquire/rgi_stats.py",
            "lines": "44-52",
            "code": 'TERMINUS_MAP = {... "Unknown": "land",  # conservative default}',
            "what_it_does": "RGI's explicit 'Unknown' terminus class is also mapped to land.",
        },
        {
            "file": "glacier_toolkit/pipelines/run_global.py",
            "lines": "180",
            "code": '"terminus_type": "land",  # placeholder; refine later',
            "what_it_does": (
                "Every glacier is SEEDED as land before the RGI join. This is the "
                "line that actually produces the 47% recode: the left join at "
                "rgi_stats.py:184-191 leaves terminus_type_rgi NaN for glaciers with "
                "no RGI link, rgi_stats.py:203 then sets rgi_has_value=False, so no "
                "overwrite happens and the placeholder survives into the analysis "
                "table indistinguishable from an RGI-confirmed 'land'."
            ),
        },
        {
            "file": "glacier_toolkit/acquire/rgi_stats.py",
            "lines": "198-210",
            "code": (
                'rgi_has_value = merged["terminus_type_rgi"].notna()\n'
                'default_placeholder = (merged["terminus_type"] == "land") | merged["terminus_type"].isna()\n'
                "to_overwrite = rgi_has_value & default_placeholder\n"
                'merged.loc[to_overwrite, "terminus_type"] = merged.loc[to_overwrite, "terminus_type_rgi"]'
            ),
            "what_it_does": "No RGI value -> keep the 'land' placeholder. No unknown state is ever recorded.",
        },
        {
            "file": "glacier_toolkit/analyze/sensitivity.py",
            "lines": "106",
            "code": '"terminus_type": glacier.get("terminus_type", "land"),',
            "what_it_does": "A third independent default-to-land, in the sensitivity pipeline.",
        },
        {
            "file": "glacier_toolkit/analyze/multivariate.py",
            "lines": "274-277",
            "code": (
                'out["terminus_land"] = (out[terminus_col] == "land").astype(float)\n'
                'out["terminus_marine"] = (out[terminus_col] == "marine").astype(float)\n'
                "# 'lake' is the reference (both 0)"
            ),
            "what_it_does": (
                "Two dummies with lake as the omitted reference. Because the recode "
                "has already happened, terminus_land = 1 for every unknown glacier."
            ),
        },
    ]

    n = len(df)
    nan_rgi = df["terminus_type_rgi"].isna()
    counts = {
        "n_population": int(n),
        "n_terminus_type_rgi_nan": int(nan_rgi.sum()),
        "pct_terminus_type_rgi_nan": float(100 * nan_rgi.mean()),
        "n_rgi_id_nan": int(df["rgi_id"].isna().sum()),
        "nan_rgi_and_no_rgi_link_identical": bool((nan_rgi == df["rgi_id"].isna()).all()),
        "terminus_type_value_counts": {
            str(k): int(v) for k, v in df["terminus_type"].value_counts(dropna=False).items()
        },
        "terminus_type_rgi_value_counts": {
            str(k): int(v)
            for k, v in df["terminus_type_rgi"].value_counts(dropna=False).items()
        },
        "n_nan_rgi_coded_land": int((nan_rgi & (df["terminus_type"] == "land")).sum()),
        "all_nan_rgi_coded_land": bool((df.loc[nan_rgi, "terminus_type"] == "land").all()),
        "terminus_dummy_reference_category": "lake",
        "n_in_reference_category_lake": int((df["terminus_type"] == "lake").sum()),
    }
    p(f"  population                       {counts['n_population']:,}")
    p(f"  terminus_type_rgi is NaN         {counts['n_terminus_type_rgi_nan']:,} "
      f"({counts['pct_terminus_type_rgi_nan']:.2f}%)")
    p(f"  ... all carrying terminus_type='land'  {counts['all_nan_rgi_coded_land']}")
    p(f"  reference category for the dummies is 'lake', n = "
      f"{counts['n_in_reference_category_lake']}")

    # What does GLIMS say about the silently recoded glaciers?
    j = df.merge(meta, on="glac_id", how="left")
    glims_map = {0: "land", 1: "marine", 2: "lake", 9: "unknown"}
    j["glims_term"] = j["term_type"].map(glims_map).fillna("absent")
    sub = j[j["terminus_type_rgi"].isna()]
    glims_check = {
        "glims_term_type_available_for_all": bool(j["term_type"].notna().all()),
        "among_silently_recoded": {
            k: int(v) for k, v in sub["glims_term"].value_counts().items()
        },
        "n_recoded_land_but_GLIMS_says_marine": int((sub["glims_term"] == "marine").sum()),
        "n_recoded_land_and_GLIMS_confirms_land": int((sub["glims_term"] == "land").sum()),
        "n_recoded_land_and_GLIMS_also_unknown": int((sub["glims_term"] == "unknown").sum()),
        "crosstab_glims_vs_rgi": (
            pd.crosstab(j["glims_term"], j["terminus_type_rgi"].fillna("NaN"))
            .astype(int).to_dict()
        ),
    }
    p(f"  GLIMS term_type present for every glacier: "
      f"{glims_check['glims_term_type_available_for_all']}")
    p(f"  of the {counts['n_terminus_type_rgi_nan']:,} silently recoded: "
      f"{glims_check['n_recoded_land_and_GLIMS_confirms_land']:,} GLIMS-confirmed land, "
      f"{glims_check['n_recoded_land_but_GLIMS_says_marine']:,} GLIMS-flagged MARINE, "
      f"{glims_check['n_recoded_land_and_GLIMS_also_unknown']:,} GLIMS-unknown")

    by_region = (
        j.assign(unknown=j["terminus_type_rgi"].isna())
        .groupby("glacier_region")["unknown"].agg(["size", "sum", "mean"])
        .rename(columns={"size": "n", "sum": "n_unknown", "mean": "frac_unknown"})
    )
    by_region["frac_unknown"] = by_region["frac_unknown"].astype(float)
    p("\n  silent-recode rate by region:")
    for reg, r in by_region.sort_values("frac_unknown", ascending=False).iterrows():
        p(f"    {reg:<26s} {int(r['n_unknown']):>6,} / {int(r['n']):>6,}"
          f"  = {100 * r['frac_unknown']:5.1f}%")

    # ---- how much marine terminus does the recode actually hide? ----
    # Benchmark: RGI v6's own marine fraction among >= 1 km^2 glaciers in each
    # O1 region. Applied to the unknown count it gives the expected number of
    # marine-terminating glaciers now sitting in terminus_land.
    rgi = pd.read_csv(RGI_STATS, low_memory=False)
    rgi["o1"] = rgi["RGIId"].str.slice(6, 8).astype(int)
    big = rgi[rgi["Area"] >= 1.0]
    base = (
        big.assign(marine=(big["TerminusType"].isin(
            ["Marine-terminating", "Shelf-terminating"])).astype(float))
        .groupby("o1")["marine"].agg(["mean", "size"])
    )
    rows = []
    for reg, r in by_region.iterrows():
        rid = int(j.loc[j["glacier_region"] == reg, "region_id"].iloc[0])
        if rid not in base.index:
            continue
        rate = float(base.loc[rid, "mean"])
        n_unknown = int(r["n_unknown"])
        obs_marine = int((j.loc[j["glacier_region"] == reg, "terminus_type"] == "marine").sum())
        rows.append({
            "glacier_region": reg, "rgi_o1_region": rid, "n": int(r["n"]),
            "n_silently_recoded_to_land": n_unknown,
            "frac_silently_recoded": float(r["frac_unknown"]),
            "rgi_marine_base_rate_ge1km2": rate,
            "n_rgi_glaciers_ge1km2_in_region": int(base.loc[rid, "size"]),
            "marine_in_our_table": obs_marine,
            "expected_marine_hidden_in_land": rate * n_unknown,
        })
    hidden = pd.DataFrame(rows).sort_values("expected_marine_hidden_in_land", ascending=False)
    tot_hidden = float(hidden["expected_marine_hidden_in_land"].sum())
    p("\n  marine terminus hidden by the recode (RGI >= 1 km^2 base rate x n unknown):")
    for _, r in hidden.iterrows():
        if r["expected_marine_hidden_in_land"] >= 1:
            p(f"    {r['glacier_region']:<26s} base rate "
              f"{100 * r['rgi_marine_base_rate_ge1km2']:5.1f}%  x {int(r['n_silently_recoded_to_land']):>6,}"
              f" unknown = {r['expected_marine_hidden_in_land']:7.1f} expected marine "
              f"(table records {int(r['marine_in_our_table']):>4,})")
    p(f"    TOTAL expected marine-terminating glaciers coded 'land': {tot_hidden:.0f}, "
      f"against {int((j['terminus_type'] == 'marine').sum()):,} recorded as marine "
      f"-> the marine stratum is understated by a factor of about "
      f"{(tot_hidden + (j['terminus_type'] == 'marine').sum()) / max(1, (j['terminus_type'] == 'marine').sum()):.1f}")
    hidden_summary = {
        "per_region": hidden.to_dict(orient="records"),
        "total_expected_marine_coded_land": tot_hidden,
        "n_recorded_marine": int((j["terminus_type"] == "marine").sum()),
        "implied_understatement_factor": float(
            (tot_hidden + (j["terminus_type"] == "marine").sum())
            / max(1, (j["terminus_type"] == "marine").sum())),
        "method": (
            "RGI v6 marine+shelf fraction among glaciers >= 1 km^2 in the same O1 "
            "region, multiplied by the number of glaciers in that region whose "
            "terminus was silently recoded. An estimate, not a count."),
    }

    # ---- refit the A1.2 multivariate model under four terminus encodings ----
    d = df.copy()
    safe = d["db_area_km2"].where(d["db_area_km2"] > 0)
    d["frac_rate_per_db_area_km2"] = d["retreat_rate_km2_per_year"] / safe
    d = d.merge(meta, on="glac_id", how="left")
    d["glims_term"] = d["term_type"].map(glims_map).fillna("unknown")

    # Encoding B: unknown as its own category
    d["terminus_B"] = d["terminus_type"].where(~d["terminus_type_rgi"].isna(), "unknown")
    # Encoding D: fill the unknowns with GLIMS where GLIMS knows
    d["terminus_D"] = d["terminus_B"]
    fillable = (d["terminus_B"] == "unknown") & d["glims_term"].isin(["land", "marine", "lake"])
    d.loc[fillable, "terminus_D"] = d.loc[fillable, "glims_term"]

    def fit_spec(frame: pd.DataFrame, terminus_col: str, response: str, label: str,
                 extra_dummies: list[str] | None = None) -> dict:
        prepped = prepare_for_regression(frame, terminus_col=terminus_col)
        if extra_dummies:
            for c in extra_dummies:
                prepped[c] = (frame[terminus_col] == c.replace("terminus_", "")).astype(float)
        regions = list(prepped["glacier_region"].dropna().unique())
        region_cols = sorted(c for c in prepped.columns if c in {f"region_{r}" for r in regions})
        term_cols = ["terminus_land", "terminus_marine"] + (extra_dummies or [])
        preds = ["warming_rate_c_per_decade", "log_area"] + region_cols + term_cols
        res = multivariate_regression(prepped, response, preds, standardize=True)
        c = res.get("coefficients", {})
        out = {
            "label": label, "terminus_column": terminus_col, "response": response,
            "n": res.get("n"), "r_squared": res.get("r_squared"),
            "terminus_coefficients": {
                k: {kk: (None if vv is None else float(vv)) for kk, vv in c[k].items()}
                for k in term_cols if k in c
            },
            "beta_log_area": float(c["log_area"]["beta"]) if "log_area" in c else None,
            "beta_warming": (
                float(c["warming_rate_c_per_decade"]["beta"])
                if "warming_rate_c_per_decade" in c else None
            ),
        }
        if out["beta_log_area"] is not None and out["beta_warming"]:
            out["ratio_size_over_warming"] = abs(out["beta_log_area"] / out["beta_warming"])
        return out

    refits = {}
    for response, tag in [
        ("retreat_rate_km2_per_year", "S1_absolute"),
        ("frac_rate_per_db_area_km2", "S3_fractional"),
    ]:
        refits[f"{tag}_A_as_published"] = fit_spec(
            d, "terminus_type", response, f"{tag} / A: unknown silently = land")
        refits[f"{tag}_B_unknown_own_dummy"] = fit_spec(
            d, "terminus_B", response, f"{tag} / B: unknown its own dummy",
            extra_dummies=["terminus_unknown"])
        refits[f"{tag}_C_rgi_linked_only"] = fit_spec(
            d[d["terminus_type_rgi"].notna()], "terminus_type", response,
            f"{tag} / C: RGI-linked glaciers only")
        refits[f"{tag}_D_glims_backfilled"] = fit_spec(
            d, "terminus_D", response, f"{tag} / D: GLIMS backfill, rest unknown",
            extra_dummies=["terminus_unknown"])

    p("\n  multivariate refits (standardised betas, A1.2 predictor set):")
    for k, v in refits.items():
        tl = v["terminus_coefficients"].get("terminus_land", {})
        tm = v["terminus_coefficients"].get("terminus_marine", {})
        tu = v["terminus_coefficients"].get("terminus_unknown", {})
        p(f"    {v['label']:<46s} n={v['n']:>6,} R2={v['r_squared']:.4f} "
          f"b_land={tl.get('beta', float('nan')):+.4f} "
          f"b_marine={tm.get('beta', float('nan')):+.4f}"
          + (f" b_unk={tu['beta']:+.4f}" if tu else ""))

    return {
        "code_quotes": quotes,
        "counts": counts,
        "glims_cross_check": glims_check,
        "by_region": by_region.reset_index().to_dict(orient="records"),
        "hidden_marine_estimate": hidden_summary,
        "multivariate_refits": refits,
    }


# --------------------------------------------------------------- T6.2 --------
def t6_2_surge(df: pd.DataFrame, meta: pd.DataFrame, raw_meta: pd.DataFrame,
               matched: pd.DataFrame) -> dict:
    p("\n" + "=" * 78)
    p("T6.2  surge_type")
    p("=" * 78)

    used = subprocess.run(
        ["git", "-C", str(ROOT), "grep", "-ril", "surge", "--", "*.py"],
        capture_output=True, text=True).stdout.split()
    code_use = {
        "files_mentioning_surge_in_tracked_python": used,
        "files_reading_the_surge_type_column": [
            f for f in used
            if "surge_type" in (ROOT / f).read_text(errors="ignore")
        ],
        "mentions_in_manuscript_tex": int(
            subprocess.run(["grep", "-ci", "surge", str(ROOT / "paper/main_sciadv.tex")],
                           capture_output=True, text=True).stdout.strip() or 0),
    }
    p(f"  tracked .py files that read the surge_type column: "
      f"{code_use['files_reading_the_surge_type_column'] or 'NONE'}")
    p(f"  occurrences of 'surge' in paper/main_sciadv.tex: "
      f"{code_use['mentions_in_manuscript_tex']}")

    j = df.merge(meta, on="glac_id", how="left")
    j["is_surge"] = j["surge_type"].isin(SURGE_CODES)

    # Provenance of the asserted 731.
    hma_files = {"13", "14", "15"}
    rawh = raw_meta[raw_meta["region_file"].astype(str).str.zfill(2).isin(hma_files)]
    prov = {
        "asserted_value": 731,
        "hma_region_file_rows_flagged_surge": int(rawh["surge_type"].isin(SURGE_CODES).sum()),
        "hma_unique_glaciers_flagged_surge_before_1km2_filter": int(
            rawh.loc[rawh["surge_type"].isin(SURGE_CODES), "glac_id"].nunique()),
        "hma_region_file_rows_total": int(len(rawh)),
        "hma_unique_glaciers_total": int(rawh["glac_id"].nunique()),
        "hma_flagged_in_analysis_population": int(
            j.loc[j["glacier_region"].isin(HMA), "is_surge"].sum()),
    }
    p(f"\n  asserted 731 HMA surge-type glaciers")
    p(f"    region-file ROWS in 13/14/15 with surge_type in (1,2,3):   "
      f"{prov['hma_region_file_rows_flagged_surge']:,}   <-- this is the 731")
    p(f"    UNIQUE glaciers behind those rows:                          "
      f"{prov['hma_unique_glaciers_flagged_surge_before_1km2_filter']:,}")
    p(f"    in the 48,285 deduplicated >= 1 km^2 population:            "
      f"{prov['hma_flagged_in_analysis_population']:,}")

    counts = {
        "glims_surge_type_value_counts_population": {
            str(k): int(v) for k, v in j["surge_type"].value_counts(dropna=False).items()},
        "n_flagged_global": int(j["is_surge"].sum()),
        "pct_flagged_global": float(100 * j["is_surge"].mean()),
        "n_flagged_hma": int(j.loc[j["glacier_region"].isin(HMA), "is_surge"].sum()),
        "by_region": {
            str(k): int(v) for k, v in
            j.groupby("glacier_region")["is_surge"].sum().sort_values(ascending=False).items()},
        "by_region_pct": {
            str(k): float(100 * v) for k, v in
            j.groupby("glacier_region")["is_surge"].mean().sort_values(ascending=False).items()},
    }
    p(f"\n  GLIMS surge flags in the analysis population: "
      f"{counts['n_flagged_global']:,} ({counts['pct_flagged_global']:.2f}%)")
    for reg, nrg in counts["by_region"].items():
        if nrg:
            p(f"    {reg:<26s} {nrg:>4,}  ({counts['by_region_pct'][reg]:.1f}%)")

    # RGI's own Surging field, for contrast.
    rgi = pd.read_csv(RGI_STATS, low_memory=False)[["RGIId", "Surging"]]
    jr = j.merge(rgi, left_on="rgi_id", right_on="RGIId", how="left")
    rgi_view = {
        "rgi_Surging_value_counts": {
            str(k): int(v) for k, v in jr["Surging"].value_counts(dropna=False).items()},
        "n_rgi_flagged": int(jr["Surging"].isin(SURGE_CODES).sum()),
        "n_rgi_not_assigned_code9": int((jr["Surging"] == 9).sum()),
        "n_rgi_absent_no_link": int(jr["Surging"].isna().sum()),
        "note": (
            "RGI's Surging column is unusable here: it is NaN for the 47% with no RGI "
            "link and code 9 ('not assigned') for most of the rest. GLIMS surge_type is "
            "populated for 100% of the population and is the field to use."),
    }
    p(f"\n  RGI 'Surging' field: {rgi_view['n_rgi_flagged']:,} flagged, "
      f"{rgi_view['n_rgi_not_assigned_code9']:,} 'not assigned', "
      f"{rgi_view['n_rgi_absent_no_link']:,} no RGI link")

    # ---- headline rho with surge-type glaciers removed ----
    mm = matched.merge(meta, on="glac_id", how="left")
    mm["is_surge"] = mm["surge_type"].isin(SURGE_CODES)
    x = mm["frac_area_pct_yr"].to_numpy(float)
    y = mm["dmdtda"].to_numpy(float)
    keep = (~mm["is_surge"]).to_numpy(bool)

    full = rho_r2(x, y)
    full["ci95_rho"] = list(boot_rho_ci(x, y))
    nosurge = rho_r2(x[keep], y[keep])
    nosurge["ci95_rho"] = list(boot_rho_ci(x[keep], y[keep], seed=RNG_SEED + 1))
    surge_only = rho_r2(x[~keep], y[~keep]) if (~keep).sum() >= 50 else {"n": int((~keep).sum())}
    diff = boot_rho_diff(x, y, keep)

    headline = {
        "n_surge_in_matched_set": int(mm["is_surge"].sum()),
        "pct_surge_in_matched_set": float(100 * mm["is_surge"].mean()),
        "all_matched": full,
        "surge_excluded": nosurge,
        "surge_only": surge_only,
        "paired_bootstrap_rho_all_minus_rho_nosurge": diff,
        "hma_only_all": rho_r2(
            *[a[mm["glacier_region"].isin(HMA).to_numpy()] for a in (x, y)]),
        "hma_only_surge_excluded": rho_r2(
            *[a[(mm["glacier_region"].isin(HMA) & ~mm["is_surge"]).to_numpy()] for a in (x, y)]),
    }
    p(f"\n  headline area-mass rank correlation")
    p(f"    all matched         n={full['n']:,}  rho={full['spearman_rho']:+.4f}  "
      f"R2={full['r_squared']:.4f}")
    p(f"    surge excluded      n={nosurge['n']:,}  rho={nosurge['spearman_rho']:+.4f}  "
      f"R2={nosurge['r_squared']:.4f}")
    if "spearman_rho" in surge_only:
        p(f"    surge-type ONLY     n={surge_only['n']:,}  "
          f"rho={surge_only['spearman_rho']:+.4f}  R2={surge_only['r_squared']:.4f}")
    p(f"    paired bootstrap difference rho(all) - rho(no surge) = "
      f"{diff['mean_diff']:+.5f}  95% CI [{diff['ci95'][0]:+.5f}, {diff['ci95'][1]:+.5f}]")

    return {"code_use": code_use, "provenance_of_731": prov, "counts": counts,
            "rgi_surging_field": rgi_view, "headline_rho": headline}


# --------------------------------------------------------------- T6.3 --------
def t6_3_marine(matched: pd.DataFrame, meta: pd.DataFrame) -> dict:
    p("\n" + "=" * 78)
    p("T6.3  marine-terminating x specific mass balance interaction")
    p("=" * 78)

    m = matched.merge(meta, on="glac_id", how="left").copy()
    m["marine"] = (m["terminus_type_rgi"] == "marine").astype(float)
    m["lake"] = (m["terminus_type_rgi"] == "lake").astype(float)
    m["dmdtda_x_marine"] = m["dmdtda"] * m["marine"]
    m["dmdtda_x_lake"] = m["dmdtda"] * m["lake"]

    strata = {
        "n_land": int((m["terminus_type_rgi"] == "land").sum()),
        "n_marine": int(m["marine"].sum()),
        "n_lake": int(m["lake"].sum()),
        "note_is_tidewater": (
            "RGI IsTidewater is True for lake-calving as well as marine "
            f"({int(m['is_tidewater'].fillna(False).astype(bool).sum())} True = "
            f"{int(m['marine'].sum())} marine + {int(m['lake'].sum())} lake), so SI S6's "
            "'land-terminating only' stratum is land-only, but any analysis that "
            "reads is_tidewater as 'marine' is wrong by the lake count."),
    }
    p(f"  matched strata: land {strata['n_land']:,}  marine {strata['n_marine']:,}  "
      f"lake {strata['n_lake']:,}")

    # descriptive: fractional area-change rate by stratum
    desc = {}
    for name, sel in [("land", m["terminus_type_rgi"] == "land"),
                      ("marine", m["marine"] == 1), ("lake", m["lake"] == 1)]:
        g = m[sel]
        desc[name] = {
            "n": int(len(g)),
            "median_frac_area_pct_yr": float(g["frac_area_pct_yr"].median()),
            "mean_frac_area_pct_yr": float(g["frac_area_pct_yr"].mean()),
            "median_dmdtda": float(g["dmdtda"].median()),
            "mean_dmdtda": float(g["dmdtda"].mean()),
            "spearman_rho": float(stats.spearmanr(g["frac_area_pct_yr"], g["dmdtda"])[0])
            if len(g) >= 50 else None,
        }
        p(f"    {name:<7s} n={desc[name]['n']:>6,}  median frac area change "
          f"{desc[name]['median_frac_area_pct_yr']:+.4f} %/yr   median dmdtda "
          f"{desc[name]['median_dmdtda']:+.4f} m w.e./yr")

    # unmatched comparison of medians is confounded by dmdtda; run the interaction
    fits = {}
    fits["pooled"] = ols(m, "frac_area_pct_yr",
                         ["dmdtda", "marine", "lake", "dmdtda_x_marine", "dmdtda_x_lake"])
    fits["marine_vs_land_only"] = ols(
        m[m["lake"] == 0], "frac_area_pct_yr", ["dmdtda", "marine", "dmdtda_x_marine"])

    # region fixed effects
    mf = m[m["lake"] == 0].copy()
    reg_d = pd.get_dummies(mf["glacier_region"], prefix="reg", drop_first=True).astype(float)
    mf = pd.concat([mf.reset_index(drop=True), reg_d.reset_index(drop=True)], axis=1)
    fits["marine_vs_land_region_FE"] = ols(
        mf, "frac_area_pct_yr", ["dmdtda", "marine", "dmdtda_x_marine"] + list(reg_d.columns))

    # separate slopes
    for name, sel in [("slope_land", m["terminus_type_rgi"] == "land"),
                      ("slope_marine", m["marine"] == 1)]:
        fits[name] = ols(m[sel], "frac_area_pct_yr", ["dmdtda"])

    p("\n  OLS, y = fractional area-change rate (%/yr), HC1 SEs")
    for k in ["pooled", "marine_vs_land_only", "marine_vs_land_region_FE"]:
        c = fits[k]["coefficients"]
        p(f"    {k:<28s} n={fits[k]['n']:>6,} R2={fits[k]['r_squared']:.4f}")
        for nm in ["dmdtda", "marine", "dmdtda_x_marine"]:
            if nm in c:
                p(f"        {nm:<18s} beta={c[nm]['beta']:+.5f}  se={c[nm]['se_hc1']:.5f}  "
                  f"p={c[nm]['p']:.3g}")

    # The "~2x faster at the same specific balance" test, stated two ways.
    c_pool = fits["marine_vs_land_only"]["coefficients"]
    c_fe = fits["marine_vs_land_region_FE"]["coefficients"]
    yb_land = float(m.loc[m["terminus_type_rgi"] == "land", "frac_area_pct_yr"].mean())
    ratio_tests = {
        "level_shift_at_same_dmdtda_pooled_pct_yr": float(c_pool["marine"]["beta"]),
        "level_shift_at_same_dmdtda_regionFE_pct_yr": float(c_fe["marine"]["beta"]),
        "mean_land_frac_area_pct_yr": yb_land,
        "implied_multiple_pooled": (
            float((yb_land + c_pool["marine"]["beta"]) / yb_land) if yb_land else None),
        "implied_multiple_regionFE": (
            float((yb_land + c_fe["marine"]["beta"]) / yb_land) if yb_land else None),
        "slope_land": float(fits["slope_land"]["coefficients"]["dmdtda"]["beta"]),
        "slope_marine": float(fits["slope_marine"]["coefficients"]["dmdtda"]["beta"]),
        "slope_ratio_marine_over_land": float(
            fits["slope_marine"]["coefficients"]["dmdtda"]["beta"]
            / fits["slope_land"]["coefficients"]["dmdtda"]["beta"]),
        "interaction_beta_pooled": float(c_pool["dmdtda_x_marine"]["beta"]),
        "interaction_p_pooled": float(c_pool["dmdtda_x_marine"]["p"]),
        "interaction_beta_regionFE": float(c_fe["dmdtda_x_marine"]["beta"]),
        "interaction_p_regionFE": float(c_fe["dmdtda_x_marine"]["p"]),
    }
    # Approximate 95% CI on the multiple, treating the land mean as fixed
    # (its SE is an order of magnitude below the marine coefficient's).
    for tag, cc in [("pooled", c_pool), ("regionFE", c_fe)]:
        b, s = cc["marine"]["beta"], cc["marine"]["se_hc1"]
        ratio_tests[f"implied_multiple_{tag}_ci95_approx"] = [
            float((yb_land + (b - 1.96 * s)) / yb_land),
            float((yb_land + (b + 1.96 * s)) / yb_land),
        ]
    p(f"\n  at the same dmdtda, marine glaciers change area by "
      f"{ratio_tests['level_shift_at_same_dmdtda_pooled_pct_yr']:+.4f} %/yr more "
      f"(pooled) / {ratio_tests['level_shift_at_same_dmdtda_regionFE_pct_yr']:+.4f} %/yr "
      f"(region FE) than land glaciers")
    p(f"  mean land fractional rate {yb_land:+.4f} %/yr -> implied multiple "
      f"{ratio_tests['implied_multiple_pooled']:.2f}x pooled, "
      f"{ratio_tests['implied_multiple_regionFE']:.2f}x with region FE")
    p(f"  slope of frac area on dmdtda: land {ratio_tests['slope_land']:+.4f}, "
      f"marine {ratio_tests['slope_marine']:+.4f}  "
      f"(ratio {ratio_tests['slope_ratio_marine_over_land']:.2f})")

    # matched-on-balance non-parametric check: bin dmdtda into deciles
    m["dmdtda_bin"] = pd.qcut(m["dmdtda"], 10, labels=False, duplicates="drop")
    rows = []
    for b, g in m.groupby("dmdtda_bin"):
        gl = g[g["terminus_type_rgi"] == "land"]
        gm = g[g["marine"] == 1]
        if len(gm) < 10:
            continue
        rows.append({
            "dmdtda_decile": int(b),
            "dmdtda_bin_median": float(g["dmdtda"].median()),
            "n_land": int(len(gl)), "n_marine": int(len(gm)),
            "median_frac_land": float(gl["frac_area_pct_yr"].median()),
            "median_frac_marine": float(gm["frac_area_pct_yr"].median()),
            "ratio": float(gm["frac_area_pct_yr"].median() / gl["frac_area_pct_yr"].median())
            if gl["frac_area_pct_yr"].median() != 0 else None,
        })
    p("\n  within-decile-of-dmdtda medians (%/yr), marine vs land:")
    for r in rows:
        p(f"    decile {r['dmdtda_decile']}  dmdtda~{r['dmdtda_bin_median']:+.3f}  "
          f"land {r['median_frac_land']:+.4f} (n={r['n_land']:,})  "
          f"marine {r['median_frac_marine']:+.4f} (n={r['n_marine']:,})  "
          f"ratio {r['ratio']:.2f}" if r["ratio"] else "")

    return {"strata": strata, "descriptives": desc,
            "fits": fits, "ratio_tests": ratio_tests, "by_dmdtda_decile": rows}


# --------------------------------------------------------------- T6.4 --------
def t6_4_debris(matched: pd.DataFrame) -> dict:
    p("\n" + "=" * 78)
    p("T6.4  SI S6 debris proxy")
    p("=" * 78)

    m = matched
    keep = (m["slope_deg"] >= 10) | (m["elevation_median_m"] >= 3000)
    excl = ~keep
    code = {
        "file": "scripts/si_supporting_analyses.py",
        "lines": "138-148",
        "code": ('steep = df[(df["slope_deg"] >= 10) | (df["elevation_median_m"] >= 3000)]'),
        "reading": (
            "A glacier is EXCLUDED only if slope_deg < 10 AND elevation_median_m < 3000. "
            "Either clause alone retains it."),
    }
    p(f"  criterion: {code['code']}")
    p(f"  -> excluded only if slope < 10 deg AND median elevation < 3000 m")

    counts = {
        "n_matched": int(len(m)),
        "n_kept": int(keep.sum()),
        "n_excluded": int(excl.sum()),
        "si_table_reported_n_kept": 22942,
        "reproduces_si_table_n": bool(int(keep.sum()) == 22942),
        "excluded_by_region": {
            str(k): int(v) for k, v in
            m.loc[excl, "glacier_region"].value_counts().items()},
        "excluded_fraction_by_region": {
            str(k): float(v) for k, v in excl.groupby(m["glacier_region"]).mean().items()},
    }
    p(f"  kept {counts['n_kept']:,} / {counts['n_matched']:,} "
      f"(SI table says 22,942 -> reproduces: {counts['reproduces_si_table_n']})")
    p("  excluded by region:")
    for reg, nr in counts["excluded_by_region"].items():
        p(f"    {reg:<26s} {nr:>5,}")

    hma_sel = m["glacier_region"].isin(HMA)
    hma = m[hma_sel]
    hma_check = {
        "n_hma_matched": int(hma_sel.sum()),
        "n_hma_excluded_by_proxy": int((excl & hma_sel).sum()),
        "hma_median_of_elevation_median_m": float(hma["elevation_median_m"].median()),
        "hma_MINIMUM_of_elevation_median_m": float(hma["elevation_median_m"].min()),
        "asserted_3049_is": (
            "the MINIMUM elevation_median_m over all High Mountain Asia glaciers in the "
            "sample, not the regional median. The regional median is "
            f"{hma['elevation_median_m'].median():.0f} m."),
        "n_hma_below_3000m_median_elevation": int((hma["elevation_median_m"] < 3000).sum()),
        "n_hma_slope_below_10deg": int((hma["slope_deg"] < 10).sum()),
        "per_region_median_elevation_median_m": {
            str(k): float(v) for k, v in
            m.groupby("glacier_region")["elevation_median_m"].median().sort_values().items()},
        "per_region_min_elevation_median_m": {
            str(k): float(v) for k, v in
            m.groupby("glacier_region")["elevation_median_m"].min().sort_values().items()},
    }
    p(f"\n  High Mountain Asia (Central Asia + South Asia W + South Asia E)")
    p(f"    n matched                            {hma_check['n_hma_matched']:,}")
    p(f"    removed by the debris proxy          {hma_check['n_hma_excluded_by_proxy']:,}")
    p(f"    glaciers with median elevation < 3000 m  "
      f"{hma_check['n_hma_below_3000m_median_elevation']:,}")
    p(f"    lowest median elevation in HMA       "
      f"{hma_check['hma_MINIMUM_of_elevation_median_m']:.0f} m   <-- the asserted 3,049 m")
    p(f"    HMA regional median elevation        "
      f"{hma_check['hma_median_of_elevation_median_m']:.0f} m")

    x = m["frac_area_pct_yr"].to_numpy(float)
    y = m["dmdtda"].to_numpy(float)
    effect = {
        "all": rho_r2(x, y),
        "debris_proxy_applied": rho_r2(x[keep.to_numpy()], y[keep.to_numpy()]),
        "the_excluded_corner_itself": (
            rho_r2(x[excl.to_numpy()], y[excl.to_numpy()]) if excl.sum() >= 50 else None),
    }
    effect["delta_rho"] = (effect["debris_proxy_applied"]["spearman_rho"]
                           - effect["all"]["spearman_rho"])
    effect["delta_r2"] = (effect["debris_proxy_applied"]["r_squared"]
                          - effect["all"]["r_squared"])
    p(f"\n  rho all {effect['all']['spearman_rho']:+.4f} -> proxy applied "
      f"{effect['debris_proxy_applied']['spearman_rho']:+.4f}  "
      f"(delta {effect['delta_rho']:+.4f}); R2 delta {effect['delta_r2']:+.5f}")

    # What a control aimed at the debris-prone population would actually do.
    alt = {}
    for name, sel in [
        ("drop_HMA_entirely", ~hma_sel),
        ("HMA_only", hma_sel),
        ("drop_lowest_slope_quartile_within_HMA",
         ~(hma_sel & (m["slope_deg"] < hma["slope_deg"].quantile(0.25)))),
        ("drop_lowest_slope_quartile_globally",
         m["slope_deg"] >= m["slope_deg"].quantile(0.25)),
        ("drop_low_slope_only_slope_lt_10", m["slope_deg"] >= 10),
        ("drop_low_elev_only_elev_lt_3000", m["elevation_median_m"] >= 3000),
    ]:
        s = sel.to_numpy(bool)
        if s.sum() >= 50:
            alt[name] = rho_r2(x[s], y[s])
            alt[name]["delta_rho_vs_all"] = (
                alt[name]["spearman_rho"] - effect["all"]["spearman_rho"])
    p("\n  alternative strata (what a control that bit would look like):")
    for k, v in alt.items():
        p(f"    {k:<38s} n={v['n']:>6,}  rho={v['spearman_rho']:+.4f}  "
          f"(delta {v['delta_rho_vs_all']:+.4f})")

    return {"code": code, "counts": counts, "hma_check": hma_check,
            "effect_on_headline": effect, "alternative_strata": alt}


# ----------------------------------------------------------------- main ------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p(f"[t6] git sha {git_sha()}")

    df = load_population()
    matched = load_matched()
    meta, extra = load_glims_meta()
    p(f"[t6] population {len(df):,}   matched {len(matched):,}   "
      f"GLIMS meta rows {len(meta):,}")
    p(f"[t6] GLIMS metadata conflicts across region files: {extra['conflicts']}")

    result = {
        "provenance": {
            "script": "scripts/stage_a/t6_stratification.py",
            "git_sha": git_sha(),
            "inputs": [
                "glacier_outputs/paper/global_results_combined.csv",
                "glacier_outputs/paper/validation/hugonnet_matched.csv",
                "glacier_outputs/paper/global_areas_region_*.csv (GLIMS surge_type, term_type)",
                "glacier_data/hugonnet/rgi62_stats.csv",
            ],
            "n_population": int(len(df)),
            "n_matched": int(len(matched)),
            "glims_metadata_conflicts": extra["conflicts"],
            "definitions": {
                "fractional_area_change_rate_pct_yr":
                    "retreat_rate_km2_per_year / db_area_km2 * 100",
                "surge_flag": "GLIMS surge_type in (1 possible, 2 probable, 3 observed)",
            },
        },
        "T6_1_terminus_recoding": t6_1_terminus(df, meta),
        "T6_2_surge_type": t6_2_surge(df, meta, extra["raw"], matched),
        "T6_3_marine_interaction": t6_3_marine(matched, meta),
        "T6_4_debris_proxy": t6_4_debris(matched),
    }

    OUT_JSON.write_text(json.dumps(result, indent=2, default=float))
    p(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()
