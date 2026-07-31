#!/usr/bin/env python3
"""SI Sect. S4 - exact decomposition of the area-change detection limit.

T1 (glacier_outputs/stage_a/t1_blind_fraction.json) recovers each glacier's
trend standard error by inverting the stored p-value, and decomposes it into a
residual scatter using the CONTIGUOUS-YEAR approximation Sxx = n(n^2-1)/12.
The T1 verifier showed that approximation is one-sided (scattered clean years
span a longer baseline, so the true Sxx is larger and the true residual scatter
larger), and re-fitted 7 of the 13 regions exactly.

This script completes that exact refit for ALL 13 regions with >= 50 matched
glaciers, so that the three inputs to the detection limit

    limit_i = t_{0.975, n_i - 2} * 100 * sigma_i / ( A_i * sqrt(Sxx_i) )

can be reported per region without any contiguity assumption:
    sigma_i   residual scatter of annual classified area about its own trend
    Sxx_i     sum of squared year deviations (the record-length term)
    A_i       GLIMS reference area (the normalisation term)

It also re-checks the p-value inversion that T1 depends on, over the full
13-region matched sample rather than 7 regions.

Writes glacier_outputs/stage_a/si_S04_detection_limit.json.
Read-only with respect to every other file in the repository.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
MATCHED = ROOT / "glacier_outputs/paper/validation/hugonnet_matched.csv"
AREAS = ROOT / "glacier_outputs/paper"
OUT = ROOT / "glacier_outputs/stage_a/si_S04_detection_limit.json"

ALPHA = 0.05
MB = 0.25
COVERAGE = 0.30
MIN_YEARS = 10

REGIONS = [
    ("01", "Alaska"),
    ("03", "Arctic Canada North"),
    ("04", "Arctic Canada South"),
    ("05", "Greenland Periphery"),
    ("06", "Iceland"),
    ("08", "Scandinavia"),
    ("11", "Central Europe"),
    ("13", "Central Asia"),
    ("14", "South Asia West"),
    ("15", "South Asia East"),
    ("16", "Low Latitudes"),
    ("17", "Southern Andes"),
    ("18", "New Zealand"),
]


def sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ matched
df = pd.read_csv(MATCHED, low_memory=False)
d = df.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
d["blind"] = (d["retreat_p"] >= ALPHA) & (d["dmdtda"].abs() > MB)
d["rate_frac"] = d["retreat_rate_km2_per_year"] / d["db_area_km2"] * 100.0
d["dof"] = d["n_years_clean"] - 2
t_obs = stats.t.isf(d["retreat_p"].clip(1e-300, 1 - 1e-12) / 2.0, d["dof"])
d["t_obs"] = t_obs
d["se_frac"] = d["rate_frac"].abs() / t_obs
d["tcrit95"] = stats.t.isf(0.025, d["dof"])
d["detect_limit"] = d["se_frac"] * d["tcrit95"]

out: dict = {
    "task": "SI S4 - exact three-way decomposition of the detection limit",
    "git_sha": sha(),
    "definition": (
        "detection limit_i = t_{0.975,n_i-2} * SE(r_i), SE(r_i) = "
        "100 * sigma_i / (A_i sqrt(Sxx_i)); sigma_i = residual sd (ddof=2) of "
        "annual classified area about its own OLS trend (km^2); "
        "Sxx_i = sum (t - tbar)^2 over the glacier's own clean years; "
        "A_i = db_area_km2, the GLIMS reference area."
    ),
    "n_matched": int(len(d)),
    "n_blind": int(d["blind"].sum()),
    "pooled_median_detect_limit_pct_per_yr": float(d["detect_limit"].median()),
    "pooled_median_se_frac_pct_per_yr": float(d["se_frac"].median()),
    "median_nyears_clean_matched": float(d["n_years_clean"].median()),
}

per_region = []
tot_refit = 0
max_rel_se = 0.0
max_slope_diff = 0.0
max_p_diff = 0.0
n_mismatch = 0

for rid, name in REGIONS:
    f = AREAS / f"global_areas_region_{rid}.csv"
    if not f.exists():
        print(f"[skip] {name}: {f.name} absent")
        continue
    a = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2", "db_area"],
                    low_memory=False).dropna(subset=["ice_area_km2", "db_area"])
    want = set(d.loc[d["glacier_region"] == name, "glac_id"])
    a = a[a["glac_id"].isin(want)]
    thr = a.groupby("glac_id")["db_area"].first() * COVERAGE
    a = a[a["ice_area_km2"] >= a["glac_id"].map(thr)]
    a = a.sort_values(["glac_id", "year"])

    gid = a["glac_id"].to_numpy()
    yr = a["year"].to_numpy(float)
    ar = a["ice_area_km2"].to_numpy(float)
    # group boundaries
    _, first_idx, counts = np.unique(gid, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    first_idx = first_idx[order]
    counts = counts[order]
    ids = gid[first_idx]

    rows = []
    for g, i0, n_i in zip(ids, first_idx, counts):
        if n_i < MIN_YEARS:
            continue
        x = yr[i0:i0 + n_i]
        y = ar[i0:i0 + n_i]
        xm = x.mean()
        sxx = float(((x - xm) ** 2).sum())
        if sxx <= 0:
            continue
        b = float(((x - xm) * (y - y.mean())).sum() / sxx)
        a0 = float(y.mean() - b * xm)
        resid = y - (a0 + b * x)
        sig = float(np.sqrt((resid ** 2).sum() / (n_i - 2)))
        se_b = sig / np.sqrt(sxx)
        tt = b / se_b if se_b > 0 else np.nan
        pv = float(2 * stats.t.sf(abs(tt), n_i - 2)) if np.isfinite(tt) else np.nan
        rows.append((g, b, pv, se_b, sig, sxx, int(n_i)))
    rf = pd.DataFrame(rows, columns=["glac_id", "slope", "p", "stderr",
                                     "sigma_km2", "sxx", "nyr"]).set_index("glac_id")
    cmp_ = d[d["glacier_region"] == name].set_index("glac_id").join(rf, how="inner")
    if not len(cmp_):
        continue

    se_true = cmp_["stderr"] / cmp_["db_area_km2"] * 100.0
    sig_pct = cmp_["sigma_km2"] / cmp_["db_area_km2"] * 100.0
    limit_true = se_true * cmp_["tcrit95"]
    rel = ((cmp_["se_frac"] - se_true).abs() / se_true)

    tot_refit += len(cmp_)
    max_rel_se = max(max_rel_se, float(rel.max()))
    max_slope_diff = max(max_slope_diff,
                         float((cmp_["slope"] - cmp_["retreat_rate_km2_per_year"]).abs().max()))
    max_p_diff = max(max_p_diff, float((cmp_["p"] - cmp_["retreat_p"]).abs().max()))
    n_mismatch += int((cmp_["nyr"] != cmp_["n_years_clean"]).sum())

    # contiguity approximation for the same glaciers
    n_arr = cmp_["nyr"].to_numpy(float)
    sxx_approx = n_arr * (n_arr ** 2 - 1) / 12.0
    sig_pct_approx = cmp_["se_frac"].to_numpy(float) * np.sqrt(sxx_approx)

    per_region.append({
        "glacier_region": name,
        "rgi_o1": rid,
        "n_matched": int((d["glacier_region"] == name).sum()),
        "n_refit": int(len(cmp_)),
        "med_nyears": float(cmp_["nyr"].median()),
        "med_sqrt_sxx_exact": float(np.sqrt(cmp_["sxx"]).median()),
        "med_sqrt_sxx_contiguous_approx": float(np.median(np.sqrt(sxx_approx))),
        "med_area_km2": float(cmp_["db_area_km2"].median()),
        "med_sigma_km2": float(cmp_["sigma_km2"].median()),
        "med_sigma_pct_of_area_exact": float(sig_pct.median()),
        "med_sigma_pct_of_area_contiguous_approx": float(np.median(sig_pct_approx)),
        "med_se_frac_refit": float(se_true.median()),
        "med_se_frac_inverted": float(cmp_["se_frac"].median()),
        "med_detect_limit_refit": float(limit_true.median()),
        "med_detect_limit_inverted": float(cmp_["detect_limit"].median()),
        "max_rel_se_error": float(rel.max()),
        "max_abs_slope_diff": float((cmp_["slope"] - cmp_["retreat_rate_km2_per_year"]).abs().max()),
        "max_abs_p_diff": float((cmp_["p"] - cmp_["retreat_p"]).abs().max()),
        "n_nyears_mismatch": int((cmp_["nyr"] != cmp_["n_years_clean"]).sum()),
        "frac_below_own_region_limit": float(
            (cmp_["rate_frac"].abs() < float(limit_true.median())).mean()),
    })
    print(f"[{name}] n={len(cmp_)} sigma%={sig_pct.median():.2f} "
          f"(approx {np.median(sig_pct_approx):.2f}) "
          f"se true {se_true.median():.4f} vs inverted {cmp_['se_frac'].median():.4f} "
          f"maxrel {rel.max():.2e}")
    del a, rf, cmp_

out["per_region"] = per_region
out["refit_summary"] = {
    "n_regions_refit": len(per_region),
    "n_glaciers_refit": int(tot_refit),
    "max_rel_se_error_all_regions": max_rel_se,
    "max_abs_slope_diff_all_regions": max_slope_diff,
    "max_abs_p_diff_all_regions": max_p_diff,
    "n_nyears_mismatch_all_regions": n_mismatch,
}

# correlations of the limit with its three inputs, over regions
if per_region:
    pr = pd.DataFrame(per_region)
    def sp(col):
        r = stats.spearmanr(pr["med_detect_limit_refit"], pr[col])
        return {"rho": float(r[0]), "p": float(r[1]), "n": int(len(pr))}
    out["limit_vs_inputs_over_regions"] = {
        "vs_med_sigma_pct_of_area_exact": sp("med_sigma_pct_of_area_exact"),
        "vs_med_sqrt_sxx_exact": sp("med_sqrt_sxx_exact"),
        "vs_med_area_km2": sp("med_area_km2"),
        "vs_med_nyears": sp("med_nyears"),
    }

    # does "below your own region's limit" track the unresolved fraction?
    t1 = json.loads((ROOT / "glacier_outputs/stage_a/t1_blind_fraction.json").read_text())
    blind = {r["glacier_region"]: r["blind_frac"] for r in t1["per_region"]}
    pr["blind_frac"] = pr["glacier_region"].map(blind)
    ok = pr.dropna(subset=["blind_frac"])
    def spb(col):
        r = stats.spearmanr(ok["blind_frac"], ok[col])
        return {"rho": float(r[0]), "p": float(r[1]), "n": int(len(ok))}
    out["blind_vs_detection_over_regions"] = {
        "vs_frac_below_own_region_limit": spb("frac_below_own_region_limit"),
        "vs_med_detect_limit_refit": spb("med_detect_limit_refit"),
        "vs_med_sigma_pct_of_area_exact": spb("med_sigma_pct_of_area_exact"),
        "vs_med_nyears": spb("med_nyears"),
        "top4_by_blind_frac": list(ok.sort_values("blind_frac", ascending=False)
                                   ["glacier_region"].head(4)),
        "top4_by_frac_below_limit": list(ok.sort_values("frac_below_own_region_limit",
                                                        ascending=False)
                                         ["glacier_region"].head(4)),
        "old_SI_S4_named_set": ["Central Asia", "South Asia West",
                                "Southern Andes", "Central Europe"],
    }

OUT.write_text(json.dumps(out, indent=2) + "\n")
print(f"\nwrote {OUT}  ({tot_refit} glaciers refit across {len(per_region)} regions)")
