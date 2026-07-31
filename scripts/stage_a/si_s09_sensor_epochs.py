#!/usr/bin/env python3
"""Supplementary Sect. S9 support: two quantities the archived Stage A runs do
not contain, computed here so that every number printed in S9 traces to a file.

  (1) COVERAGE-THRESHOLD SWEEP of the area-mass rank correlation.  The verifier
      archived the endpoints (no filter 0.2848, 0.30 0.3588, 0.50 0.3865) but
      not the "drop exact zeros only" rung, which is the rung that isolates the
      zero-versus-NaN defect from the coverage filter proper.

  (2) BOUNDARY-STEP TESTS UNDER FOUR CONSTRUCTIONS.  verify_A2.4 archived one
      construction (within-glacier paired steps on coverage-filtered years,
      detrended by each glacier's own fitted rate).  A draft of S9 quoted a
      different set of "largest breaks" (1991 +4.31 pp, 1992 +4.13, 1990 +4.07,
      1993 +2.80, 2003 -2.12, 2004 +1.35) that appears in no archived file.
      This script enumerates the obvious constructions to find out whether any
      of them produces those values, and reports what each one actually gives.

Panel construction is identical to scripts/stage_a/verify_A2.4_sensor_epochs_1.py:
one copy per glacier, taken from its canonical kept_query_region shard.

Writes glacier_outputs/stage_a/si_s09_sensor_epochs.json.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "si_s09_sensor_epochs.json"
CACHE = Path("/tmp/claude-1000/-home-bijanf-Documents-climate-shift/"
             "af421f45-4e74-442a-a8f9-ae39370775d0/scratchpad/v24_panel.parquet")

COMBINED = PAPER / "global_results_combined.csv"
HUGONNET = PAPER / "validation" / "hugonnet_matched.csv"
INDEX = PAPER / "canonical_glacier_index.csv"

MIN_YEARS = 10
N_BOOT = 600
RNG = np.random.default_rng(20260731)


def sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def r(x, nd=4):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def group_ols(g, x, y, ng, min_n=MIN_YEARS):
    n = np.bincount(g, minlength=ng).astype(float)
    sx = np.bincount(g, weights=x, minlength=ng)
    sy = np.bincount(g, weights=y, minlength=ng)
    sxx = np.bincount(g, weights=x * x, minlength=ng)
    sxy = np.bincount(g, weights=x * y, minlength=ng)
    with np.errstate(divide="ignore", invalid="ignore"):
        nn = np.where(n > 0, n, np.nan)
        Sxx = sxx - sx * sx / nn
        Sxy = sxy - sx * sy / nn
        slope = Sxy / Sxx
    bad = (n < min_n) | ~(Sxx > 0)
    return np.where(bad, np.nan, slope), n


def rho_r2(a, b, boot=0):
    m = np.isfinite(a) & np.isfinite(b)
    aa, bb = a[m], b[m]
    rho = float(stats.spearmanr(aa, bb).statistic)
    ra = stats.rankdata(aa)
    rb = stats.rankdata(bb)
    r2 = float(np.corrcoef(aa, bb)[0, 1] ** 2)
    out = {"n": int(m.sum()), "rho": r(rho), "r2": r(r2, 5)}
    if boot:
        idx = RNG.integers(0, m.sum(), size=(boot, int(m.sum())))
        bs = np.array([stats.spearmanr(aa[i], bb[i]).statistic for i in idx])
        out["ci95"] = [r(np.percentile(bs, 2.5)), r(np.percentile(bs, 97.5))]
    del ra, rb
    return out


def main() -> int:
    t0 = time.time()
    res = {"task": "SI S9 support: coverage rungs and boundary-step constructions",
           "git_sha": sha(),
           "generated_by": "scripts/stage_a/si_s09_sensor_epochs.py",
           "panel_construction": "identical to verify_A2.4_sensor_epochs_1.py "
                                 "(one copy per glacier, canonical kept_query_region shard)"}

    comb = pd.read_csv(COMBINED, low_memory=False)
    hug = pd.read_csv(HUGONNET, low_memory=False)
    idx = pd.read_csv(INDEX, usecols=["glac_id", "kept_query_region"], low_memory=False)
    kept_map = dict(zip(idx.glac_id, idx.kept_query_region))

    panel = pd.read_parquet(CACHE)
    panel["kept_shard"] = panel.glac_id.map(kept_map).astype("float64")
    kept = panel[panel.shard == panel.kept_shard].copy()
    kept = kept.sort_values(["glac_id", "year"], kind="stable").reset_index(drop=True)
    dbf = kept.groupby("glac_id")["db_area"].transform("first")
    kept["db_first"] = dbf
    kept["frac_pp"] = kept.ice_area_km2 / dbf * 100.0

    gid_u, g = np.unique(kept.glac_id.to_numpy(), return_inverse=True)
    ng = gid_u.size
    yr = kept.year.to_numpy().astype(float)
    ar = kept.ice_area_km2.to_numpy()
    fr = kept.frac_pp.to_numpy()
    db_comb = comb.set_index("glac_id").reindex(gid_u)["db_area_km2"].to_numpy()
    dm = hug.set_index("glac_id").reindex(gid_u)["dmdtda"].to_numpy()

    res["panel"] = {"kept_glacier_years": int(len(kept)), "glaciers": int(ng),
                    "n_exact_zero": int((ar == 0).sum()),
                    "pct_exact_zero": r(100 * float((ar == 0).mean()), 3),
                    "n_nan": int(np.isnan(ar).sum()),
                    "matched_finite_dmdtda": int(np.isfinite(dm).sum())}
    print("[s9] panel", res["panel"])

    # ---------------- (1) coverage-threshold rungs -------------------------
    rungs = {}
    masks = {
        "no_filter_zeros_kept": np.ones(len(kept), bool),
        "drop_exact_zeros_only": ar > 0,
        "coverage_0.30": ar >= 0.30 * kept.db_first.to_numpy(),
        "coverage_0.50": ar >= 0.50 * kept.db_first.to_numpy(),
    }
    rate_by_rung = {}
    for lab, m in masks.items():
        sl, _ = group_ols(g[m], yr[m], ar[m], ng)
        rate = sl / db_comb * 100.0
        rate_by_rung[lab] = rate
        rr = rho_r2(rate, dm, boot=N_BOOT)
        rr["kept_glacier_years"] = int(m.sum())
        rr["median_rate_pct_per_yr"] = r(float(np.nanmedian(rate[np.isfinite(dm)])), 4)
        rungs[lab] = rr
        print(f"[s9] {lab:<24} {rr}")
    res["coverage_rungs"] = rungs

    # ---------------- (2) boundary steps, four constructions ---------------
    clean = masks["coverage_0.30"]
    rate_clean = rate_by_rung["coverage_0.30"]

    def steps(mask, detrend, label):
        gg = g[mask]
        yy = kept.year.to_numpy()[mask]
        ff = fr[mask]
        same = gg[1:] == gg[:-1]
        gap1 = (yy[1:] - yy[:-1]) == 1
        ok = same & gap1
        d = ff[1:][ok] - ff[:-1][ok]
        gsel = gg[1:][ok]
        if detrend:
            d = d - rate_clean[gsel]
        t = pd.DataFrame({"y": yy[1:][ok], "v": d}).groupby("y")["v"].agg(["median", "size"])
        t = t[np.isfinite(t["median"])]
        t["rank"] = t["median"].abs().rank(ascending=False).astype(int)
        top = t.sort_values("median", key=lambda s: s.abs(), ascending=False).head(8)
        out = {
            "n_transitions": int(len(t)),
            "median_abs_step_pp": r(float(t["median"].abs().median())),
            "steps": {int(k): r(float(v)) for k, v in t["median"].items()},
            "ranks": {int(k): int(v) for k, v in t["rank"].items()},
            "n_pairs": {int(k): int(v) for k, v in t["size"].items()},
            "largest_eight": [{"to_year": int(k), "step_pp": r(float(top.loc[k, 'median'])),
                               "rank": int(top.loc[k, "rank"]),
                               "n_pairs": int(top.loc[k, "size"])} for k in top.index],
            "boundaries": {int(b): {"step_pp": r(float(t.loc[b, "median"])),
                                    "rank": int(t.loc[b, "rank"]),
                                    "n_pairs": int(t.loc[b, "size"])}
                           for b in (1999, 2003, 2004, 2013, 2022) if b in t.index},
        }
        print(f"[s9] {label}: median|step| {out['median_abs_step_pp']} pp; "
              f"largest {[ (d['to_year'], d['step_pp']) for d in out['largest_eight'][:6] ]}")
        print(f"      boundaries {out['boundaries']}")
        return out

    res["boundary_steps"] = {
        "clean_detrended_REPLICATES_VERIFIER": steps(clean, True, "clean, detrended"),
        "clean_undetrended": steps(clean, False, "clean, undetrended"),
        "all_years_detrended": steps(np.ones(len(kept), bool), True, "all years, detrended"),
        "all_years_undetrended": steps(np.ones(len(kept), bool), False, "all years, undetrended"),
        "nonzero_years_undetrended": steps(ar > 0, False, "zeros dropped, undetrended"),
        "nonzero_years_detrended": steps(ar > 0, True, "zeros dropped, detrended"),
    }

    draft = {1991: 4.31, 1992: 4.13, 1990: 4.07, 1993: 2.80, 2003: -2.12, 2004: 1.35}
    hits = {}
    for k, v in res["boundary_steps"].items():
        st = v["steps"]
        hits[k] = {str(y): st.get(y) for y in draft}
    res["draft_largest_breaks_reproduction"] = {
        "draft_values_pp": {str(k): v for k, v in draft.items()},
        "value_in_each_construction": hits,
        "reproduced": False,
    }
    for k, h in hits.items():
        if all(h[str(y)] is not None and abs(h[str(y)] - draft[y]) < 0.05 for y in draft):
            res["draft_largest_breaks_reproduction"]["reproduced"] = k
    print("[s9] draft reproduction:", res["draft_largest_breaks_reproduction"]["reproduced"])
    print(json.dumps(hits, indent=1))

    res["runtime_s"] = r(time.time() - t0, 1)
    OUT.write_text(json.dumps(res, indent=2))
    print("[s9] wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
