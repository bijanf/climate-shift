#!/usr/bin/env python3
"""Adversarial verification of Stage-A item A2.4 (Landsat sensor-epoch stress test).

Independent replication, deliberately taking a different route from
``scripts/stage_a/a2_4_sensor_epochs.py``:

  * the headline area/mass correlation is first recomputed from the SHIPPED
    columns of hugonnet_matched.csv (no refit at all), then again from a
    from-scratch refit of the raw annual series;
  * the raw series are read with pyarrow and every per-glacier fit (baseline,
    block fixed effects, epoch-only, window) is computed with a fully
    vectorised bincount estimator rather than a per-glacier Python loop;
  * the "placebo block" argument is stress-tested by enumerating ALL 12
    distinct orderings of the sensor block lengths {14,14,9,3} plus 400
    random 4-block partitions, so the sensor partition can be located in a
    proper null distribution instead of being compared to three hand-picked
    alternatives;
  * the boundary-step test is redone WITHIN glacier (paired residual
    differences on glaciers present in both years), which removes the
    year-to-year composition change that contaminates a median-by-year curve.

Writes glacier_outputs/stage_a/verify_A2.4_sensor_epochs_1.json.
"""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_A2.4_sensor_epochs_1.json"
CACHE = Path("/tmp/claude-1000/-home-bijanf-Documents-climate-shift/"
             "af421f45-4e74-442a-a8f9-ae39370775d0/scratchpad/a24_cache.parquet")
CENSUS = CACHE.with_name("a24_census.parquet")

COVERAGE_FRAC = 0.30
MIN_YEARS = 10
EXCLUDED_REGION_IDS = {9}
N_BOOT = 600
SEED = 20240731
YEARS = list(range(1985, 2025))

# Sensor epochs (main:386-388).  Cut points = first year of each new epoch.
SENSOR_CUTS = (1999, 2013, 2022)
SENSOR_LENS = (14, 14, 9, 3)          # 1985-1998, 1999-2012, 2013-2021, 2022-2024


def log(*a):
    print(*a, flush=True)


# ────────────────────────────── loading ──────────────────────────────────────

def load_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (kept-copy glacier-year table, per-shard/year census table)."""
    if CACHE.exists() and CENSUS.exists():
        return pd.read_parquet(CACHE), pd.read_parquet(CENSUS)

    comb = pd.read_csv(PAPER / "global_results_combined.csv",
                       usecols=["glac_id", "region_id", "db_area_km2",
                                "retreat_rate_km2_per_year", "n_years_clean"],
                       low_memory=False)
    idx = pd.read_csv(PAPER / "canonical_glacier_index.csv",
                      usecols=["glac_id", "kept_query_region"], low_memory=False)
    comb = comb.merge(idx, on="glac_id", how="left")
    log(f"[load] analysis population {len(comb):,}; "
        f"kept_query_region null {int(comb.kept_query_region.isna().sum())}")
    keep_by = {int(r): set(s["glac_id"]) for r, s in comb.groupby("kept_query_region")}

    parts, cens = [], []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        rid = int(f.stem.split("_")[-1])
        t0 = time.time()
        try:
            df = pv.read_csv(
                str(f),
                parse_options=pv.ParseOptions(newlines_in_values=True),
                convert_options=pv.ConvertOptions(
                    include_columns=["glac_id", "year", "ice_area_km2", "db_area"]),
            ).to_pandas()
        except Exception as exc:                      # embedded newlines / ragged rows
            log(f"[load]   pyarrow failed on {f.name} ({exc.__class__.__name__}); "
                f"falling back to pandas")
            df = pd.read_csv(f, usecols=["glac_id", "year", "ice_area_km2", "db_area"],
                             dtype={"glac_id": "str", "year": "int32",
                                    "ice_area_km2": "float64", "db_area": "float64"},
                             low_memory=False)
        df["year"] = df["year"].astype("int16")
        # census on the kept copies only (matches their definition)
        kid = keep_by.get(rid, set())
        cen = df[df["glac_id"].isin(kid)]
        c = cen.groupby("year").agg(
            n_rows=("ice_area_km2", "size"),
            n_zero=("ice_area_km2", lambda s: int((s == 0.0).sum())),
            n_nan=("ice_area_km2", lambda s: int(s.isna().sum())))
        below = (cen["ice_area_km2"] < COVERAGE_FRAC * cen["db_area"]).groupby(
            cen["year"]).sum()
        c["n_below_cov"] = below.reindex(c.index).fillna(0).astype(int)
        c["shard"] = rid
        cens.append(c.reset_index())
        sub = cen[["glac_id", "year", "ice_area_km2", "db_area"]].copy()
        sub["shard"] = np.int8(rid)
        parts.append(sub)
        log(f"[load] shard {rid:02d} rows={len(df):>9,} kept={len(sub):>9,} "
            f"({time.time()-t0:.1f}s)")

    ser = pd.concat(parts, ignore_index=True)
    cn = pd.concat(cens, ignore_index=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    ser.to_parquet(CACHE)
    cn.to_parquet(CENSUS)
    return ser, cn


# ────────────────────── vectorised block-FE estimator ────────────────────────

class Panel:
    """Clean (coverage-passing) glacier-years, sorted by glacier then year."""

    def __init__(self, gcode, year, area, dbarea, gid):
        self.g = gcode.astype(np.int64)
        self.x = year.astype(np.float64)
        self.y = area.astype(np.float64)
        self.db = dbarea.astype(np.float64)      # per-glacier
        self.gid = gid                           # per-glacier
        self.N = int(self.db.size)
        self.n_obs = np.bincount(self.g, minlength=self.N)

    def _fit(self, blk, sub=None):
        """FE slope with a free intercept per block (blk = int code per row).

        sub: optional boolean row mask (subset of years).
        Returns slope, Sxx_within, resid_sigma, n_used, n_blocks_used.
        """
        g, x, y = self.g, self.x, self.y
        if sub is not None:
            g, x, y, blk = g[sub], x[sub], y[sub], blk[sub]
        nb = int(blk.max()) + 1 if blk.size else 1
        key = g * nb + blk
        K = self.N * nb
        cnt = np.bincount(key, minlength=K).astype(np.float64)
        sx = np.bincount(key, weights=x, minlength=K)
        sy = np.bincount(key, weights=y, minlength=K)
        nz = cnt > 0
        xbar = np.zeros(K); ybar = np.zeros(K)
        xbar[nz] = sx[nz] / cnt[nz]
        ybar[nz] = sy[nz] / cnt[nz]
        xc = x - xbar[key]
        yc = y - ybar[key]
        Sxx = np.bincount(g, weights=xc * xc, minlength=self.N)
        Sxy = np.bincount(g, weights=xc * yc, minlength=self.N)
        Syy = np.bincount(g, weights=yc * yc, minlength=self.N)
        nobs = np.bincount(g, minlength=self.N)
        nblk = np.bincount(g, weights=(cnt[key] > 0).astype(float), minlength=self.N)
        # count distinct blocks per glacier
        nblk = np.bincount(np.arange(K)[nz] // nb, minlength=self.N).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = np.where(Sxx > 0, Sxy / Sxx, np.nan)
            dof = nobs - nblk - 1
            rss = Syy - slope * Sxy
            sig = np.where(dof >= 1, np.sqrt(np.maximum(rss, 0) / np.maximum(dof, 1)), np.nan)
        bad = (Sxx <= 0) | (dof < 1)
        slope = np.where(bad, np.nan, slope)
        sig = np.where(bad, np.nan, sig)
        return slope, Sxx, sig, nobs, nblk


def blockcode(years: np.ndarray, cuts) -> np.ndarray:
    return np.searchsorted(np.asarray(cuts, dtype=years.dtype), years,
                           side="right").astype(np.int64)


def rho_r2(a, b, boot=False):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = int(a.size)
    if n < 30:
        return {"n": n, "rho": None, "r2": None, "ci95": None}
    rho = float(stats.spearmanr(a, b).statistic)
    r = float(np.corrcoef(a, b)[0, 1])
    ci = None
    if boot:
        rng = np.random.default_rng(SEED)
        bs = np.empty(N_BOOT)
        ra = stats.rankdata(a); rb = stats.rankdata(b)
        for i in range(N_BOOT):
            k = rng.integers(0, n, n)
            bs[i] = stats.spearmanr(a[k], b[k]).statistic
        ci = [round(float(np.percentile(bs, 2.5)), 4),
              round(float(np.percentile(bs, 97.5)), 4)]
    return {"n": n, "rho": round(rho, 4), "r2": round(r * r, 4), "ci95": ci}


# ─────────────────────────────── main ────────────────────────────────────────

def main() -> int:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    res = {"task": "VERIFY A2.4 — adversarial replication of the Landsat "
                   "sensor-epoch stress test",
           "git_sha": sha,
           "generated_by": "scripts/stage_a/verify_A2.4_sensor_epochs_1.py"}

    # ── 1. headline from SHIPPED columns only (no refit) ────────────────────
    hug = pd.read_csv(PAPER / "validation" / "hugonnet_matched.csv", low_memory=False)
    log(f"\n[1] hugonnet_matched rows={len(hug):,} unique glac_id={hug.glac_id.nunique():,} "
        f"periods={hug.period.unique().tolist()}")
    hf = hug[np.isfinite(hug["dmdtda"])].copy()
    fr_ship = (hf["retreat_rate_km2_per_year"] / hf["db_area_km2"] * 100).to_numpy()
    st_ship = rho_r2(fr_ship, hf["dmdtda"].to_numpy(), boot=True)
    log(f"[1] SHIPPED-column headline: rho={st_ship['rho']} R2={st_ship['r2']} "
        f"n={st_ship['n']} ci={st_ship['ci95']}")
    # variable-identity check: dmdtda must be SPECIFIC, dmdt TOTAL
    ok = hug.dropna(subset=["dmdt", "dmdtda", "area"])
    ident = float(np.nanmedian(ok["dmdt"] / (ok["dmdtda"] * ok["area"])))
    st_total = rho_r2((hf["retreat_rate_km2_per_year"] / hf["db_area_km2"] * 100).to_numpy(),
                      hf["dmdt"].to_numpy())
    res["shipped_column_headline"] = {
        "rho": st_ship["rho"], "r2": st_ship["r2"], "n": st_ship["n"],
        "ci95": st_ship["ci95"],
        "hugonnet_rows": int(len(hug)), "unique_glac_id": int(hug.glac_id.nunique()),
        "duplicate_glac_id_rows": int(hug.glac_id.duplicated().sum()),
        "finite_dmdtda": int(np.isfinite(hug["dmdtda"]).sum()),
        "period_values": hug.period.unique().tolist(),
        "dmdt_over_dmdtda_times_area_median": ident,
        "variable_identity": "dmdt = dmdtda * area[m2] * 1e-9 -> dmdtda IS specific "
                             "(m w.e./yr), dmdt IS total (Gt/yr); A2.4 used dmdtda",
        "rho_if_TOTAL_dmdt_used_by_mistake": st_total["rho"],
    }

    # ── 2. independent refit from the raw annual series ────────────────────
    ser, cen = load_series()
    comb = pd.read_csv(PAPER / "global_results_combined.csv",
                       usecols=["glac_id", "region_id", "glacier_region", "db_area_km2",
                                "retreat_rate_km2_per_year", "n_years_clean"],
                       low_memory=False)
    comb = comb[~comb["region_id"].isin(EXCLUDED_REGION_IDS)]
    ser = ser[ser["glac_id"].isin(set(comb["glac_id"]))]
    log(f"\n[2] in-domain kept glacier-years loaded: {len(ser):,}")

    # coverage filter EXACTLY as the pipeline does it: per-glacier db_area.first()
    ser = ser.sort_values(["glac_id", "year"], kind="stable").reset_index(drop=True)
    dbfirst = ser.groupby("glac_id")["db_area"].first()
    n_db_vary = int((ser.groupby("glac_id")["db_area"].nunique() > 1).sum())
    thr = ser["glac_id"].map(dbfirst).to_numpy() * COVERAGE_FRAC
    keep = ser["ice_area_km2"].to_numpy() >= thr
    clean = ser[keep].reset_index(drop=True)
    log(f"[2] glaciers with non-constant db_area within shard: {n_db_vary}")
    log(f"[2] clean glacier-years: {len(clean):,} ({100*len(clean)/len(ser):.2f}%)")

    gid, gcode = np.unique(clean["glac_id"].to_numpy(), return_inverse=True)
    db = clean.groupby("glac_id")["db_area"].first().reindex(gid).to_numpy()
    P = Panel(gcode, clean["year"].to_numpy(), clean["ice_area_km2"].to_numpy(), db, gid)
    log(f"[2] panel: {P.N:,} glaciers, {len(clean):,} clean rows")

    zero = np.zeros(len(clean), dtype=np.int64)
    base_slope, base_Sxx, base_sig, nobs, _ = P._fit(zero)
    enough = nobs >= MIN_YEARS
    base_slope = np.where(enough, base_slope, np.nan)

    fit = pd.DataFrame({"glac_id": gid, "db_area": db, "n_clean": nobs,
                        "slope_base": base_slope, "Sxx_base": base_Sxx,
                        "sig_base": base_sig})
    chk = fit.merge(comb[["glac_id", "retreat_rate_km2_per_year", "n_years_clean",
                          "region_id", "glacier_region", "db_area_km2"]], on="glac_id")
    d = (chk["slope_base"] - chk["retreat_rate_km2_per_year"]).abs()
    nn = int((chk["slope_base"].notna() & chk["retreat_rate_km2_per_year"].notna()).sum())
    log(f"[2] refit vs shipped retreat_rate: n={nn:,} max|diff|={np.nanmax(d):.3e} "
        f"median|diff|={np.nanmedian(d):.3e}")
    n_yr_mismatch = int((chk["n_clean"] != chk["n_years_clean"]).sum())
    log(f"[2] n_years_clean mismatches vs shipped: {n_yr_mismatch}")
    res["independent_refit"] = {
        "in_domain_kept_glacier_years": int(len(ser)),
        "clean_glacier_years": int(len(clean)),
        "glaciers_in_panel": int(P.N),
        "glaciers_with_nonconstant_db_area": n_db_vary,
        "n_compared_to_shipped": nn,
        "max_abs_diff_km2_per_yr": float(np.nanmax(d)),
        "median_abs_diff_km2_per_yr": float(np.nanmedian(d)),
        "n_years_clean_mismatch_vs_shipped": n_yr_mismatch,
    }

    # merge Hugonnet
    hm = hug[np.isfinite(hug["dmdtda"])][["glac_id", "dmdtda"]]
    M = chk.merge(hm, on="glac_id", how="inner")
    log(f"[2] merged with Hugonnet: n={len(M):,}")
    dmd = M["dmdtda"].to_numpy()
    scale = 100.0 / M["db_area"].to_numpy()
    st_refit = rho_r2(M["slope_base"].to_numpy() * scale, dmd, boot=True)
    log(f"[2] REFIT baseline headline: rho={st_refit['rho']} R2={st_refit['r2']} "
        f"n={st_refit['n']} ci={st_refit['ci95']}")
    res["refit_baseline_headline"] = st_refit

    # index of the merged glaciers into the panel
    pos = pd.Series(np.arange(P.N), index=gid)
    midx = pos.reindex(M["glac_id"]).to_numpy()

    # ── 3. block-FE + FULL placebo null distribution ───────────────────────
    yr = clean["year"].to_numpy()

    def variant_rho(cuts, sub=None, min_years=MIN_YEARS, boot=False):
        blk = blockcode(yr, cuts) if cuts else np.zeros(len(clean), np.int64)
        sl, Sxx, sig, no, nb = P._fit(blk, sub=sub)
        sl = np.where(no >= min_years, sl, np.nan)
        v = sl[midx] * scale
        out = rho_r2(v, dmd, boot=boot)
        out["median_leverage"] = float(np.nanmedian(
            np.where(base_Sxx[midx] > 0, Sxx[midx] / base_Sxx[midx], np.nan)))
        return out, sl, Sxx, sig, no

    sensor, sl_sensor, Sxx_sensor, sig_sensor, _ = variant_rho(SENSOR_CUTS, boot=True)
    log(f"\n[3] sensor-epoch FE: rho={sensor['rho']} R2={sensor['r2']} n={sensor['n']} "
        f"ci={sensor['ci95']} leverage={sensor['median_leverage']:.4f}")

    # (a) ALL 12 distinct orderings of the sensor block lengths {14,14,9,3}
    perms = sorted(set(itertools.permutations(SENSOR_LENS)))
    perm_rows = []
    for p in perms:
        cuts = tuple(1985 + int(np.sum(p[:i + 1])) for i in range(3))
        st, _, _, _, _ = variant_rho(cuts)
        is_sensor = cuts == SENSOR_CUTS
        perm_rows.append({"lengths": list(p), "cuts": list(cuts), "rho": st["rho"],
                          "r2": st["r2"], "n": st["n"],
                          "median_leverage": round(st["median_leverage"], 4),
                          "is_sensor_partition": bool(is_sensor)})
        log(f"    lengths {p} cuts {cuts} rho={st['rho']:+.4f} lev={st['median_leverage']:.4f}"
            f"{'   <== SENSOR' if is_sensor else ''}")
    rhos = np.array([r["rho"] for r in perm_rows])
    s_rho = [r["rho"] for r in perm_rows if r["is_sensor_partition"]][0]
    rank = int((rhos <= s_rho).sum())
    log(f"[3] sensor rho={s_rho:+.4f} ranks {rank}/{len(perms)} from the bottom of the "
        f"length-matched permutation null (min {rhos.min():+.4f} max {rhos.max():+.4f}, "
        f"median {np.median(rhos):+.4f})")

    # (b) 400 random 4-block partitions (>=2 yr per block, no sensor cut reused)
    rng = np.random.default_rng(SEED)
    rand_rows = []
    seen = set()
    tries = 0
    while len(rand_rows) < 400 and tries < 20000:
        tries += 1
        cuts = tuple(sorted(rng.choice(np.arange(1987, 2024), size=3, replace=False)))
        lens = np.diff((1985,) + cuts + (2025,))
        if lens.min() < 2:
            continue
        if cuts in seen or set(cuts) & set(SENSOR_CUTS):
            continue
        seen.add(cuts)
        st, _, _, _, _ = variant_rho(cuts)
        rand_rows.append({"cuts": list(map(int, cuts)), "lengths": list(map(int, lens)),
                          "rho": st["rho"], "median_leverage": round(st["median_leverage"], 4)})
    rr = np.array([r["rho"] for r in rand_rows])
    rl = np.array([r["median_leverage"] for r in rand_rows])
    pct_below = float((rr <= s_rho).mean())
    log(f"[3] random-partition null: n={len(rand_rows)} rho range [{rr.min():+.4f},"
        f"{rr.max():+.4f}] median {np.median(rr):+.4f}; sensor sits at the "
        f"{100*pct_below:.1f}th percentile")

    # condition on leverage: nearest-leverage neighbours of the sensor partition
    sl_lev = sensor["median_leverage"]
    near = np.argsort(np.abs(rl - sl_lev))[:40]
    near_rho = rr[near]
    log(f"[3] 40 random partitions with the closest leverage to the sensor set "
        f"(lev {rl[near].min():.4f}-{rl[near].max():.4f}): rho median "
        f"{np.median(near_rho):+.4f}, range [{near_rho.min():+.4f},{near_rho.max():+.4f}]; "
        f"sensor {s_rho:+.4f} is at percentile {100*(near_rho<=s_rho).mean():.1f}")
    # OLS of rho on leverage across the random null -> expected rho at sensor leverage
    A = np.vstack([np.ones_like(rl), rl, rl ** 2]).T
    coef, *_ = np.linalg.lstsq(A, rr, rcond=None)
    pred = float(coef @ [1, sl_lev, sl_lev ** 2])
    resid_sd = float(np.std(rr - A @ coef, ddof=3))
    log(f"[3] quadratic fit rho~leverage over the random null predicts rho={pred:+.4f} "
        f"at the sensor's leverage; residual sd {resid_sd:.4f}; sensor is "
        f"{(s_rho-pred)/resid_sd:+.2f} sd from that prediction")

    res["placebo_null"] = {
        "sensor_fe": {k: sensor[k] for k in ("n", "rho", "r2", "ci95", "median_leverage")},
        "length_matched_permutations": perm_rows,
        "sensor_rank_from_bottom_of_12": rank,
        "perm_rho_min": round(float(rhos.min()), 4),
        "perm_rho_median": round(float(np.median(rhos)), 4),
        "perm_rho_max": round(float(rhos.max()), 4),
        "random_partitions_n": len(rand_rows),
        "random_rho_min": round(float(rr.min()), 4),
        "random_rho_median": round(float(np.median(rr)), 4),
        "random_rho_max": round(float(rr.max()), 4),
        "sensor_percentile_in_random_null": round(100 * pct_below, 2),
        "leverage_matched_40_neighbours": {
            "leverage_range": [round(float(rl[near].min()), 4), round(float(rl[near].max()), 4)],
            "rho_median": round(float(np.median(near_rho)), 4),
            "rho_min": round(float(near_rho.min()), 4),
            "rho_max": round(float(near_rho.max()), 4),
            "sensor_percentile": round(float(100 * (near_rho <= s_rho).mean()), 2)},
        "rho_predicted_at_sensor_leverage_quadratic": round(pred, 4),
        "residual_sd_of_that_fit": round(resid_sd, 4),
        "sensor_deviation_in_sd": round(float((s_rho - pred) / resid_sd), 2),
    }

    # ── 4. other trend variants (independent re-derivation) ────────────────
    log("\n[4] trend variants")
    var = {}
    var["baseline_full_record"] = st_refit
    var["sensor_epoch_fixed_effects"] = {k: sensor[k] for k in ("n", "rho", "r2", "ci95")}
    for lbl, sub, mny in [
        ("drop_2003", yr != 2003, MIN_YEARS),
        ("drop_all_L7_1999_2012", ~((yr >= 1999) & (yr <= 2012)), MIN_YEARS),
        ("L5_only_1985_1998", yr <= 1998, 5),
        ("L7_only_1999_2012", (yr >= 1999) & (yr <= 2012), 5),
        ("L8_only_2013_2021", (yr >= 2013) & (yr <= 2021), 5),
        ("hugonnet_window_2000_2019", (yr >= 2000) & (yr <= 2019), MIN_YEARS),
        ("drop_2003_and_2004", ~np.isin(yr, [2003, 2004]), MIN_YEARS),
        ("post2002_only_2003_2024", yr >= 2003, MIN_YEARS),
        ("pre2003_only_1985_2002", yr <= 2002, MIN_YEARS),
    ]:
        st, _, _, _, _ = variant_rho(None, sub=sub, min_years=mny, boot=True)
        var[lbl] = {k: st[k] for k in ("n", "rho", "r2", "ci95")}
        log(f"    {lbl:<28} n={st['n']:>6} rho={st['rho']:+.4f} R2={st['r2']:.4f} "
            f"ci={st['ci95']}")
    res["trend_variants"] = var

    # ── 5. within-glacier boundary step test ───────────────────────────────
    # residual from each glacier's own baseline line, expressed in pp of db_area
    log("\n[5] boundary step test (within-glacier paired differences)")
    pred_a = np.zeros(len(clean))
    sxb = np.bincount(gcode, weights=P.x, minlength=P.N) / np.maximum(nobs, 1)
    syb = np.bincount(gcode, weights=P.y, minlength=P.N) / np.maximum(nobs, 1)
    sl_g = base_slope
    pred_a = syb[gcode] + sl_g[gcode] * (P.x - sxb[gcode])
    resid_pp = (P.y - pred_a) / db[gcode] * 100.0
    ok = np.isfinite(resid_pp)
    R = pd.DataFrame({"g": gcode[ok], "year": yr[ok], "r": resid_pp[ok]})
    R = R.drop_duplicates(["g", "year"])
    wide = R.pivot(index="g", columns="year", values="r")
    steps = []
    for y in range(1986, 2025):
        if y not in wide.columns or (y - 1) not in wide.columns:
            continue
        d2 = (wide[y] - wide[y - 1]).dropna()
        steps.append({"from": y - 1, "to": y, "n_paired": int(len(d2)),
                      "median_paired_jump_pp": round(float(d2.median()), 4),
                      "mean_paired_jump_pp": round(float(d2.mean()), 4)})
    sdf = pd.DataFrame(steps)
    sdf["abs_rank"] = sdf["median_paired_jump_pp"].abs().rank(ascending=False).astype(int)
    for _, r in sdf.iterrows():
        flag = ""
        if r["to"] in (1999, 2013, 2022):
            flag = "  <== SENSOR BOUNDARY"
        elif r["to"] in (2003, 2004):
            flag = "  <== SLC"
        log(f"    {int(r['from'])}->{int(r['to'])} n={int(r['n_paired']):>6} "
            f"median {r['median_paired_jump_pp']:+7.3f} pp rank "
            f"{int(r['abs_rank'])}/{len(sdf)}{flag}")
    res["boundary_step_within_glacier"] = {
        "n_transitions": int(len(sdf)),
        "median_abs_jump_pp": round(float(sdf["median_paired_jump_pp"].abs().median()), 4),
        "transitions": sdf.to_dict("records"),
    }

    # ── 6. (c) interannual excursion constructions ─────────────────────────
    log("\n[6] interannual excursion constructions")
    def yoy_table(tab):
        t = tab.sort_values(["glac_id", "year"], kind="stable")
        g = t["glac_id"].to_numpy()
        a = t["ice_area_km2"].to_numpy()
        y = t["year"].to_numpy().astype(float)
        dd = t["glac_id"].map(dbfirst).to_numpy()
        same = g[1:] == g[:-1]
        d = np.abs(a[1:] - a[:-1])[same] / dd[1:][same] * 100.0
        gg = g[1:][same]
        dy = (y[1:] - y[:-1])[same]
        return pd.DataFrame({"glac_id": gg, "d": d, "dy": dy})

    con = {}
    for lbl, tab in [("raw", ser), ("clean", clean)]:
        t = yoy_table(tab)
        per = t.groupby("glac_id")["d"].median()
        con[f"median of per-glacier median |yoy|, {lbl}"] = round(float(per.median()), 4)
        con[f"mean of per-glacier median |yoy|, {lbl}"] = round(float(per.mean()), 4)
        con[f"median over pooled pairs, {lbl}"] = round(float(t["d"].median()), 4)
        con[f"mean over pooled pairs, {lbl}"] = round(float(t["d"].mean()), 4)
        pg = t.assign(dpy=t["d"] / t["dy"]).groupby("glac_id")["dpy"].median()
        con[f"median of per-glacier median |yoy| per elapsed yr, {lbl}"] = round(
            float(pg.median()), 4)
    for k, v in con.items():
        log(f"    {v:8.3f} pp   {k}")
    # 39-year signal
    span = clean.groupby("glac_id")["year"].agg(["min", "max"])
    sig39 = pd.Series(np.abs(base_slope) / db * 100.0, index=gid) * (
        span["max"] - span["min"]).reindex(gid)
    firstlast = clean.groupby("glac_id")["ice_area_km2"].agg(["first", "last"])
    fl = ((firstlast["last"] - firstlast["first"]).abs() /
          pd.Series(db, index=gid)) * 100.0
    log(f"    signal: median |slope|xspan = {sig39.median():.4f} pp ; "
        f"median |last-first| clean = {fl.median():.4f} pp")
    res["c_interannual"] = {
        "constructions_pp": con,
        "median_slope_times_span_pp": round(float(sig39.median()), 4),
        "median_abs_last_minus_first_clean_pp": round(float(fl.median()), 4),
        "n_glaciers": int(P.N),
        "asserted_12_1_pp_reproduced": False,
    }

    # ── 7. (b) zero census ─────────────────────────────────────────────────
    log("\n[7] zero census")
    cn = cen[~cen["shard"].isin(EXCLUDED_REGION_IDS)]
    tot = int(cn["n_rows"].sum()); z = int(cn["n_zero"].sum()); nn2 = int(cn["n_nan"].sum())
    log(f"    in-domain glacier-years {tot:,}  exact zeros {z:,} ({100*z/tot:.2f}%)  "
        f"NaN {nn2:,}")
    sv = cn[(cn["shard"] == 7) & (cn["year"] == 2003)]
    sv_pct = float(100 * sv["n_zero"].sum() / sv["n_rows"].sum())
    log(f"    Svalbard 2003: {int(sv['n_zero'].sum())}/{int(sv['n_rows'].sum())} zero "
        f"= {sv_pct:.3f}%")
    py = cn.groupby("year")[["n_rows", "n_zero", "n_below_cov"]].sum()
    py["pct_zero"] = 100 * py["n_zero"] / py["n_rows"]
    py["pct_below"] = 100 * py["n_below_cov"] / py["n_rows"]
    for y, r in py.iterrows():
        log(f"    {y}  zero {r['pct_zero']:6.2f}%  below-cov {r['pct_below']:6.2f}%")
    res["b_zeros"] = {
        "in_domain_glacier_years": tot, "n_exact_zero": z,
        "pct_exact_zero": round(100 * z / tot, 3), "n_nan": nn2,
        "svalbard_2003_pct_zero": round(sv_pct, 3),
        "svalbard_2003_n": int(sv["n_rows"].sum()),
        "pct_zero_by_year": {int(k): round(float(v), 3) for k, v in py["pct_zero"].items()},
        "pct_below_cov_by_year": {int(k): round(float(v), 3) for k, v in py["pct_below"].items()},
        "zeros_reach_the_headline_trend": bool(
            (clean["ice_area_km2"] == 0.0).sum() > 0),
        "n_zero_rows_surviving_coverage_filter": int((clean["ice_area_km2"] == 0.0).sum()),
    }

    # ── 8. formal structural-break (step-dummy) test at every candidate year ─
    # model:  area/db*100  ~  a + b*year + c*1[year >= Y]   per glacier.
    # c is the level shift estimated JOINTLY with the trend, so (unlike a
    # residual difference) it is not partly absorbed into the fitted slope.
    log("\n[8] step-dummy structural break: median level shift c at each candidate year")
    ypp = P.y / db[gcode] * 100.0
    x = P.x
    n_g = nobs.astype(float)
    Sx = np.bincount(gcode, weights=x, minlength=P.N)
    Sxx_ = np.bincount(gcode, weights=x * x, minlength=P.N)
    Sy = np.bincount(gcode, weights=ypp, minlength=P.N)
    Sxy_ = np.bincount(gcode, weights=x * ypp, minlength=P.N)
    xbar = Sx / n_g; ybar = Sy / n_g
    Sxx_c = Sxx_ - n_g * xbar ** 2
    Sxy_c = Sxy_ - n_g * xbar * ybar
    breaks = []
    for Y in range(1990, 2022):
        m = (yr >= Y)
        Sd = np.bincount(gcode[m], minlength=P.N).astype(float)
        Sxd = np.bincount(gcode[m], weights=x[m], minlength=P.N)
        Sdy = np.bincount(gcode[m], weights=ypp[m], minlength=P.N)
        dbar = Sd / n_g
        Sxd_c = Sxd - n_g * xbar * dbar
        Sdd_c = Sd - Sd ** 2 / n_g
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = Sxd_c / Sxx_c
            den = Sdd_c - Sxd_c ** 2 / Sxx_c
            c = (Sdy - n_g * dbar * ybar - beta * Sxy_c) / den
        good = np.isfinite(c) & (Sd >= 3) & ((n_g - Sd) >= 3) & (den > 1e-9) & enough
        breaks.append({"year": Y, "n": int(good.sum()),
                       "median_step_pp": round(float(np.median(c[good])), 4),
                       "mean_step_pp": round(float(np.mean(c[good])), 4)})
    bdf = pd.DataFrame(breaks)
    bdf["abs_rank"] = bdf["median_step_pp"].abs().rank(ascending=False).astype(int)
    for _, r in bdf.iterrows():
        f = ""
        if int(r["year"]) in (1999, 2013, 2022):
            f = "  <== SENSOR BOUNDARY"
        elif int(r["year"]) in (2003, 2004):
            f = "  <== SLC"
        log(f"    step at {int(r['year'])}: median {r['median_step_pp']:+8.3f} pp  "
            f"rank {int(r['abs_rank'])}/{len(bdf)}  n={int(r['n']):,}{f}")
    res["step_dummy_break_test"] = {
        "model": "area/db*100 ~ a + b*year + c*1[year>=Y], per glacier, median c",
        "median_abs_step_all_years_pp": round(float(bdf["median_step_pp"].abs().median()), 4),
        "sensor_boundary_1999": bdf.loc[bdf.year == 1999].to_dict("records")[0],
        "sensor_boundary_2013": bdf.loc[bdf.year == 2013].to_dict("records")[0],
        "largest_step_year": int(bdf.loc[bdf["median_step_pp"].abs().idxmax(), "year"]),
        "all_years": bdf.to_dict("records"),
    }

    # ── 9. epoch offsets (independent re-derivation of their splice test) ───
    log("\n[9] per-glacier mean residual by sensor epoch (splice offset)")
    ep = np.searchsorted(np.array([1999, 2013, 2022], dtype=yr.dtype), yr, side="right")
    off = {}
    for i, nm in enumerate(["L5", "L7", "L8", "L9"]):
        m = ep == i
        cnt = np.bincount(gcode[m], minlength=P.N)
        s = np.bincount(gcode[m], weights=resid_pp[m], minlength=P.N)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(cnt >= 2, s / np.maximum(cnt, 1), np.nan)
        mu = mu[np.isfinite(mu)]
        off[nm] = {"n": int(mu.size), "median_pp": round(float(np.median(mu)), 4),
                   "mean_pp": round(float(mu.mean()), 4),
                   "frac_negative": round(float((mu < 0).mean()), 4)}
        log(f"    {nm}: n={mu.size:,} median {np.median(mu):+.4f} pp  mean {mu.mean():+.4f} pp"
            f"  frac<0 {(mu<0).mean():.3f}")
    res["epoch_offsets_independent"] = off

    # ── 10. coverage-filter sensitivity (their caveat 5, untested by them) ──
    log("\n[10] does the headline depend on the outcome-dependent coverage filter?")
    cov = {}
    for lbl, mask in [("no_filter_zeros_kept", np.ones(len(ser), bool)),
                      ("drop_exact_zeros_only", ser["ice_area_km2"].to_numpy() > 0.0),
                      ("coverage_0.50", ser["ice_area_km2"].to_numpy() >= 0.50 * thr / COVERAGE_FRAC)]:
        t = ser[mask]
        g2, gc2 = np.unique(t["glac_id"].to_numpy(), return_inverse=True)
        db2 = t.groupby("glac_id")["db_area"].first().reindex(g2).to_numpy()
        P2 = Panel(gc2, t["year"].to_numpy(), t["ice_area_km2"].to_numpy(), db2, g2)
        s2, _, _, no2, _ = P2._fit(np.zeros(len(t), np.int64))
        s2 = np.where(no2 >= MIN_YEARS, s2, np.nan)
        fr2 = pd.Series(s2 / db2 * 100.0, index=g2)
        v = fr2.reindex(M["glac_id"]).to_numpy()
        st = rho_r2(v, dmd)
        cov[lbl] = st
        log(f"    {lbl:<24} n={st['n']:>6} rho={st['rho']:+.4f} R2={st['r2']:.4f}")
    res["coverage_filter_sensitivity"] = cov

    # ── 11. filter-consistency audit of the variants ───────────────────────
    log("\n[11] filter consistency across variants")
    n03 = np.bincount(gcode[yr == 2003], minlength=P.N)
    lost03 = int(((nobs - n03) < MIN_YEARS).sum() - (nobs < MIN_YEARS).sum())
    in_hug = np.isin(gid, M["glac_id"].to_numpy())
    lost03_hug = int((((nobs - n03) < MIN_YEARS) & (nobs >= MIN_YEARS) & in_hug).sum())
    log(f"    glaciers falling below {MIN_YEARS} clean years once 2003 is deleted: "
        f"{lost03:,} in domain, {lost03_hug:,} of them in the Hugonnet sample")
    st_lax, _, _, _, _ = variant_rho(None, sub=(yr != 2003), min_years=3, boot=False)
    log(f"    drop_2003 WITHOUT re-applying the 10-year minimum: n={st_lax['n']}, "
        f"rho={st_lax['rho']:+.4f}   (a2_4 reports n=24941, rho=0.3565)")
    disjoint = [r for r in perm_rows
                if not (set(r["cuts"]) & set(SENSOR_CUTS)) ]
    dr = np.array([r["rho"] for r in disjoint])
    log(f"    length-matched permutations whose cuts share NO year with the sensor "
        f"cuts {SENSOR_CUTS}: {len(disjoint)} of 12; rho "
        f"{np.sort(dr)}; median {np.median(dr):+.4f}; sensor {s_rho:+.4f} is below "
        f"{int((dr>s_rho).sum())} of {len(dr)}")
    log(f"    a2_4's headline placebo (placebo_B, cuts 1999/2008/2011) REUSES the "
        f"L5->L7 sensor boundary 1999")
    res["filter_consistency"] = {
        "glaciers_below_min_years_after_dropping_2003": lost03,
        "of_which_in_hugonnet_sample": lost03_hug,
        "drop_2003_n_with_consistent_min_years": var["drop_2003"]["n"],
        "drop_2003_rho_with_consistent_min_years": var["drop_2003"]["rho"],
        "drop_2003_n_without_min_years": st_lax["n"],
        "drop_2003_rho_without_min_years": st_lax["rho"],
        "a2_4_reported_n": 24941, "a2_4_reported_rho": 0.3565,
        "note": ("a2_4_sensor_epochs.py:308 computes slope_no2003 with ols_fit's "
                 "default min_n=3 while line 311 guards slope_noL7 with "
                 "min_years=10, so the two deletion variants are not filtered "
                 "alike and drop_2003 keeps glaciers fitted on 9 years."),
        "length_matched_placebos_disjoint_from_sensor_cuts": {
            "n": len(disjoint), "rhos": sorted(round(float(v), 4) for v in dr),
            "median": round(float(np.median(dr)), 4),
            "sensor_rho": s_rho,
            "n_disjoint_placebos_above_sensor": int((dr > s_rho).sum()),
        },
        "placebo_B_reuses_sensor_boundary_1999": True,
    }
    res["paired_step_median_abs_pp"] = round(
        float(sdf["median_paired_jump_pp"].abs().median()), 4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    log(f"\n[done] wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
