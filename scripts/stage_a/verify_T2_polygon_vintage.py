#!/usr/bin/env python3
"""Independent adversarial verification of Stage A / T2 (polygon vintage).

Written WITHOUT reusing the T2 script's code paths:
  * dates parsed with the stdlib ``datetime`` module (not numpy datetime64),
  * region files read with the pyarrow engine,
  * the per-(glac_id, year) series row is taken from the glacier's HOME region
    file (region_id) rather than "first file by sorted name",
  * every headline contrast is re-run with the confounds the T2 write-up
    asserts away: region composition, the exactly-0.0 area years, and the
    Greenland Periphery block that the src_date>=1990 cut silently removes.

Output: glacier_outputs/stage_a/verify_T2_polygon_vintage.json
"""
from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_T2_polygon_vintage.json"
CACHE = Path("/tmp/claude-1000/-home-bijanf-Documents-climate-shift/"
             "af421f45-4e74-442a-a8f9-ae39370775d0/scratchpad/t2_meta_cache.parquet")

COMBINED = PAPER / "global_results_combined.csv"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"

COV = 0.30
ALPHA = 0.05
MB_THR = 0.25
SEED = 20260731
BINS = [-np.inf, 1900, 1950, 1970, 1990, 2000, 2010, np.inf]
LABELS = ["<1900", "1900-1949", "1950-1969", "1970-1989", "1990-1999", "2000-2009", ">=2010"]

MS_RE = re.compile(r"'value'\s*:\s*(-?\d+)")
EPOCH = dt.datetime(1970, 1, 1)


def sha() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- date parsing
def _dec_year(d: dt.datetime) -> float:
    y = d.year
    start = dt.datetime(y, 1, 1)
    nxt = dt.datetime(y + 1, 1, 1)
    return y + (d - start).total_seconds() / (nxt - start).total_seconds()


def parse_one(v) -> float:
    """stdlib-only parse of a GLIMS date cell -> decimal year (NaN if unparsable)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    if not s:
        return np.nan
    if s.startswith("{"):
        m = MS_RE.search(s)
        if not m:
            return np.nan
        ms = int(m.group(1))
        # dt.timedelta handles years 1..9999; ms is milliseconds since 1970-01-01 UTC
        try:
            d = EPOCH + dt.timedelta(milliseconds=ms)
        except OverflowError:
            return np.nan
        return _dec_year(d)
    m = re.match(r"^(-?\d{1,4})-(\d{1,2})-(\d{1,2})", s)
    if not m:
        return np.nan
    y, mo, dd = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 1 or mo < 1 or mo > 12 or dd < 1:
        return np.nan
    try:
        d = dt.datetime(y, mo, dd)
    except ValueError:
        return np.nan
    return _dec_year(d)


# ---------------------------------------------------------------- data loading
USE = ["glac_id", "year", "ice_area_km2", "db_area", "src_date", "proc_desc"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    meta_rows, ser = [], []
    for f in sorted(PAPER.glob("global_areas_region_*.csv")):
        rnum = int(re.search(r"region_(\d+)\.csv$", f.name).group(1))
        try:
            d = pd.read_csv(f, usecols=USE, engine="pyarrow")
        except Exception:
            d = pd.read_csv(f, usecols=USE, low_memory=False)
        m = d.drop_duplicates("glac_id")[["glac_id", "src_date", "proc_desc", "db_area"]].copy()
        m["file_region"] = rnum
        meta_rows.append(m)
        s = d[["glac_id", "year", "ice_area_km2", "db_area"]].copy()
        s["file_region"] = np.int16(rnum)
        s["ice_area_km2"] = s["ice_area_km2"].astype("float32")
        s["db_area"] = s["db_area"].astype("float32")
        s["year"] = s["year"].astype("int16")
        ser.append(s)
        print(f"  {f.name}: {len(d):,} rows, {d['glac_id'].nunique():,} glaciers", flush=True)
    return pd.concat(meta_rows, ignore_index=True), pd.concat(ser, ignore_index=True)


def boot_stat(x, y, fn, rng, nb=2000):
    n = len(x)
    out = np.empty(nb)
    for i in range(nb):
        j = rng.integers(0, n, n)
        out[i] = fn(x[j], y[j])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def rho_of(x, y):
    return float(stats.spearmanr(x, y).statistic)


def r2_of(x, y):
    return float(stats.linregress(x, y).rvalue ** 2)


def mantel_haenszel(tables):
    """CMH odds ratio + chi2 for a list of 2x2 [[a,b],[c,d]] strata."""
    num = den = 0.0
    Esum = Vsum = Osum = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n == 0:
            continue
        num += a * d / n
        den += b * c / n
        r1, r2_, c1, c2 = a + b, c + d, a + c, b + d
        Osum += a
        Esum += r1 * c1 / n
        if n > 1:
            Vsum += r1 * r2_ * c1 * c2 / (n * n * (n - 1))
    orr = num / den if den > 0 else float("nan")
    chi2 = (abs(Osum - Esum) - 0.5) ** 2 / Vsum if Vsum > 0 else float("nan")
    p = float(stats.chi2.sf(chi2, 1)) if np.isfinite(chi2) else float("nan")
    return float(orr), float(chi2), p


def main() -> None:
    rng = np.random.default_rng(SEED)
    R: dict = {"git_sha": sha(), "task": "verify T2 polygon vintage (independent)"}

    comb = pd.read_csv(COMBINED, low_memory=False)
    print(f"[v] combined: {len(comb):,} glaciers, {comb['glacier_region'].nunique()} regions")

    print("[v] loading region files (pyarrow) ...", flush=True)
    meta, ser = load()
    CACHE.parent.mkdir(parents=True, exist_ok=True)

    # ---- parse src_date with the stdlib, on the UNIQUE strings only
    uniq = pd.Index(meta["src_date"].astype(str).unique())
    lut = {u: parse_one(u) for u in uniq}
    meta["src_yr"] = meta["src_date"].astype(str).map(lut)
    R["date_parse"] = {
        "n_unique_src_date_strings": int(len(uniq)),
        "n_unparsed_unique": int(sum(1 for v in lut.values() if not np.isfinite(v))),
        "method": "stdlib datetime; dict-form via timedelta(milliseconds=...) from 1970-01-01; "
                  "ISO via datetime(y,m,d); decimal year = y + elapsed/year_length",
    }

    # ---- one metadata row per glacier, preferring the HOME region file
    reg = comb.set_index("glac_id")["region_id"]
    meta["home"] = (meta["file_region"] == meta["glac_id"].map(reg)).astype(int)
    meta = meta.sort_values(["glac_id", "home"], ascending=[True, False]).drop_duplicates("glac_id")
    meta = meta.set_index("glac_id")

    meta[["src_yr", "proc_desc", "db_area"]].to_parquet(CACHE)
    df = comb.merge(meta[["src_yr", "proc_desc", "db_area"]].rename(
        columns={"db_area": "db_area_ser"}), left_on="glac_id", right_index=True, how="left")
    R["join"] = {
        "n_pop": int(len(df)),
        "n_with_src_yr": int(df["src_yr"].notna().sum()),
        "max_abs_db_area_mismatch_km2": float((df["db_area_km2"] - df["db_area_ser"]).abs().max()),
    }
    print(f"[v] joined src_date to {R['join']['n_with_src_yr']:,}/{len(df):,}")

    df["bin"] = pd.cut(df["src_yr"], bins=BINS, labels=LABELS, right=False)
    df["frac_rate"] = df["retreat_rate_km2_per_year"] / df["db_area_km2"].where(
        df["db_area_km2"] > 0) * 100.0

    # ================================================== 1. vintage distribution
    s = df["src_yr"].dropna()
    R["vintage_global"] = {
        "n": int(len(s)),
        "median": round(float(s.median()), 4),
        "min": round(float(s.min()), 4), "max": round(float(s.max()), 4),
        "n_pre_1950": int((s < 1950).sum()), "frac_pre_1950": round(float((s < 1950).mean()), 5),
        "n_pre_1900": int((s < 1900).sum()), "frac_pre_1900": round(float((s < 1900).mean()), 5),
        "n_ge_1990": int((s >= 1990).sum()),
    }
    print("[v] global median src_date", R["vintage_global"]["median"],
          "pre1950", R["vintage_global"]["n_pre_1950"], "pre1900", R["vintage_global"]["n_pre_1900"])

    pr = {}
    for r_, g in df.groupby("glacier_region"):
        v = g["src_yr"].dropna()
        pr[r_] = {"n": int(len(g)), "median_src": round(float(v.median()), 4),
                  "frac_pre_1950": round(float((v < 1950).mean()), 5),
                  "frac_pre_1900": round(float((v < 1900).mean()), 5)}
    R["vintage_per_region"] = pr

    # ================================================== 2. Aletsch (raw file grep)
    AL = "G008032E46504N"
    raw = pd.read_csv(PAPER / "global_areas_region_11.csv", low_memory=False)
    a = raw[raw["glac_id"] == AL].sort_values("year")
    al = {
        "n_rows_region11": int(len(a)),
        "db_area_km2": round(float(a["db_area"].iloc[0]), 4),
        "db_area_unique": int(a["db_area"].nunique()),
        "src_date_raw": str(a["src_date"].iloc[0]),
        "src_yr": round(parse_one(a["src_date"].iloc[0]), 4),
        "area_2012": round(float(a.loc[a.year == 2012, "ice_area_km2"].iloc[0]), 4),
        "area_2013": round(float(a.loc[a.year == 2013, "ice_area_km2"].iloc[0]), 4),
        "min_area": round(float(a["ice_area_km2"].min()), 4),
        "max_area": round(float(a["ice_area_km2"].max()), 4),
        "min_coverage": round(float((a["ice_area_km2"] / a["db_area"]).min()), 4),
        "n_years": int(len(a)),
        "n_years_clean_table": int(comb.loc[comb.glac_id == AL, "n_years_clean"].iloc[0]),
        "rgi_area_km2": (None if pd.isna(comb.loc[comb.glac_id == AL, "rgi_area_km2"].iloc[0])
                         else float(comb.loc[comb.glac_id == AL, "rgi_area_km2"].iloc[0])),
    }
    al["asserted_105_6"] = abs(al["db_area_km2"] - 105.6) < 0.05
    al["asserted_40_9_2012"] = abs(al["area_2012"] - 40.9) < 0.05
    al["asserted_87_1_2013"] = abs(al["area_2013"] - 87.1) < 0.05
    R["aletsch"] = al
    print("[v] Aletsch:", al["db_area_km2"], al["area_2012"], al["area_2013"], al["src_yr"])
    del raw

    # ================================================== series, home-region rule
    ser["is_home"] = (ser["file_region"] == ser["glac_id"].map(reg).fillna(-1)).astype("int8")
    ser = ser.sort_values(["glac_id", "year", "is_home"], ascending=[True, True, False])
    ser = ser.drop_duplicates(["glac_id", "year"], keep="first")
    ser = ser[ser["glac_id"].isin(set(comb["glac_id"])) & (ser["db_area"] > 0)].copy()
    ser["cov"] = ser["ice_area_km2"] / ser["db_area"]
    ser["zero"] = ser["ice_area_km2"] == 0
    print(f"[v] series after home-rule dedup + population filter: {len(ser):,} glacier-years, "
          f"{ser['glac_id'].nunique():,} glaciers; exact-zero share {ser['zero'].mean():.4f}")
    R["series"] = {"n_glacier_years": int(len(ser)),
                   "n_glaciers": int(ser["glac_id"].nunique()),
                   "frac_exact_zero_area": round(float(ser["zero"].mean()), 5)}

    # ---- FILL TEST, three variants (T2 uses variant A only)
    gA = ser.groupby("glac_id")["cov"].median().rename("fill_all")
    nz = ser[~ser["zero"]]
    gB = nz.groupby("glac_id")["cov"].median().rename("fill_nonzero")
    kp = ser[ser["cov"] > COV]
    gC = kp.groupby("glac_id")["cov"].median().rename("fill_retained")
    gmax = ser.groupby("glac_id")["cov"].max().rename("fill_max")
    zfrac = ser.groupby("glac_id")["zero"].mean().rename("zero_frac")
    fills = pd.concat([gA, gB, gC, gmax, zfrac], axis=1)
    dfi = df.set_index("glac_id").join(fills)
    fill_bins = []
    for lab, g in dfi.groupby("bin", observed=True):
        fill_bins.append({
            "bin": str(lab), "n": int(len(g)),
            "median_fill_all_years": round(float(g["fill_all"].median()), 4),
            "median_fill_excl_exact_zero": round(float(g["fill_nonzero"].median()), 4),
            "median_fill_retained_years_only": round(float(g["fill_retained"].median()), 4),
            "median_max_fill": round(float(g["fill_max"].median()), 4),
            "mean_frac_years_exactly_zero": round(float(g["zero_frac"].mean()), 4),
            "frac_max_fill_below_0.8": round(float((g["fill_max"] < 0.8).mean()), 4),
        })
    R["fill_test_variants"] = fill_bins
    print("\n[v] fill by vintage bin  (all / excl-zero / retained-only / max):")
    for b in fill_bins:
        print(f"    {b['bin']:<10s} n={b['n']:>6,d}  {b['median_fill_all_years']:.3f}  "
              f"{b['median_fill_excl_exact_zero']:.3f}  {b['median_fill_retained_years_only']:.3f}  "
              f"{b['median_max_fill']:.3f}   zeroyrs={b['mean_frac_years_exactly_zero']:.3f}")

    # within-region fill contrast (old vs modern) -- is fill a vintage effect or a region effect?
    fw = []
    for r_, g in dfi.groupby("glacier_region"):
        o = g[g["src_yr"] < 1950]
        n_ = g[g["src_yr"] >= 1990]
        if len(o) >= 30 and len(n_) >= 30:
            fw.append({"region": r_, "n_old": int(len(o)), "n_new": int(len(n_)),
                       "fill_retained_old": round(float(o["fill_retained"].median()), 4),
                       "fill_retained_new": round(float(n_["fill_retained"].median()), 4),
                       "fill_all_old": round(float(o["fill_all"].median()), 4),
                       "fill_all_new": round(float(n_["fill_all"].median()), 4)})
    R["fill_within_region_old_vs_new"] = fw
    print("\n[v] within-region fill (retained years only), pre1950 vs >=1990:")
    for x in fw:
        print(f"    {x['region']:<24s} old {x['fill_retained_old']:.3f} (n{x['n_old']:>5,d})  "
              f"new {x['fill_retained_new']:.3f} (n{x['n_new']:>5,d})")

    # ---- jump analysis (independent)
    k = kp.sort_values(["glac_id", "year"]).copy()
    k["dy"] = k.groupby("glac_id")["year"].diff()
    k["prev"] = k.groupby("glac_id")["ice_area_km2"].shift(1)
    con = k[k["dy"] == 1].copy()
    con["rel"] = (con["ice_area_km2"] - con["prev"]).abs() / np.maximum(con["ice_area_km2"], con["prev"])
    jmax = con.groupby("glac_id")["rel"].max()
    jmed = con.groupby("glac_id")["rel"].median()
    aj = float(jmax.loc[AL])
    R["jumps"] = {
        "n_glaciers": int(len(jmax)),
        "aletsch_max_rel_jump": round(aj, 5),
        "median_max_rel_jump": round(float(jmax.median()), 5),
        "frac_exceeding_aletsch": round(float((jmax >= aj).mean()), 5),
        "n_exceeding_0.5": int((jmax >= 0.5).sum()),
        "frac_exceeding_0.5": round(float((jmax >= 0.5).mean()), 5),
        "median_of_per_glacier_median_jump": round(float(jmed.median()), 5),
        "aletsch_median_jump": round(float(jmed.loc[AL]), 5),
    }
    jj = df.set_index("glac_id").join(jmax.rename("jmax")).dropna(subset=["jmax", "src_yr"])
    jj = jj.copy()
    jj["sd"] = jj["src_yr"] - jj.groupby("glacier_region")["src_yr"].transform("mean")
    jj["jd"] = jj["jmax"] - jj.groupby("glacier_region")["jmax"].transform("mean")
    R["jumps"]["spearman_src_vs_maxjump_pooled"] = round(rho_of(jj["src_yr"], jj["jmax"]), 5)
    R["jumps"]["spearman_src_vs_maxjump_region_demeaned"] = round(rho_of(jj["sd"], jj["jd"]), 5)
    print(f"\n[v] jumps: Aletsch max {aj:.4f}; median max {jmax.median():.4f}; "
          f"frac>=0.5 {float((jmax>=0.5).mean()):.4f}; frac>=Aletsch {float((jmax>=aj).mean()):.4f}")

    # ================================================== 3. vintage vs frac rate
    v = df.dropna(subset=["src_yr", "frac_rate"]).copy()
    v = v[np.isfinite(v["frac_rate"])]
    v["sd"] = v["src_yr"] - v.groupby("glacier_region")["src_yr"].transform("mean")
    v["rd"] = v["frac_rate"] - v.groupby("glacier_region")["frac_rate"].transform("mean")
    out3 = {
        "n": int(len(v)),
        "spearman_pooled": round(rho_of(v["src_yr"], v["frac_rate"]), 5),
        "spearman_region_demeaned": round(rho_of(v["sd"], v["rd"]), 5),
    }
    # leverage check: the OLS coefficient on raw src_date is dominated by the
    # 1450/1600/1660 placeholder dates. Re-run on (a) rank(src_date) and
    # (b) src_date >= 1900 only.
    try:
        import statsmodels.formula.api as smf
        v["src_c"] = (v["src_yr"] - 2000.0) / 10.0
        m = smf.ols("frac_rate ~ src_c + C(glacier_region)", data=v).fit(cov_type="HC3")
        out3["ols_FE_coef_per_decade"] = round(float(m.params["src_c"]), 6)
        out3["ols_FE_se"] = round(float(m.bse["src_c"]), 6)
        out3["ols_FE_p"] = float(m.pvalues["src_c"])
        v2 = v[v["src_yr"] >= 1900].copy()
        m2 = smf.ols("frac_rate ~ src_c + C(glacier_region)", data=v2).fit(cov_type="HC3")
        out3["ols_FE_coef_per_decade_src_ge_1900"] = round(float(m2.params["src_c"]), 6)
        out3["ols_FE_p_src_ge_1900"] = float(m2.pvalues["src_c"])
        out3["n_src_ge_1900"] = int(len(v2))
        v3 = v.copy()
        v3["src_rank"] = v3["src_yr"].rank(pct=True)
        m3 = smf.ols("frac_rate ~ src_rank + C(glacier_region)", data=v3).fit(cov_type="HC3")
        out3["ols_FE_coef_on_pct_rank"] = round(float(m3.params["src_rank"]), 6)
        out3["ols_FE_p_on_pct_rank"] = float(m3.pvalues["src_rank"])
    except Exception as e:
        out3["ols_error"] = str(e)
    # db_area-free comparator: endpoint fractional loss
    fl = df.dropna(subset=["src_yr", "ice_area_1990", "ice_area_2024"]).copy()
    fl = fl[fl["ice_area_1990"] > 0]
    fl["floss"] = 1.0 - fl["ice_area_2024"] / fl["ice_area_1990"]
    fl = fl[np.isfinite(fl["floss"])]
    fl["sd"] = fl["src_yr"] - fl.groupby("glacier_region")["src_yr"].transform("mean")
    fl["fd"] = fl["floss"] - fl.groupby("glacier_region")["floss"].transform("mean")
    out3["db_area_free_endpoint_loss"] = {
        "n": int(len(fl)),
        "spearman_pooled": round(rho_of(fl["src_yr"], fl["floss"]), 5),
        "spearman_region_demeaned": round(rho_of(fl["sd"], fl["fd"]), 5),
        "note": "positive rho = later polygon -> MORE loss. Compare with frac_rate "
                "(negative for loss): a consistent deflation mechanism requires the two "
                "region-demeaned signs to be OPPOSITE.",
    }
    R["vintage_vs_rate"] = out3
    print(f"\n[v] vintage vs frac_rate: pooled {out3['spearman_pooled']:+.4f}, "
          f"demeaned {out3['spearman_region_demeaned']:+.4f}; "
          f"OLS FE {out3.get('ols_FE_coef_per_decade')} "
          f"(src>=1900 only: {out3.get('ols_FE_coef_per_decade_src_ge_1900')})")
    print(f"[v] db_area-free endpoint loss: pooled "
          f"{out3['db_area_free_endpoint_loss']['spearman_pooled']:+.4f}, demeaned "
          f"{out3['db_area_free_endpoint_loss']['spearman_region_demeaned']:+.4f}")

    # ================================================== 4. headline rho / R2
    mt = pd.read_csv(MATCHED, low_memory=False)
    mt = mt.merge(meta[["src_yr", "proc_desc"]], left_on="glac_id", right_index=True, how="left")
    mt["frac_rate"] = mt["retreat_rate_km2_per_year"] / mt["db_area_km2"].where(
        mt["db_area_km2"] > 0) * 100.0
    b = mt.dropna(subset=["frac_rate", "dmdtda"])
    b = b[np.isfinite(b["frac_rate"]) & np.isfinite(b["dmdtda"])].copy()
    print(f"\n[v] matched baseline n={len(b):,} rho={rho_of(b['frac_rate'], b['dmdtda']):.5f} "
          f"R2={r2_of(b['frac_rate'], b['dmdtda']):.5f}")

    def cell(g, name, boot=True):
        x = g["frac_rate"].to_numpy(float)
        y = g["dmdtda"].to_numpy(float)
        o = {"n": int(len(g)), "rho": round(rho_of(x, y), 5), "r2": round(r2_of(x, y), 5)}
        if boot and len(g) >= 50:
            lo, hi = boot_stat(x, y, r2_of, rng, nb=1000)
            o["r2_ci95"] = [round(lo, 5), round(hi, 5)]
            o["r2_ci_contains_one_sixth"] = bool(lo <= 1 / 6 <= hi)
            lo2, hi2 = boot_stat(x, y, rho_of, rng, nb=1000)
            o["rho_ci95"] = [round(lo2, 5), round(hi2, 5)]
        o["r2_point_below_one_sixth"] = bool(o["r2"] < 1 / 6)
        return name, o

    cells = {}
    for nm, g in [
        ("all_matched", b),
        ("n25_only", b[b["n_years_clean"] >= 25]),
        ("src_ge_1990", b[b["src_yr"] >= 1990]),
        ("src_ge_1990_and_n25", b[(b["src_yr"] >= 1990) & (b["n_years_clean"] >= 25)]),
        ("src_lt_1990", b[b["src_yr"] < 1990]),
        # counterfactual: is the gain "modern polygon" or "not Greenland"?
        ("n25_and_not_greenland", b[(b["n_years_clean"] >= 25)
                                    & (b["glacier_region"] != "Greenland Periphery")]),
        ("n25_and_not_greenland_not_lowlat_not_nz",
         b[(b["n_years_clean"] >= 25)
           & (~b["glacier_region"].isin(["Greenland Periphery", "Low Latitudes",
                                         "New Zealand", "Central Europe"]))]),
        ("src_ge_1990_and_n25_excl_greenland",
         b[(b["src_yr"] >= 1990) & (b["n_years_clean"] >= 25)
           & (b["glacier_region"] != "Greenland Periphery")]),
        # provenance-based (not date-based) definition of "not an LIA polygon"
        ("n25_and_no_LIA_procdesc",
         b[(b["n_years_clean"] >= 25)
           & (~b["proc_desc"].fillna("").str.contains("LIA|Little Ice Age|morraine|moraine",
                                                      case=False, regex=True))]),
    ]:
        k_, o = cell(g, nm)
        cells[k_] = o
        print(f"    {nm:<42s} n={o['n']:>6,d} rho={o['rho']:+.4f} R2={o['r2']:.4f} "
              f"{o.get('r2_ci95','')}")
    R["headline_cells"] = cells

    # src_date cutoff sweep -- was 1990 tuned?
    sweep = []
    for cut in [1950, 1960, 1970, 1980, 1985, 1990, 1995, 2000, 2005]:
        g = b[(b["src_yr"] >= cut) & (b["n_years_clean"] >= 25)]
        if len(g) < 200:
            continue
        sweep.append({"cutoff": cut, "n": int(len(g)),
                      "rho": round(rho_of(g["frac_rate"], g["dmdtda"]), 5),
                      "r2": round(r2_of(g["frac_rate"], g["dmdtda"]), 5)})
    R["src_date_cutoff_sweep_with_n25"] = sweep
    print("\n[v] cutoff sweep (with n_years_clean>=25):")
    for x in sweep:
        print(f"    >= {x['cutoff']}  n={x['n']:>6,d}  rho={x['rho']:+.4f}  R2={x['r2']:.4f}")

    # region composition reweighting of the decisive cell
    tgt = b["glacier_region"].value_counts(normalize=True)
    dec = b[(b["src_yr"] >= 1990) & (b["n_years_clean"] >= 25)]
    grp = {r_: g for r_, g in dec.groupby("glacier_region")}
    regs = [r_ for r_ in tgt.index if r_ in grp and len(grp[r_]) >= 5]
    p = np.array([tgt[r_] for r_ in regs]); p = p / p.sum()
    rws_r2, rws_rho = [], []
    for _ in range(400):
        pick = rng.choice(len(regs), size=len(dec), p=p)
        xs, ys = [], []
        for i, r_ in enumerate(regs):
            kk = int((pick == i).sum())
            if kk == 0:
                continue
            g = grp[r_]
            j = rng.integers(0, len(g), kk)
            xs.append(g["frac_rate"].to_numpy(float)[j]); ys.append(g["dmdtda"].to_numpy(float)[j])
        X, Y = np.concatenate(xs), np.concatenate(ys)
        rws_r2.append(r2_of(X, Y)); rws_rho.append(rho_of(X, Y))
    rws_r2 = np.array(rws_r2); rws_rho = np.array(rws_rho)
    R["decisive_cell_reweighted_to_full_region_mix"] = {
        "n_reps": 400,
        "r2_mean": round(float(rws_r2.mean()), 5),
        "r2_pct2.5": round(float(np.percentile(rws_r2, 2.5)), 5),
        "r2_pct97.5": round(float(np.percentile(rws_r2, 97.5)), 5),
        "rho_mean": round(float(rws_rho.mean()), 5),
        "frac_reps_r2_above_one_sixth": round(float((rws_r2 > 1 / 6).mean()), 4),
        "regions_used": regs,
        "note": "src>=1990 & n_years_clean>=25 glaciers resampled to the region shares of the "
                "full matched set: removes the composition shift the vintage cut induces",
    }
    print(f"\n[v] decisive cell reweighted to full region mix: R2 = {rws_r2.mean():.4f} "
          f"[{np.percentile(rws_r2,2.5):.4f},{np.percentile(rws_r2,97.5):.4f}], "
          f"frac reps > 1/6 = {(rws_r2>1/6).mean():.3f}")

    # Is the decisive cell "modern polygons", or just "a big low-signal region
    # block removed"?  Leave-one-region-out on the Methods-compliant cell.
    n25 = b[b["n_years_clean"] >= 25]
    loo = []
    for r_ in sorted(n25["glacier_region"].unique()):
        g = n25[n25["glacier_region"] != r_]
        loo.append({"dropped_region": r_, "n_dropped": int((n25["glacier_region"] == r_).sum()),
                    "n": int(len(g)), "r2": round(r2_of(g["frac_rate"], g["dmdtda"]), 5),
                    "rho": round(rho_of(g["frac_rate"], g["dmdtda"]), 5)})
    loo.sort(key=lambda z: -z["r2"])
    R["leave_one_region_out_on_n25_cell"] = {
        "baseline_n25_r2": round(r2_of(n25["frac_rate"], n25["dmdtda"]), 5),
        "vintage_cell_r2_for_reference": cells["src_ge_1990_and_n25"]["r2"],
        "rows": loo,
        "n_LOO_cells_above_one_sixth": int(sum(z["r2"] > 1 / 6 for z in loo)),
        "note": "if simply deleting one region beats the vintage restriction, the vintage "
                "restriction is a region-composition operation, not a provenance correction",
    }
    print("\n[v] leave-one-region-out R2 on the n_years_clean>=25 cell "
          f"(baseline {r2_of(n25['frac_rate'], n25['dmdtda']):.4f}, "
          f"vintage cell {cells['src_ge_1990_and_n25']['r2']:.4f}):")
    for z in loo[:5]:
        print(f"    drop {z['dropped_region']:<24s} n={z['n']:>6,d}  R2={z['r2']:.4f}")
    # what does the src<1990 cut actually delete?
    dropped = b[b["src_yr"] < 1990]
    R["what_the_vintage_cut_deletes"] = {
        "n_deleted_from_matched": int(len(dropped)),
        "region_shares_of_deleted": {k: round(float(v), 4) for k, v in
                                     dropped["glacier_region"].value_counts(normalize=True).head(6).items()},
        "greenland_share_of_deleted": round(float(
            (dropped["glacier_region"] == "Greenland Periphery").mean()), 4),
    }
    print("[v] the src<1990 cut deletes "
          f"{len(dropped):,} matched glaciers, "
          f"{R['what_the_vintage_cut_deletes']['greenland_share_of_deleted']*100:.1f}% of them "
          "Greenland Periphery")

    # region-demeaned R2 of each cell
    def dm_r2(g):
        x = g["frac_rate"] - g.groupby("glacier_region")["frac_rate"].transform("mean")
        y = g["dmdtda"] - g.groupby("glacier_region")["dmdtda"].transform("mean")
        return round(r2_of(x.to_numpy(float), y.to_numpy(float)), 5)
    R["region_demeaned_r2"] = {
        "all_matched": dm_r2(b),
        "n25_only": dm_r2(b[b["n_years_clean"] >= 25]),
        "src_ge_1990_and_n25": dm_r2(dec),
    }
    print("[v] region-demeaned R2:", R["region_demeaned_r2"])

    # ================================================== 5. blind fraction
    bl = mt.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
    bl["blind"] = (bl["retreat_p"] >= ALPHA) & (bl["dmdtda"].abs() > MB_THR)
    old = bl["src_yr"] < 1990
    tabs, rows = [], []
    for r_, g in bl.groupby("glacier_region"):
        o = g[g["src_yr"] < 1990]; n_ = g[g["src_yr"] >= 1990]
        if len(o) >= 30 and len(n_) >= 30:
            a_, b_ = int(o["blind"].sum()), int((~o["blind"]).sum())
            c_, d_ = int(n_["blind"].sum()), int((~n_["blind"]).sum())
            tabs.append((a_, b_, c_, d_))
            rows.append({"region": r_, "n_old": len(o), "n_new": len(n_),
                         "blind_old": round(float(o["blind"].mean()), 4),
                         "blind_new": round(float(n_["blind"].mean()), 4),
                         "diff": round(float(o["blind"].mean() - n_["blind"].mean()), 4),
                         "fisher_p": float(stats.fisher_exact([[a_, b_], [c_, d_]]).pvalue)})
    orr, chi2, pmh = mantel_haenszel(tabs)
    R["blind"] = {
        "n": int(len(bl)), "n_blind": int(bl["blind"].sum()),
        "blind_fraction": round(float(bl["blind"].mean()), 5),
        "blind_frac_src_lt_1990": round(float(bl.loc[old, "blind"].mean()), 5),
        "n_src_lt_1990": int(old.sum()),
        "blind_frac_src_ge_1990": round(float(bl.loc[~old, "blind"].mean()), 5),
        "n_src_ge_1990": int((~old).sum()),
        "pointbiserial_r_src_vs_blind": round(float(stats.pointbiserialr(
            bl["blind"].astype(int), bl["src_yr"]).statistic), 5),
        "per_region": rows,
        "n_regions_tested": len(rows),
        "n_regions_old_MORE_blind": int(sum(r_["diff"] > 0 for r_ in rows)),
        "n_regions_old_LESS_blind": int(sum(r_["diff"] < 0 for r_ in rows)),
        "n_regions_significant_p05": int(sum(r_["fisher_p"] < 0.05 for r_ in rows)),
        "n_regions_significant_old_more_blind": int(
            sum(r_["fisher_p"] < 0.05 and r_["diff"] > 0 for r_ in rows)),
        "n_regions_significant_old_LESS_blind": int(
            sum(r_["fisher_p"] < 0.05 and r_["diff"] < 0 for r_ in rows)),
        "mantel_haenszel_OR_old_vs_new": round(orr, 4),
        "mantel_haenszel_chi2": round(chi2, 4),
        "mantel_haenszel_p": pmh,
    }
    print(f"\n[v] blind {int(bl['blind'].sum()):,}/{len(bl):,} = {bl['blind'].mean():.5f}; "
          f"pre1990 {bl.loc[old,'blind'].mean():.4f} (n={int(old.sum()):,}) vs "
          f">=1990 {bl.loc[~old,'blind'].mean():.4f} (n={int((~old).sum()):,})")
    print(f"[v] regions old-more-blind {R['blind']['n_regions_old_MORE_blind']} of "
          f"{R['blind']['n_regions_tested']}; CMH OR={orr:.3f} p={pmh:.3g}")

    # ================================================== 6. n_years_clean vs vintage
    ny = df.dropna(subset=["src_yr"]).copy()
    ny["sd"] = ny["src_yr"] - ny.groupby("glacier_region")["src_yr"].transform("mean")
    ny["nd"] = ny["n_years_clean"] - ny.groupby("glacier_region")["n_years_clean"].transform("mean")
    perreg = []
    for r_, g in ny.groupby("glacier_region"):
        o = g[g["src_yr"] < 1900]; n_ = g[g["src_yr"] >= 1990]
        if len(o) >= 30 and len(n_) >= 30:
            perreg.append({"region": r_, "n_old": len(o), "n_new": len(n_),
                           "frac_below25_pre1900": round(float((o["n_years_clean"] < 25).mean()), 4),
                           "frac_below25_ge1990": round(float((n_["n_years_clean"] < 25).mean()), 4),
                           "median_nyc_pre1900": float(o["n_years_clean"].median()),
                           "median_nyc_ge1990": float(n_["n_years_clean"].median())})
    R["n_years_clean_vs_vintage"] = {
        "spearman_pooled": round(rho_of(ny["src_yr"], ny["n_years_clean"]), 5),
        "spearman_region_demeaned": round(rho_of(ny["sd"], ny["nd"]), 5),
        "frac_below25_pre1900": round(float((ny.loc[ny["src_yr"] < 1900, "n_years_clean"] < 25).mean()), 5),
        "frac_below25_2000s": round(float((ny.loc[(ny["src_yr"] >= 2000) & (ny["src_yr"] < 2010),
                                                  "n_years_clean"] < 25).mean()), 5),
        "frac_below25_1950_1969": round(float((ny.loc[(ny["src_yr"] >= 1950) & (ny["src_yr"] < 1970),
                                                      "n_years_clean"] < 25).mean()), 5),
        "per_region_pre1900_vs_ge1990": perreg,
    }
    print("\n[v] n_years_clean vs vintage: pooled rho "
          f"{R['n_years_clean_vs_vintage']['spearman_pooled']:+.4f}, region-demeaned "
          f"{R['n_years_clean_vs_vintage']['spearman_region_demeaned']:+.4f}")
    for x in perreg:
        print(f"    {x['region']:<24s} <25yr: pre1900 {x['frac_below25_pre1900']:.3f} "
              f"(n{x['n_old']:>5,d}) vs >=1990 {x['frac_below25_ge1990']:.3f} (n{x['n_new']:>5,d})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, indent=2, default=str))
    print(f"\n[v] wrote {OUT}")


if __name__ == "__main__":
    main()
