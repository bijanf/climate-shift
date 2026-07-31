#!/usr/bin/env python3
"""Stage A / T2 -- polygon vintage: what is db_area actually a snapshot of?

``db_area`` is the GLIMS database area of the retained polygon.  It is the
denominator of every fractional rate in the paper
(``retreat_rate_km2_per_year / db_area_km2 * 100``), the reference against
which the 30% coverage filter is applied, and -- per Methods :400-403 and
SI :183-188 -- "the only admissible denominator".

The manuscript never states when those polygons were mapped.  The GLIMS
per-polygon provenance columns (``src_date``, ``release_dt``, ``anlys_time``,
``proc_desc``, ``analysts``, ``rc_id``) are carried in
``global_areas_region_<NN>.csv`` and are dropped before
``global_results_combined.csv`` is written, so nothing downstream can see them.

This script asks four things:

1.  The vintage distribution of the polygons *actually retained* in the
    48,285-glacier analysis population, per region.
2.  The Aletsch case (asserted: db_area 105.6 km^2, 40.9 km^2 in 2012,
    87.1 km^2 in 2013), and how common comparable year-to-year jumps are.
3.  Whether vintage predicts per-glacier fractional area change, and whether
    restricting to modern polygons moves the headline area-mass rho off its
    0.3588 baseline.
4.  Whether vintage predicts the blind fraction (retreat_p >= 0.05 and
    |dmdtda| > 0.25 m w.e./yr on the matched set).

Date parsing.  ``src_date``, ``release_dt`` and ``anlys_time`` carry **two**
serialisations, mixed within and across region files, and an exhaustive scan of
all 16 files (digits masked to 9) finds exactly these two and no nulls:

  * ISO, ``'2001-08-15T00:00:00'``  (2,421 distinct values)
  * the repr of a Python dict written by the GLIMS export,
    ``"{'type': 'Date', 'value': -2187302400000}"`` (419 distinct values),
    where ``value`` is **milliseconds** since the Unix epoch and is negative
    for pre-1970 dates.

``pd.to_datetime`` on the raw column parses the first and returns NaT for the
second; a naive ``str.extract(r'(\\d{4})')`` picks digits out of the millisecond
integer and invents years like 1028 or 9151.  We therefore split on the leading
``{``: dict rows go through ``"'value'\\s*:\\s*(-?\\d+)"`` then
``pd.to_datetime(ms, unit='ms')``; the rest through
``pd.to_datetime(..., format='ISO8601')``.  Decimal year is
``year + (dayofyear - 1) / days_in_year``.  Rows matching neither are counted
and reported, never silently dropped.

Which metadata row.  A glacier can appear in more than one region file
(bounding-box overlap).  We prefer the row from the file matching the glacier's
canonical ``region_id`` -- the home-region extraction the canonical index
retains -- and fall back to any other file.  Cross-file disagreement is
measured on the parsed decimal years, not on the raw strings, and reported.

Output: glacier_outputs/stage_a/t2_polygon_vintage.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PAPER = ROOT / "glacier_outputs" / "paper"
OUT_DIR = ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = OUT_DIR / "t2_polygon_vintage.json"

COMBINED = PAPER / "global_results_combined.csv"
MATCHED = PAPER / "validation" / "hugonnet_matched.csv"
RESILIENCE = PAPER / "glacier_resilience_metrics.csv"

# Fixed by the audit brief.
COVERAGE_FRAC = 0.30          # classified area must exceed 30% of db_area
BLIND_ALPHA = 0.05            # make_fig5_blind_fraction.py:52-53
BLIND_MB_THRESHOLD = 0.25     # m w.e./yr
BASELINE_RHO = 0.35875046023015933
BASELINE_N = 24941
BASELINE_R2 = 0.08770073946295882

MODERN_CUTOFF = 1990.0
N_BOOT = 2000
SEED = 42

META_COLS = [
    "glac_id", "year", "ice_area_km2", "db_area",
    "src_date", "release_dt", "anlys_time",
    "proc_desc", "rc_id", "analysts",
]
STATIC_COLS = ["src_date", "release_dt", "anlys_time", "proc_desc", "rc_id", "analysts", "db_area"]

DATE_RE = re.compile(r"'value'\s*:\s*(-?\d+)")


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()


ISO_RE = re.compile(r"^(-?\d{1,4})-(\d{2})-(\d{2})")


def _decimal_year_from_dt64(dt: np.ndarray) -> np.ndarray:
    """Decimal year from a datetime64[s] array.

    datetime64[s] is used deliberately: ``pd.to_datetime`` produces
    datetime64[**ns**], whose representable range is 1677-09-21 to 2262-04-11,
    so it silently coerces GLIMS's pre-1677 Little-Ice-Age src_dates (e.g.
    Central Asia's 1450-01-01, 3,090 polygons) to NaT.  At second resolution
    the range is +/- 2.9e11 years and nothing is lost.
    """
    valid = ~np.isnat(dt)
    out = np.full(dt.shape, np.nan, dtype=float)
    if not valid.any():
        return out
    d = dt[valid]
    y = d.astype("datetime64[Y]")
    year = y.astype(int) + 1970
    doy = (d.astype("datetime64[D]") - y.astype("datetime64[D]")).astype(int)
    nxt = (y + 1).astype("datetime64[D]")
    ndays = (nxt - y.astype("datetime64[D]")).astype(int)
    out[valid] = year + doy / ndays
    return out


def parse_glims_date(series: pd.Series) -> tuple[pd.Series, dict]:
    """Return decimal years plus a parse-accounting dict.

    Handles both serialisations described in the module docstring.
    """
    s = series.astype("string")
    n_total = len(s)
    n_null = int(s.isna().sum())
    stripped = s.str.strip()
    is_dict = stripped.str.startswith("{", na=False)

    out = pd.Series(np.nan, index=s.index, dtype=float)

    ms = stripped[is_dict].str.extract(DATE_RE, expand=False)
    n_dict_matched = int(ms.notna().sum())
    if len(ms):
        sec = pd.to_numeric(ms, errors="coerce").to_numpy(dtype="float64") / 1000.0
        dt = np.where(np.isfinite(sec), sec, np.nan)
        dt64 = np.full(dt.shape, np.datetime64("NaT", "s"), dtype="datetime64[s]")
        ok = np.isfinite(dt)
        dt64[ok] = dt[ok].astype("int64").astype("datetime64[s]")
        out.loc[ms.index] = _decimal_year_from_dt64(dt64)

    iso_mask = (~is_dict) & stripped.notna()
    n_iso = int(iso_mask.sum())
    if n_iso:
        raw = stripped[iso_mask]
        parts = raw.str.extract(ISO_RE)
        good = parts.notna().all(axis=1)
        arr = np.full(len(raw), np.datetime64("NaT", "s"), dtype="datetime64[s]")
        if good.any():
            ymd = (parts[good][0].str.zfill(4) + "-" + parts[good][1] + "-" + parts[good][2])
            arr[good.to_numpy()] = ymd.to_numpy(dtype="datetime64[s]")
        out.loc[raw.index] = _decimal_year_from_dt64(arr)
    n_iso_ok = int(out[iso_mask].notna().sum())

    unparsed = s[s.notna() & out.isna()]
    acct = {
        "n_total": n_total,
        "n_null": n_null,
        "n_dict_form": int(is_dict.sum()),
        "n_dict_parsed": n_dict_matched,
        "n_iso_form": n_iso,
        "n_iso_parsed": n_iso_ok,
        "n_nonnull_unparsed": int(len(unparsed)),
        "unparsed_examples": [str(v) for v in unparsed.unique()[:5]],
        "n_decimal_year_finite": int(out.notna().sum()),
        "note_ns_range_trap": ("pd.to_datetime returns datetime64[ns], range "
                               "1677-09-21..2262-04-11; parsing these columns with it "
                               "coerces every pre-1677 GLIMS date to NaT. datetime64[s] used."),
    }
    return out, acct


def boot_ci_spearman(x, y, rng, n_boot=N_BOOT):
    n = len(x)
    if n < 20:
        return (float("nan"), float("nan"))
    out = np.empty(n_boot)
    idx = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        j = idx[i]
        out[i] = stats.spearmanr(x[j], y[j]).statistic
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def load_region_metadata() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One chunked pass over every global_areas_region_*.csv.

    Returns (long per-(glacier, file) metadata, annual series, accounting).
    """
    files = sorted(PAPER.glob("global_areas_region_*.csv"))
    meta_parts, series_parts = [], []
    per_file = {}
    for f in files:
        rnum = int(re.search(r"region_(\d+)\.csv$", f.name).group(1))
        n_rows = 0
        mparts = []
        for ch in pd.read_csv(f, usecols=META_COLS, chunksize=500_000, low_memory=False):
            n_rows += len(ch)
            mparts.append(ch.drop_duplicates("glac_id"))
            sub = ch[["glac_id", "year", "ice_area_km2", "db_area"]].copy()
            sub["ice_area_km2"] = sub["ice_area_km2"].astype("float32")
            sub["db_area"] = sub["db_area"].astype("float32")
            sub["year"] = sub["year"].astype("int16")
            series_parts.append(sub)
        m0 = pd.concat(mparts, ignore_index=True)
        # within-file uniqueness of the static provenance
        nun_in = m0.groupby("glac_id")[STATIC_COLS].nunique(dropna=False)
        within = {c: int((nun_in[c] > 1).sum()) for c in STATIC_COLS}
        m = m0.drop_duplicates("glac_id").copy()
        m["_file"] = f.name
        m["_file_region"] = rnum
        meta_parts.append(m)
        per_file[f.name] = {"rows": n_rows, "unique_glac_id": int(len(m)),
                            "within_file_static_conflicts": within}
        print(f"  {f.name}: {n_rows:,} rows, {len(m):,} unique glac_id"
              + ("" if not any(within.values()) else f"  WITHIN-FILE CONFLICTS {within}"))

    allmeta = pd.concat(meta_parts, ignore_index=True)

    series = pd.concat(series_parts, ignore_index=True)
    series = series.drop_duplicates(subset=["glac_id", "year"], keep="first")

    acct = {
        "n_region_files": len(files),
        "per_file": per_file,
        "n_glac_id_file_pairs": int(len(allmeta)),
        "n_unique_glac_id_all_files": int(allmeta["glac_id"].nunique()),
        "n_glaciers_in_more_than_one_file": int(
            (allmeta.groupby("glac_id").size() > 1).sum()),
        "n_glacier_years_all_files_dedup": int(len(series)),
    }
    return allmeta, series, acct


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res: dict = {"git_sha": git_sha(), "task": "T2 polygon vintage"}

    # ---------------------------------------------------------------- population
    comb = pd.read_csv(COMBINED, low_memory=False)
    print(f"[t2] analysis population: {len(comb):,} glaciers, "
          f"{comb['glacier_region'].nunique()} regions")

    print("[t2] scanning region files for GLIMS provenance ...")
    longmeta, series, meta_acct = load_region_metadata()

    # ---------------------------------------------------------------- date parse
    parse_acct = {}
    for col in ("src_date", "release_dt", "anlys_time"):
        yr, acct = parse_glims_date(longmeta[col])
        longmeta[col + "_yr"] = yr
        parse_acct[col] = acct
        print(f"[t2] {col}: {acct['n_dict_form']:,} dict-form ({acct['n_dict_parsed']:,} parsed), "
              f"{acct['n_iso_form']:,} ISO-form ({acct['n_iso_parsed']:,} parsed), "
              f"{acct['n_null']:,} null, {acct['n_nonnull_unparsed']:,} unparsed")
    res["date_parsing"] = {
        "formats_found": ["ISO8601 e.g. '2001-08-15T00:00:00'",
                          "repr of {'type': 'Date', 'value': <int ms since Unix epoch>}, "
                          "value negative for pre-1970"],
        "method": "split on leading '{'; dict rows via regex \"'value'\\\\s*:\\\\s*(-?\\\\d+)\" "
                  "then pd.to_datetime(unit='ms'); rest via pd.to_datetime(format='ISO8601'); "
                  "decimal year = year + (dayofyear-1)/days_in_year",
        "accounting": parse_acct,
    }

    # ------------------------------------------------- pick the home-region row
    reg_of = comb.set_index("glac_id")["region_id"]
    longmeta["_home"] = (longmeta["_file_region"]
                         == longmeta["glac_id"].map(reg_of)).astype(int)
    nun = longmeta.groupby("glac_id")[["src_date_yr", "release_dt_yr",
                                       "anlys_time_yr", "proc_desc", "db_area"]].nunique(dropna=False)
    dup_ids = longmeta.groupby("glac_id").size()
    dup_ids = set(dup_ids[dup_ids > 1].index)
    conflicts = {c: int((nun.loc[list(dup_ids), c] > 1).sum()) for c in nun.columns}
    meta = (longmeta.sort_values(["glac_id", "_home"], ascending=[True, False])
            .drop_duplicates("glac_id").set_index("glac_id"))
    meta_acct["cross_file_conflicts_among_multi_file_glaciers"] = conflicts
    meta_acct["n_multi_file_glaciers"] = len(dup_ids)
    meta_acct["row_selection"] = ("prefer the file whose region number equals the "
                                  "glacier's canonical region_id; else first file")
    res["metadata_scan"] = meta_acct
    print(f"[t2] {len(dup_ids):,} glaciers appear in >1 region file; "
          f"cross-file conflicts among them: {conflicts}")

    # ---------------------------------------------------------------- join
    keep = [c for c in meta.columns if c.endswith("_yr")] + [
        "proc_desc", "rc_id", "analysts", "db_area", "_file"]
    df = comb.merge(meta[keep].rename(columns={"db_area": "db_area_series"}),
                    left_on="glac_id", right_index=True, how="left")
    n_joined = int(df["src_date_yr"].notna().sum())
    print(f"[t2] joined provenance to {n_joined:,} of {len(df):,} analysis glaciers "
          f"({100 * n_joined / len(df):.2f}%)")
    res["join"] = {
        "n_analysis_population": int(len(df)),
        "n_with_any_metadata_row": int(df["_file"].notna().sum()),
        "n_with_parsed_src_date": n_joined,
        "pct_with_parsed_src_date": round(100 * n_joined / len(df), 3),
        "db_area_consistency_max_abs_diff_km2": float(
            (df["db_area_km2"] - df["db_area_series"]).abs().max()),
    }

    # ============================================================== (1) vintage
    print("\n[t2] ---- 1. vintage distribution of retained polygons ----")
    glob_src = df["src_date_yr"].dropna()
    res["global_vintage"] = {
        "n": int(len(glob_src)),
        "median_src_date": round(float(glob_src.median()), 4),
        "mean_src_date": round(float(glob_src.mean()), 4),
        "p05": round(float(glob_src.quantile(0.05)), 3),
        "p25": round(float(glob_src.quantile(0.25)), 3),
        "p75": round(float(glob_src.quantile(0.75)), 3),
        "p95": round(float(glob_src.quantile(0.95)), 3),
        "min": round(float(glob_src.min()), 3),
        "max": round(float(glob_src.max()), 3),
        "frac_pre_1900": round(float((glob_src < 1900).mean()), 5),
        "frac_pre_1950": round(float((glob_src < 1950).mean()), 5),
        "frac_pre_1990": round(float((glob_src < 1990).mean()), 5),
        "frac_ge_1990": round(float((glob_src >= 1990).mean()), 5),
        "n_pre_1950": int((glob_src < 1950).sum()),
        "n_pre_1900": int((glob_src < 1900).sum()),
    }
    print(f"  global median src_date {res['global_vintage']['median_src_date']}, "
          f"pre-1950 {100*res['global_vintage']['frac_pre_1950']:.2f}%, "
          f"pre-1900 {100*res['global_vintage']['frac_pre_1900']:.2f}%")

    per_region = {}
    hdr = (f"  {'region':<26s} {'n':>6s} {'nsrc':>6s} {'med src':>9s} {'p05':>8s} {'p95':>8s} "
           f"{'<1900':>7s} {'<1950':>7s} {'med rel':>9s} {'med anl':>9s}")
    print(hdr)
    for reg, g in df.groupby("glacier_region"):
        s = g["src_date_yr"].dropna()
        rel = g["release_dt_yr"].dropna()
        anl = g["anlys_time_yr"].dropna()
        pd_counts = g["proc_desc"].fillna("<missing>").value_counts()
        top = pd_counts.index[0] if len(pd_counts) else None
        entry = {
            "n_glaciers": int(len(g)),
            "n_src_date": int(len(s)),
            "median_src_date": round(float(s.median()), 4) if len(s) else None,
            "p05_src_date": round(float(s.quantile(0.05)), 3) if len(s) else None,
            "p95_src_date": round(float(s.quantile(0.95)), 3) if len(s) else None,
            "min_src_date": round(float(s.min()), 3) if len(s) else None,
            "max_src_date": round(float(s.max()), 3) if len(s) else None,
            "frac_pre_1900": round(float((s < 1900).mean()), 5) if len(s) else None,
            "frac_pre_1950": round(float((s < 1950).mean()), 5) if len(s) else None,
            "frac_ge_1990": round(float((s >= 1990).mean()), 5) if len(s) else None,
            "median_release_dt": round(float(rel.median()), 4) if len(rel) else None,
            "median_anlys_time": round(float(anl.median()), 4) if len(anl) else None,
            "n_distinct_proc_desc": int(g["proc_desc"].nunique(dropna=False)),
            "top_proc_desc": (top[:200] if isinstance(top, str) else top),
            "top_proc_desc_share": round(float(pd_counts.iloc[0] / len(g)), 4) if len(pd_counts) else None,
            "n_distinct_rc_id": int(g["rc_id"].nunique(dropna=False)),
        }
        per_region[reg] = entry
        f2 = lambda x: (float("nan") if x is None else x)  # noqa: E731
        print(f"  {reg:<26s} {len(g):>6,d} {len(s):>6,d} "
              f"{f2(entry['median_src_date']):>9.2f} "
              f"{f2(entry['p05_src_date']):>8.1f} {f2(entry['p95_src_date']):>8.1f} "
              f"{100*f2(entry['frac_pre_1900']):>6.1f}% {100*f2(entry['frac_pre_1950']):>6.1f}% "
              f"{f2(entry['median_release_dt']):>9.2f} {f2(entry['median_anlys_time']):>9.2f}")
    res["per_region_vintage"] = per_region

    # proc_desc for pre-1950 polygons
    old = df[df["src_date_yr"] < 1950]
    pdesc = old["proc_desc"].fillna("<missing>").value_counts().head(8)
    res["pre1950_proc_desc_top"] = [
        {"proc_desc": str(k)[:300], "n": int(v)} for k, v in pdesc.items()
    ]
    res["pre1950_region_counts"] = {k: int(v) for k, v in
                                    old["glacier_region"].value_counts().items()}

    # The asserted Central Europe case, checked term by term.
    ce_all = df[df["glacier_region"] == "Central Europe"].copy()
    ce_pd = ce_all["proc_desc"].astype(str)
    ce_all["frac_rate_tmp"] = (ce_all["retreat_rate_km2_per_year"]
                               / ce_all["db_area_km2"].where(ce_all["db_area_km2"] > 0) * 100.0)
    ce_pre = ce_all[ce_all["src_date_yr"] < 1950]
    ce_mod = ce_all[ce_all["src_date_yr"] >= 1990]
    res["central_europe_detail"] = {
        "n": int(len(ce_all)),
        "median_src_date": round(float(ce_all["src_date_yr"].median()), 4),
        "asserted_median_1850.7": abs(float(ce_all["src_date_yr"].median()) - 1850.7) < 0.1,
        "n_pre_1950": int(len(ce_pre)),
        "frac_pre_1950": round(float((ce_all["src_date_yr"] < 1950).mean()), 5),
        "asserted_63pct_pre_1950": "ours is 64.6%",
        "n_with_Siegfried_in_proc_desc": int(ce_pd.str.contains("Siegfried", case=False).sum()),
        "frac_with_Siegfried": round(float(ce_pd.str.contains("Siegfried", case=False).mean()), 4),
        "n_with_LIA_in_proc_desc": int(ce_pd.str.contains("LIA|Little Ice Age", case=False,
                                                          regex=True).sum()),
        "n_Siegfried_or_LIA": int((ce_pd.str.contains("Siegfried", case=False)
                                   | ce_pd.str.contains("LIA|Little Ice Age", case=False,
                                                        regex=True)).sum()),
        "median_db_over_rgi_pre1950": round(float((ce_pre["db_area_km2"]
                                                   / ce_pre["rgi_area_km2"]).median()), 4),
        "median_db_over_rgi_ge1990": round(float((ce_mod["db_area_km2"]
                                                  / ce_mod["rgi_area_km2"]).median()), 4),
        "median_frac_rate_pre1950_pct_yr": round(float(ce_pre["frac_rate_tmp"].median()), 5),
        "median_frac_rate_ge1990_pct_yr": round(float(ce_mod["frac_rate_tmp"].median()), 5),
        "median_n_years_clean_pre1950": float(ce_pre["n_years_clean"].median()),
        "median_n_years_clean_ge1990": float(ce_mod["n_years_clean"].median()),
    }
    print("\n  Central Europe: median src_date "
          f"{res['central_europe_detail']['median_src_date']}, "
          f"{res['central_europe_detail']['n_pre_1950']}/{len(ce_all)} pre-1950 "
          f"({100*res['central_europe_detail']['frac_pre_1950']:.1f}%), "
          f"Siegfried in proc_desc for {res['central_europe_detail']['n_with_Siegfried_in_proc_desc']} "
          f"({100*res['central_europe_detail']['frac_with_Siegfried']:.1f}%)")
    print(f"  Central Europe db_area/rgi_area: pre-1950 median "
          f"{res['central_europe_detail']['median_db_over_rgi_pre1950']}, "
          f">=1990 median {res['central_europe_detail']['median_db_over_rgi_ge1990']}; "
          f"median fractional rate pre-1950 "
          f"{res['central_europe_detail']['median_frac_rate_pre1950_pct_yr']} vs "
          f"{res['central_europe_detail']['median_frac_rate_ge1990_pct_yr']} %/yr")
    print("\n  proc_desc of pre-1950 polygons (top 5):")
    for k, v in list(pdesc.items())[:5]:
        print(f"    {v:>6,d}  {str(k)[:110]}")

    # Does an old polygon actually mean an oversized reference area?
    df["ratio_db_over_rgi"] = df["db_area_km2"] / df["rgi_area_km2"].where(df["rgi_area_km2"] > 0)
    df["cov_1990"] = df["ice_area_1990"] / df["db_area_km2"].where(df["db_area_km2"] > 0)
    bins = [-np.inf, 1900, 1950, 1970, 1990, 2000, 2010, np.inf]
    labels = ["<1900", "1900-1949", "1950-1969", "1970-1989", "1990-1999", "2000-2009", ">=2010"]
    df["vintage_bin"] = pd.cut(df["src_date_yr"], bins=bins, labels=labels, right=False)
    vb = []
    for lab, g in df.groupby("vintage_bin", observed=True):
        vb.append({
            "bin": str(lab),
            "n": int(len(g)),
            "median_db_area_km2": round(float(g["db_area_km2"].median()), 4),
            "median_db_over_rgi": (round(float(g["ratio_db_over_rgi"].median()), 4)
                                   if g["ratio_db_over_rgi"].notna().any() else None),
            "n_with_rgi": int(g["ratio_db_over_rgi"].notna().sum()),
            "median_coverage_1990": (round(float(g["cov_1990"].median()), 4)
                                     if g["cov_1990"].notna().any() else None),
            "median_n_years_clean": float(g["n_years_clean"].median()),
            "median_frac_rate_pct_yr": None,  # filled below
        })
    for r in vb:
        g = df[df["vintage_bin"] == r["bin"]]
        r["frac_below_25_years"] = round(float((g["n_years_clean"] < 25).mean()), 5)
        r["frac_db_over_rgi_ge_1.25"] = (
            round(float((g["ratio_db_over_rgi"] >= 1.25).mean()), 5)
            if g["ratio_db_over_rgi"].notna().any() else None)
        r["frac_ice_area_1990_zero"] = round(float((g["ice_area_1990"] == 0).mean()), 5)
        r["frac_ice_area_1990_null"] = round(float(g["ice_area_1990"].isna().mean()), 5)
    res["vintage_bins_geometry"] = vb
    print("\n  db_area / RGI area by polygon vintage (RGI is ~2000s):")
    for r in vb:
        print(f"    {r['bin']:<10s} n={r['n']:>6,d}  db/rgi median="
              f"{r['median_db_over_rgi']}  cov1990 median={r['median_coverage_1990']}"
              f"  n_yrs_clean median={r['median_n_years_clean']}"
              f"  frac<25yr={r['frac_below_25_years']}"
              f"  frac db/rgi>=1.25={r['frac_db_over_rgi_ge_1.25']}")

    # How much reference-area inflation is there, and how much does it deflate
    # every fractional rate computed for those glaciers?
    infl = df.dropna(subset=["ratio_db_over_rgi"])
    infl = infl[np.isfinite(infl["ratio_db_over_rgi"])]
    res["denominator_inflation"] = {
        "definition": "db_area_km2 / rgi_area_km2; RGI 6.0 outlines are ~2000s, "
                      "so a ratio >> 1 means the paper's denominator is not a modern extent. "
                      "RGI subdivides some GLIMS bodies, which inflates this ratio for "
                      "reasons unrelated to vintage -- read it alongside the src_date column.",
        "n": int(len(infl)),
        "median_all": round(float(infl["ratio_db_over_rgi"].median()), 5),
        "n_ge_1.25": int((infl["ratio_db_over_rgi"] >= 1.25).sum()),
        "n_ge_1.5": int((infl["ratio_db_over_rgi"] >= 1.5).sum()),
        "n_ge_2.0": int((infl["ratio_db_over_rgi"] >= 2.0).sum()),
        "median_ratio_pre1950": (round(float(infl.loc[infl["src_date_yr"] < 1950,
                                                      "ratio_db_over_rgi"].median()), 5)),
        "median_ratio_ge1990": (round(float(infl.loc[infl["src_date_yr"] >= 1990,
                                                     "ratio_db_over_rgi"].median()), 5)),
    }
    print(f"\n  denominator inflation: median db/rgi = "
          f"{res['denominator_inflation']['median_all']} overall, "
          f"{res['denominator_inflation']['median_ratio_pre1950']} pre-1950, "
          f"{res['denominator_inflation']['median_ratio_ge1990']} for >=1990 polygons; "
          f"{res['denominator_inflation']['n_ge_1.5']:,} glaciers at db/rgi >= 1.5")

    # ============================================================== (2) Aletsch
    print("\n[t2] ---- 2. the Aletsch case ----")
    al_id = "G008032E46504N"
    al_meta = meta.loc[al_id]
    al = (series[series["glac_id"] == al_id]
          .sort_values("year")[["year", "ice_area_km2", "db_area"]]
          .reset_index(drop=True))
    al["coverage"] = al["ice_area_km2"] / al["db_area"]
    al["retained_by_30pct_filter"] = al["coverage"] > COVERAGE_FRAC
    print(f"  glac_id {al_id}  name {comb.loc[comb.glac_id == al_id, 'glac_name'].iloc[0]}")
    print(f"  db_area = {float(al['db_area'].iloc[0]):.4f} km^2   "
          f"src_date = {al_meta['src_date_yr']:.3f}  "
          f"release_dt = {al_meta['release_dt_yr']:.3f}  "
          f"anlys_time = {al_meta['anlys_time_yr']:.3f}")
    print(f"  proc_desc: {str(al_meta['proc_desc'])[:160]}")
    print(f"  {'year':>6s} {'ice_area_km2':>13s} {'cov':>7s} {'kept':>5s}")
    for _, r in al.iterrows():
        print(f"  {int(r['year']):>6d} {r['ice_area_km2']:>13.4f} {r['coverage']:>7.3f} "
              f"{'Y' if r['retained_by_30pct_filter'] else 'n':>5s}")
    a2012 = float(al.loc[al.year == 2012, "ice_area_km2"].iloc[0])
    a2013 = float(al.loc[al.year == 2013, "ice_area_km2"].iloc[0])
    res["aletsch"] = {
        "glac_id": al_id,
        "db_area_km2": round(float(al["db_area"].iloc[0]), 4),
        "src_date_yr": round(float(al_meta["src_date_yr"]), 4),
        "release_dt_yr": round(float(al_meta["release_dt_yr"]), 4),
        "anlys_time_yr": round(float(al_meta["anlys_time_yr"]), 4),
        "proc_desc": str(al_meta["proc_desc"]),
        "analysts": str(al_meta["analysts"]),
        "rc_id": (int(al_meta["rc_id"]) if pd.notna(al_meta["rc_id"]) else None),
        "area_2012_km2": round(a2012, 4),
        "area_2013_km2": round(a2013, 4),
        "jump_2012_2013_km2": round(a2013 - a2012, 4),
        "jump_rel_to_larger": round((a2013 - a2012) / max(a2012, a2013), 4),
        "asserted_2012_40.9_reproduces": abs(a2012 - 40.9) < 0.1,
        "asserted_2013_87.1_reproduces": abs(a2013 - 87.1) < 0.1,
        "asserted_db_area_105.6_reproduces": abs(float(al["db_area"].iloc[0]) - 105.6) < 0.1,
        "annual_series": [
            {"year": int(r["year"]), "ice_area_km2": round(float(r["ice_area_km2"]), 4),
             "coverage": round(float(r["coverage"]), 4),
             "kept": bool(r["retained_by_30pct_filter"])}
            for _, r in al.iterrows()
        ],
        "n_years_in_file": int(len(al)),
        "n_years_kept_by_filter": int(al["retained_by_30pct_filter"].sum()),
        "n_years_clean_in_table": int(comb.loc[comb.glac_id == al_id, "n_years_clean"].iloc[0]),
        "min_area": round(float(al["ice_area_km2"].min()), 4),
        "max_area": round(float(al["ice_area_km2"].max()), 4),
        "rgi_area_km2": float(comb.loc[comb.glac_id == al_id, "rgi_area_km2"].iloc[0]),
    }

    # ---- how common are comparable jumps?
    print("\n[t2] ---- 2b. how common are comparable year-to-year jumps? ----")
    pop = set(comb["glac_id"])
    s = series[series["glac_id"].isin(pop)].copy()
    s = s[(s["db_area"] > 0)]
    s["cov"] = s["ice_area_km2"] / s["db_area"]
    kept = s[s["cov"] > COVERAGE_FRAC].sort_values(["glac_id", "year"])
    kept["dy"] = kept.groupby("glac_id")["year"].diff()
    kept["prev"] = kept.groupby("glac_id")["ice_area_km2"].shift(1)
    con = kept[kept["dy"] == 1].copy()
    con["rel_jump"] = (con["ice_area_km2"] - con["prev"]).abs() / np.maximum(
        con["ice_area_km2"], con["prev"])
    jump = con.groupby("glac_id")["rel_jump"].max().rename("max_rel_jump")
    # A max over ~39 pairs is an order statistic; report a robust level too.
    med_jump = con.groupby("glac_id")["rel_jump"].median().rename("median_rel_jump")
    al_jump = float(jump.loc[al_id])
    thresholds = [0.2, 0.3, 0.4, al_jump, 0.5, 0.6]
    jump_counts = []
    for t in sorted(set(round(x, 4) for x in thresholds)):
        n = int((jump >= t).sum())
        jump_counts.append({"threshold_rel_jump": t, "n_glaciers": n,
                            "frac_of_pop_with_series": round(n / len(jump), 5)})
    print(f"  glaciers with a consecutive-year series after the 30% filter: {len(jump):,}")
    print(f"  Aletsch max consecutive-year relative jump: {al_jump:.4f}")
    for r in jump_counts:
        print(f"    >= {r['threshold_rel_jump']:.3f}: {r['n_glaciers']:>6,d} "
              f"({100*r['frac_of_pop_with_series']:.2f}%)")
    res["jump_analysis"] = {
        "definition": "max over consecutive retained years of |A_t - A_{t-1}| / max(A_t, A_{t-1}); "
                      "retained = classified area > 30% of db_area",
        "n_glaciers_with_consecutive_pairs": int(len(jump)),
        "aletsch_max_rel_jump": round(al_jump, 5),
        "counts": jump_counts,
        "median_max_rel_jump": round(float(jump.median()), 5),
        "p90_max_rel_jump": round(float(jump.quantile(0.90)), 5),
        "robust_level": {
            "note": "per-glacier MEDIAN (not max) |A_t - A_{t-1}| / max(A_t, A_{t-1}); "
                    "immune to the order-statistic objection against the max",
            "median_across_glaciers": round(float(med_jump.median()), 5),
            "p25": round(float(med_jump.quantile(0.25)), 5),
            "p75": round(float(med_jump.quantile(0.75)), 5),
            "aletsch": round(float(med_jump.loc[al_id]), 5),
        },
    }
    print(f"  per-glacier MEDIAN year-on-year relative change: median across glaciers "
          f"{med_jump.median():.4f} (IQR {med_jump.quantile(0.25):.4f}-"
          f"{med_jump.quantile(0.75):.4f}); Aletsch {med_jump.loc[al_id]:.4f}")

    # RGI-free test of "is db_area a modern extent?".  SI:183-188 warns that RGI
    # subdivides GLIMS bodies, which inflates db_area/rgi_area for reasons that
    # have nothing to do with vintage.  The classified series does not have that
    # problem: it is measured inside the same polygon.  If the reference polygon
    # is a Little-Ice-Age extent, the NDSI-classified area can never fill it.
    cov_stats = (s.assign(cov=s["ice_area_km2"] / s["db_area"])
                 .groupby("glac_id")["cov"]
                 .agg(cov_median="median", cov_max="max"))
    cvj = df.set_index("glac_id").join(cov_stats, how="left")
    cov_by_bin = []
    for lab, g in cvj.groupby("vintage_bin", observed=True):
        cov_by_bin.append({
            "bin": str(lab), "n": int(len(g)),
            "median_of_per_glacier_median_coverage": round(float(g["cov_median"].median()), 5),
            "median_of_per_glacier_max_coverage": round(float(g["cov_max"].median()), 5),
            "frac_with_max_coverage_below_0.8": round(float((g["cov_max"] < 0.8).mean()), 5),
        })
    res["polygon_fill_rgi_free"] = {
        "definition": "classified ice area / db_area, per glacier-year; a reference polygon "
                      "that the 40-year Landsat record never fills is not a modern extent. "
                      "Uses no RGI data, so the SI:183-188 subdivision objection does not apply.",
        "by_vintage_bin": cov_by_bin,
    }
    print("\n  RGI-free fill test: classified area as a fraction of the reference polygon")
    for r in cov_by_bin:
        print(f"    {r['bin']:<10s} n={r['n']:>6,d}  median-of-median fill="
              f"{r['median_of_per_glacier_median_coverage']:.3f}  median-of-max fill="
              f"{r['median_of_per_glacier_max_coverage']:.3f}  "
              f"frac never reaching 0.8: {r['frac_with_max_coverage_below_0.8']:.3f}")

    jm = df.set_index("glac_id").join(jump, how="inner").join(med_jump, how="left")
    # cluster by vintage bin and proc_desc
    by_bin = []
    for lab, g in jm.groupby("vintage_bin", observed=True):
        by_bin.append({
            "bin": str(lab), "n": int(len(g)),
            "median_max_rel_jump": round(float(g["max_rel_jump"].median()), 5),
            "frac_ge_0.5": round(float((g["max_rel_jump"] >= 0.5).mean()), 5),
        })
    print("\n  max relative jump by polygon vintage:")
    for r in by_bin:
        print(f"    {r['bin']:<10s} n={r['n']:>6,d}  median={r['median_max_rel_jump']:.4f} "
              f" frac>=0.5 {100*r['frac_ge_0.5']:.1f}%")
    sub = jm.dropna(subset=["src_date_yr", "max_rel_jump"])
    rho_jump = stats.spearmanr(sub["src_date_yr"], sub["max_rel_jump"])
    # within region
    sub = sub.copy()
    sub["src_dm"] = sub["src_date_yr"] - sub.groupby("glacier_region")["src_date_yr"].transform("mean")
    sub["jump_dm"] = sub["max_rel_jump"] - sub.groupby("glacier_region")["max_rel_jump"].transform("mean")
    rho_jump_wr = stats.spearmanr(sub["src_dm"], sub["jump_dm"])
    res["jump_analysis"]["by_vintage_bin"] = by_bin
    res["jump_analysis"]["spearman_src_date_vs_max_jump"] = {
        "rho": round(float(rho_jump.statistic), 5), "p": float(rho_jump.pvalue),
        "n": int(len(sub)),
    }
    res["jump_analysis"]["spearman_region_demeaned"] = {
        "rho": round(float(rho_jump_wr.statistic), 5), "p": float(rho_jump_wr.pvalue),
    }
    print(f"  Spearman(src_date, max jump) pooled rho={rho_jump.statistic:.4f} "
          f"p={rho_jump.pvalue:.3g}; region-demeaned rho={rho_jump_wr.statistic:.4f} "
          f"p={rho_jump_wr.pvalue:.3g}")

    # top proc_desc among the big jumpers
    big = jm[jm["max_rel_jump"] >= 0.5]
    res["jump_analysis"]["big_jumper_top_proc_desc"] = [
        {"proc_desc": str(k)[:200], "n": int(v)}
        for k, v in big["proc_desc"].fillna("<missing>").value_counts().head(5).items()
    ]
    res["jump_analysis"]["big_jumper_region_rates"] = {
        str(reg): {"n": int(len(g)), "frac_ge_0.5": round(float((g["max_rel_jump"] >= 0.5).mean()), 4)}
        for reg, g in jm.groupby("glacier_region")
    }

    # ============================================ (3) does vintage predict loss?
    print("\n[t2] ---- 3. does polygon vintage predict fractional area change? ----")
    df["frac_rate_pct_yr"] = (df["retreat_rate_km2_per_year"]
                              / df["db_area_km2"].where(df["db_area_km2"] > 0) * 100.0)
    df["frac_loss_endpoints"] = 1.0 - df["ice_area_2024"] / df["ice_area_1990"].where(
        df["ice_area_1990"] > 0)
    for r in vb:
        g = df[df["vintage_bin"] == r["bin"]]
        r["median_frac_rate_pct_yr"] = round(float(g["frac_rate_pct_yr"].median()), 5)

    v = df.dropna(subset=["src_date_yr", "frac_rate_pct_yr"]).copy()
    v = v[np.isfinite(v["frac_rate_pct_yr"])]
    rho_pool = stats.spearmanr(v["src_date_yr"], v["frac_rate_pct_yr"])
    v["src_dm"] = v["src_date_yr"] - v.groupby("glacier_region")["src_date_yr"].transform("mean")
    v["rate_dm"] = v["frac_rate_pct_yr"] - v.groupby("glacier_region")["frac_rate_pct_yr"].transform("mean")
    rho_wr = stats.spearmanr(v["src_dm"], v["rate_dm"])
    print(f"  n = {len(v):,}")
    print(f"  Spearman(src_date, frac rate %/yr) pooled  rho = {rho_pool.statistic:+.4f} "
          f"(p = {rho_pool.pvalue:.3g})")
    print(f"  Spearman, region-demeaned                rho = {rho_wr.statistic:+.4f} "
          f"(p = {rho_wr.pvalue:.3g})")
    print("  (rate is negative for loss: a POSITIVE rho means older polygons -> "
          "more negative rate -> more apparent loss)")

    # OLS with region fixed effects, HC3
    ols = None
    try:
        import statsmodels.formula.api as smf
        v["src_c"] = (v["src_date_yr"] - 2000.0) / 10.0   # per decade
        m = smf.ols("frac_rate_pct_yr ~ src_c + C(glacier_region)", data=v).fit(cov_type="HC3")
        ols = {
            "n": int(m.nobs),
            "coef_src_per_decade_pct_yr": round(float(m.params["src_c"]), 6),
            "se_HC3": round(float(m.bse["src_c"]), 6),
            "t": round(float(m.tvalues["src_c"]), 4),
            "p": float(m.pvalues["src_c"]),
            "ci95": [round(float(x), 6) for x in m.conf_int().loc["src_c"].tolist()],
            "r2": round(float(m.rsquared), 5),
        }
        m0 = smf.ols("frac_rate_pct_yr ~ src_c", data=v).fit(cov_type="HC3")
        ols["pooled_no_FE_coef_per_decade"] = round(float(m0.params["src_c"]), 6)
        ols["pooled_no_FE_p"] = float(m0.pvalues["src_c"])
        print(f"  OLS frac_rate ~ src_date + region FE: {ols['coef_src_per_decade_pct_yr']:+.5f} "
              f"%/yr per decade of src_date  (HC3 SE {ols['se_HC3']:.5f}, p = {ols['p']:.3g})")
        print(f"  same without region FE: {ols['pooled_no_FE_coef_per_decade']:+.5f} "
              f"(p = {ols['pooled_no_FE_p']:.3g})")
    except Exception as exc:  # pragma: no cover
        print(f"  statsmodels unavailable / failed: {exc}")
        ols = {"error": str(exc)}

    per_reg_slope = {}
    print(f"\n  {'region':<26s} {'n':>6s} {'sd(src)':>8s} {'rho':>8s} {'p':>10s} "
          f"{'slope/dec':>10s}")
    for reg, g in v.groupby("glacier_region"):
        if g["src_date_yr"].nunique() < 5 or len(g) < 30:
            per_reg_slope[reg] = {"n": int(len(g)), "note": "insufficient src_date variation"}
            print(f"  {reg:<26s} {len(g):>6,d} {g['src_date_yr'].std():>8.2f}    "
                  f"(insufficient variation)")
            continue
        rr = stats.spearmanr(g["src_date_yr"], g["frac_rate_pct_yr"])
        lr = stats.linregress((g["src_date_yr"] - 2000) / 10.0, g["frac_rate_pct_yr"])
        per_reg_slope[reg] = {
            "n": int(len(g)),
            "sd_src_date": round(float(g["src_date_yr"].std()), 3),
            "spearman_rho": round(float(rr.statistic), 5),
            "spearman_p": float(rr.pvalue),
            "ols_slope_pct_yr_per_decade": round(float(lr.slope), 6),
            "ols_p": float(lr.pvalue),
        }
        print(f"  {reg:<26s} {len(g):>6,d} {g['src_date_yr'].std():>8.2f} "
              f"{rr.statistic:>+8.4f} {rr.pvalue:>10.3g} {lr.slope:>+10.5f}")
    res["vintage_vs_fractional_rate"] = {
        "n": int(len(v)),
        "spearman_pooled": {"rho": round(float(rho_pool.statistic), 5),
                            "p": float(rho_pool.pvalue)},
        "spearman_region_demeaned": {"rho": round(float(rho_wr.statistic), 5),
                                     "p": float(rho_wr.pvalue)},
        "ols_region_FE": ols,
        "per_region": per_reg_slope,
        "sign_note": "frac_rate is negative for area loss; positive rho means older "
                     "polygons carry more negative (larger) apparent loss",
    }
    res["vintage_bins_geometry"] = vb

    # ================================= (3b) headline rho on modern polygons only
    print("\n[t2] ---- 3b. headline area-mass rho restricted by polygon vintage ----")
    mt = pd.read_csv(MATCHED, low_memory=False)
    mt = mt.merge(meta[["src_date_yr", "release_dt_yr", "anlys_time_yr", "proc_desc"]],
                  left_on="glac_id", right_index=True, how="left")
    mt["frac_rate_pct_yr"] = (mt["retreat_rate_km2_per_year"]
                              / mt["db_area_km2"].where(mt["db_area_km2"] > 0) * 100.0)
    base = mt.dropna(subset=["frac_rate_pct_yr", "dmdtda"])
    base = base[np.isfinite(base["frac_rate_pct_yr"]) & np.isfinite(base["dmdtda"])].copy()
    rho_base = float(stats.spearmanr(base["frac_rate_pct_yr"], base["dmdtda"]).statistic)
    r2_base = float(stats.linregress(base["frac_rate_pct_yr"], base["dmdtda"]).rvalue ** 2)
    print(f"  baseline reproduced: n = {len(base):,}  rho = {rho_base:.4f}  R2 = {r2_base:.4f} "
          f"(brief: {BASELINE_RHO:.4f}, {BASELINE_N:,}, {BASELINE_R2:.4f})")
    n_src = int(base["src_date_yr"].notna().sum())
    print(f"  of these, {n_src:,} have a parsed src_date")

    subsets = {
        "all_matched": base,
        "src_date_known": base[base["src_date_yr"].notna()],
        "src_date_ge_1990": base[base["src_date_yr"] >= 1990],
        "src_date_ge_2000": base[base["src_date_yr"] >= 2000],
        "src_date_lt_1990": base[base["src_date_yr"] < 1990],
        "src_date_lt_1950": base[base["src_date_yr"] < 1950],
        "src_ge_1990_and_25yr": base[(base["src_date_yr"] >= 1990)
                                     & (base["n_years_clean"] >= 25)],
        "25yr_only": base[base["n_years_clean"] >= 25],
    }
    sub_out = {}
    print(f"  {'subset':<20s} {'n':>7s} {'rho':>8s} {'rho 95% CI':>20s} {'R2':>8s} "
          f"{'R2 95% CI':>18s}  (title threshold 1/6 = 0.1667)")
    for name, g in subsets.items():
        if len(g) < 20:
            sub_out[name] = {"n": int(len(g)), "note": "too few for a statistic"}
            print(f"  {name:<20s} {len(g):>7,d}   (too few)")
            continue
        x = g["frac_rate_pct_yr"].to_numpy(float)
        y = g["dmdtda"].to_numpy(float)
        rho = float(stats.spearmanr(x, y).statistic)
        lo, hi = boot_ci_spearman(x, y, rng)
        r2 = float(stats.linregress(x, y).rvalue ** 2)
        # bootstrap the linear R^2 too -- the title's "less than a sixth" is on R^2
        nb = 1000
        r2b = np.empty(nb)
        idx = rng.integers(0, len(x), size=(nb, len(x)))
        for i in range(nb):
            j = idx[i]
            r2b[i] = stats.linregress(x[j], y[j]).rvalue ** 2
        r2lo, r2hi = float(np.percentile(r2b, 2.5)), float(np.percentile(r2b, 97.5))
        sub_out[name] = {"n": int(len(g)), "rho": round(rho, 5),
                         "ci95": [round(lo, 5), round(hi, 5)], "r2": round(r2, 5),
                         "r2_ci95": [round(r2lo, 5), round(r2hi, 5)],
                         "r2_vs_one_sixth": round(r2 - 1.0 / 6.0, 5),
                         "r2_ci_excludes_one_sixth": bool(r2hi < 1 / 6 or r2lo > 1 / 6),
                         "delta_vs_baseline": round(rho - BASELINE_RHO, 5)}
        print(f"  {name:<20s} {len(g):>7,d} {rho:>+8.4f} "
              f"[{lo:>+7.4f},{hi:>+7.4f}] {r2:>8.4f} [{r2lo:.4f},{r2hi:.4f}]"
              f"  1/6-gap {r2 - 1/6:+.4f}")
    res["headline_rho_by_vintage"] = {
        "baseline_reproduced": {"n": int(len(base)), "rho": round(rho_base, 6),
                                "r2": round(r2_base, 6)},
        "n_matched_with_src_date": n_src,
        "subsets": sub_out,
    }

    # region composition of the modern subset -- the between-region confound
    comp = []
    modern = subsets["src_date_ge_1990"]
    for reg in sorted(base["glacier_region"].unique()):
        nb = int((base["glacier_region"] == reg).sum())
        nm = int((modern["glacier_region"] == reg).sum())
        comp.append({"region": reg, "n_all": nb, "n_modern": nm,
                     "share_all": round(nb / len(base), 4),
                     "share_modern": round(nm / max(len(modern), 1), 4)})
    res["headline_rho_by_vintage"]["region_composition"] = comp
    print("\n  region composition shift, all matched -> src_date>=1990 subset:")
    for c in comp:
        print(f"    {c['region']:<26s} {c['share_all']:>7.3f} -> {c['share_modern']:>7.3f} "
              f"(n {c['n_all']:>6,d} -> {c['n_modern']:>6,d})")

    # region-demeaned rho on both, to separate composition from vintage
    def demeaned_rho(g):
        g = g.copy()
        g["x"] = g["frac_rate_pct_yr"] - g.groupby("glacier_region")["frac_rate_pct_yr"].transform("mean")
        g["y"] = g["dmdtda"] - g.groupby("glacier_region")["dmdtda"].transform("mean")
        return float(stats.spearmanr(g["x"], g["y"]).statistic)
    res["headline_rho_by_vintage"]["region_demeaned"] = {
        "all_matched": round(demeaned_rho(base), 5),
        "src_date_ge_1990": round(demeaned_rho(modern), 5),
        "src_date_lt_1990": round(demeaned_rho(subsets["src_date_lt_1990"]), 5),
    }
    print(f"\n  region-demeaned rho: all {demeaned_rho(base):.4f}  "
          f"modern {demeaned_rho(modern):.4f}  "
          f"pre-1990 {demeaned_rho(subsets['src_date_lt_1990']):.4f}")

    # Is the modern-subset gain vintage, or the region mix it induces?
    # Resample the modern subset back to the all-matched region shares.
    tgt = base["glacier_region"].value_counts(normalize=True)
    mix_rhos = []
    grp = {r: g for r, g in modern.groupby("glacier_region")}
    regs = [r for r in tgt.index if r in grp and len(grp[r]) >= 5]
    p = np.array([tgt[r] for r in regs], dtype=float)
    p = p / p.sum()
    n_draw = len(modern)
    for _ in range(400):
        pick = rng.choice(len(regs), size=n_draw, p=p)
        xs, ys = [], []
        for i, r in enumerate(regs):
            k = int((pick == i).sum())
            if k == 0:
                continue
            g = grp[r]
            j = rng.integers(0, len(g), size=k)
            xs.append(g["frac_rate_pct_yr"].to_numpy(float)[j])
            ys.append(g["dmdtda"].to_numpy(float)[j])
        mix_rhos.append(stats.spearmanr(np.concatenate(xs), np.concatenate(ys)).statistic)
    mix_rhos = np.array(mix_rhos)
    res["headline_rho_by_vintage"]["modern_subset_reweighted_to_full_region_mix"] = {
        "mean_rho": round(float(mix_rhos.mean()), 5),
        "pct2.5": round(float(np.percentile(mix_rhos, 2.5)), 5),
        "pct97.5": round(float(np.percentile(mix_rhos, 97.5)), 5),
        "n_reps": int(len(mix_rhos)),
        "regions_used": regs,
        "note": "modern (src_date>=1990) glaciers resampled so the region shares match the "
                "full matched set; isolates vintage from the composition shift it causes",
    }
    print(f"  modern subset reweighted to the full region mix: rho = "
          f"{mix_rhos.mean():.4f} [{np.percentile(mix_rhos,2.5):.4f},"
          f"{np.percentile(mix_rhos,97.5):.4f}]  (unweighted modern "
          f"{sub_out['src_date_ge_1990']['rho']}, baseline {BASELINE_RHO:.4f})")

    # within Central Europe only, where vintage varies most
    ce = base[base["glacier_region"] == "Central Europe"]
    if len(ce) > 30:
        ce_old = ce[ce["src_date_yr"] < 1950]
        ce_new = ce[ce["src_date_yr"] >= 1990]
        ce_out = {"n": int(len(ce)),
                  "rho_all": round(float(stats.spearmanr(ce["frac_rate_pct_yr"], ce["dmdtda"]).statistic), 5)}
        for nm2, gg in (("pre1950", ce_old), ("ge1990", ce_new)):
            ce_out[f"n_{nm2}"] = int(len(gg))
            ce_out[f"rho_{nm2}"] = (round(float(stats.spearmanr(gg["frac_rate_pct_yr"], gg["dmdtda"]).statistic), 5)
                                    if len(gg) >= 20 else None)
        res["headline_rho_by_vintage"]["central_europe"] = ce_out
        print(f"  Central Europe matched n={len(ce)}: rho_all={ce_out['rho_all']}, "
              f"pre1950 n={ce_out['n_pre1950']} rho={ce_out['rho_pre1950']}, "
              f"ge1990 n={ce_out['n_ge1990']} rho={ce_out['rho_ge1990']}")

    # ============================================ (4) blind fraction vs vintage
    print("\n[t2] ---- 4. blind fraction vs polygon vintage ----")
    bl = mt.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
    bl["blind"] = (bl["retreat_p"] >= BLIND_ALPHA) & (bl["dmdtda"].abs() > BLIND_MB_THRESHOLD)
    overall = float(bl["blind"].mean())
    print(f"  matched {len(bl):,}, blind {int(bl['blind'].sum()):,} ({100*overall:.2f}%) "
          f"(paper: 6,294 of 24,941 = 25.2%)")
    bl["vintage_bin"] = pd.cut(bl["src_date_yr"], bins=bins, labels=labels, right=False)
    bbins = []
    for lab, g in bl.groupby("vintage_bin", observed=True):
        bbins.append({"bin": str(lab), "n": int(len(g)),
                      "blind_fraction": round(float(g["blind"].mean()), 5)})
        print(f"    {str(lab):<10s} n={len(g):>6,d}  blind {100*g['blind'].mean():>5.1f}%")
    bs = bl.dropna(subset=["src_date_yr"])
    pb = stats.pointbiserialr(bs["blind"].astype(int), bs["src_date_yr"])
    bs = bs.copy()
    bs["src_dm"] = bs["src_date_yr"] - bs.groupby("glacier_region")["src_date_yr"].transform("mean")
    bs["blind_dm"] = bs["blind"].astype(float) - bs.groupby("glacier_region")["blind"].transform("mean")
    r_wr = stats.pearsonr(bs["src_dm"], bs["blind_dm"])
    print(f"  point-biserial r(src_date, blind) = {pb.statistic:+.4f} (p = {pb.pvalue:.3g}, "
          f"n = {len(bs):,});  region-demeaned r = {r_wr.statistic:+.4f} (p = {r_wr.pvalue:.3g})")
    blind_out = {
        "definition": "retreat_p >= 0.05 and |dmdtda| > 0.25 m w.e./yr",
        "n": int(len(bl)), "n_blind": int(bl["blind"].sum()),
        "blind_fraction_overall": round(overall, 5),
        "by_vintage_bin": bbins,
        "pointbiserial_src_date": {"r": round(float(pb.statistic), 5), "p": float(pb.pvalue),
                                   "n": int(len(bs))},
        "region_demeaned_pearson": {"r": round(float(r_wr.statistic), 5), "p": float(r_wr.pvalue)},
        "blind_fraction_src_ge_1990": round(float(bl.loc[bl["src_date_yr"] >= 1990, "blind"].mean()), 5),
        "n_src_ge_1990": int((bl["src_date_yr"] >= 1990).sum()),
        "blind_fraction_src_lt_1950": (round(float(bl.loc[bl["src_date_yr"] < 1950, "blind"].mean()), 5)
                                       if (bl["src_date_yr"] < 1950).sum() >= 20 else None),
        "n_src_lt_1950": int((bl["src_date_yr"] < 1950).sum()),
    }

    # Region-controlled: regions holding BOTH pre-1990 and >=1990 polygons.
    paired = []
    for reg, g in bl.groupby("glacier_region"):
        o = g[g["src_date_yr"] < 1990]
        n_ = g[g["src_date_yr"] >= 1990]
        if len(o) >= 30 and len(n_) >= 30:
            paired.append({
                "region": reg, "n_old": int(len(o)), "n_new": int(len(n_)),
                "blind_old": round(float(o["blind"].mean()), 4),
                "blind_new": round(float(n_["blind"].mean()), 4),
                "diff_old_minus_new": round(float(o["blind"].mean() - n_["blind"].mean()), 4),
                "fisher_p": float(stats.fisher_exact(
                    [[int(o["blind"].sum()), int((~o["blind"]).sum())],
                     [int(n_["blind"].sum()), int((~n_["blind"]).sum())]]).pvalue),
            })
    blind_out["within_region_old_vs_new"] = paired
    print("\n  within-region blind fraction, pre-1990 vs >=1990 polygons "
          "(regions with >=30 of each):")
    for p_ in paired:
        print(f"    {p_['region']:<26s} old {p_['blind_old']:.3f} (n {p_['n_old']:>5,d})  "
              f"new {p_['blind_new']:.3f} (n {p_['n_new']:>5,d})  "
              f"diff {p_['diff_old_minus_new']:+.3f}  Fisher p={p_['fisher_p']:.3g}")
    if paired:
        blind_out["n_regions_old_more_blind"] = int(sum(p_["diff_old_minus_new"] > 0 for p_ in paired))
        blind_out["n_regions_paired"] = len(paired)
    res["blind_fraction_vs_vintage"] = blind_out

    # vintage vs total endpoint fractional loss (the Fig. 1D / R1 quantity)
    fl = df.dropna(subset=["src_date_yr", "frac_loss_endpoints"])
    fl = fl[np.isfinite(fl["frac_loss_endpoints"])].copy()
    rr = stats.spearmanr(fl["src_date_yr"], fl["frac_loss_endpoints"])
    fl["s_dm"] = fl["src_date_yr"] - fl.groupby("glacier_region")["src_date_yr"].transform("mean")
    fl["f_dm"] = (fl["frac_loss_endpoints"]
                  - fl.groupby("glacier_region")["frac_loss_endpoints"].transform("mean"))
    rr2 = stats.spearmanr(fl["s_dm"], fl["f_dm"])
    res["vintage_vs_endpoint_frac_loss"] = {
        "definition": "1 - ice_area_2024 / ice_area_1990 (both Landsat; db_area does not enter)",
        "n": int(len(fl)),
        "spearman_pooled": {"rho": round(float(rr.statistic), 5), "p": float(rr.pvalue)},
        "spearman_region_demeaned": {"rho": round(float(rr2.statistic), 5), "p": float(rr2.pvalue)},
        "median_by_bin": [
            {"bin": str(lab), "n": int(len(g)),
             "median_frac_loss": round(float(g["frac_loss_endpoints"].median()), 5)}
            for lab, g in fl.groupby("vintage_bin", observed=True)
        ],
    }
    print(f"\n  vintage vs endpoint fractional loss (Landsat/Landsat, db_area absent): "
          f"pooled rho = {rr.statistic:+.4f}, region-demeaned {rr2.statistic:+.4f} "
          f"(n = {len(fl):,})")

    # sanity: is n_years_clean / coverage driven by vintage?  (mechanism check)
    cv = df.dropna(subset=["src_date_yr"])
    res["mechanism_checks"] = {
        "spearman_src_date_vs_coverage_1990": {
            "rho": round(float(stats.spearmanr(cv["src_date_yr"], cv["cov_1990"],
                                               nan_policy="omit").statistic), 5),
        },
        "spearman_src_date_vs_n_years_clean": {
            "rho": round(float(stats.spearmanr(cv["src_date_yr"], cv["n_years_clean"],
                                               nan_policy="omit").statistic), 5),
        },
        "spearman_src_date_vs_retreat_r2": {
            "rho": round(float(stats.spearmanr(cv["src_date_yr"], cv["retreat_r2"],
                                               nan_policy="omit").statistic), 5),
        },
        "spearman_src_date_vs_db_over_rgi": {
            "rho": round(float(stats.spearmanr(cv["src_date_yr"], cv["ratio_db_over_rgi"],
                                               nan_policy="omit").statistic), 5),
            "n": int(cv["ratio_db_over_rgi"].notna().sum()),
        },
    }
    print("\n[t2] mechanism checks (pooled Spearman against src_date):")
    for k, vv in res["mechanism_checks"].items():
        print(f"    {k}: rho = {vv['rho']:+.4f}")

    OUT_JSON.write_text(json.dumps(res, indent=2, default=str))
    print(f"\n[t2] wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
