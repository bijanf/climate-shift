#!/usr/bin/env python3
"""Stage A / T1 — is R5's "blind fraction" glaciology or a power calculation?

R5 (main:269-284, abstract:60-62): "for one in four glaciers, mass change
exceeding 0.25 m w.e. yr^-1 is invisible to area monitoring."

The definition, taken verbatim from scripts/make_fig5_blind_fraction.py:62

    blind = (retreat_p >= 0.05) & (|dmdtda| > 0.25)

i.e. a glacier is "blind" when the OLS trend in its annual ice-area series
fails to reject H0: slope = 0 at alpha = 0.05, while its Hugonnet 2000-2020
geodetic specific mass balance exceeds 0.25 m w.e./yr in magnitude.

Note the asymmetry that the whole task turns on: the mass side is a
*magnitude* criterion on a point estimate; the area side is a *significance*
criterion.  Significance is a function of effect size, residual scatter and
record length.  So "blind" mixes one glaciological quantity with one
statistical-power quantity, and this script asks which of the two drives the
number and its geography.

Outputs glacier_outputs/stage_a/t1_blind_fraction.json.
Read-only with respect to everything else in the repository.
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
OUT = ROOT / "glacier_outputs/stage_a/t1_blind_fraction.json"

ALPHA = 0.05
MB_THRESHOLD = 0.25          # m w.e./yr, the paper's materiality cut
TOST_MARGIN = 0.25           # %/yr, the task's equivalence margin
MIN_REGION_N = 50            # the figure's own region cut
RNG = np.random.default_rng(20260731)
NBOOT = 10000


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.isf(alpha / 2)
    p = k / n
    den = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(ctr - half), float(ctr + half))


def fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n < 4 or not np.isfinite(r):
        return (float("nan"), float("nan"))
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.0 / np.sqrt(n - 3)
    c = stats.norm.isf(alpha / 2)
    return (float(np.tanh(z - c * se)), float(np.tanh(z + c * se)))


def boot_corr(x: np.ndarray, y: np.ndarray, kind: str = "pearson") -> dict:
    """Correlation with a percentile bootstrap over the UNITS (here: regions).

    With 13 regions this interval is very wide.  That is the honest answer,
    not a defect of the bootstrap.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    fn = stats.pearsonr if kind == "pearson" else stats.spearmanr
    res = fn(x, y)
    r, p = float(res[0]), float(res[1])
    reps = np.empty(NBOOT)
    reps[:] = np.nan
    for i in range(NBOOT):
        idx = RNG.integers(0, n, n)
        xs, ys = x[idx], y[idx]
        if np.ptp(xs) == 0 or np.ptp(ys) == 0:
            continue
        reps[i] = fn(xs, ys)[0]
    reps = reps[np.isfinite(reps)]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {
        "kind": kind,
        "n_regions": int(n),
        "r": r,
        "p": p,
        "fisher_ci": list(fisher_ci(r, n)),
        "boot_ci": [float(lo), float(hi)],
        "n_boot_ok": int(len(reps)),
    }


# --------------------------------------------------------------------------
# 1. reproduce the published definition
# --------------------------------------------------------------------------
def load() -> pd.DataFrame:
    df = pd.read_csv(MATCHED, low_memory=False)
    d = df.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()

    d["blind"] = (d["retreat_p"] >= ALPHA) & (d["dmdtda"].abs() > MB_THRESHOLD)
    d["material"] = d["dmdtda"].abs() > MB_THRESHOLD          # glaciological leg
    d["undetected"] = d["retreat_p"] >= ALPHA                 # power leg

    # fractional area-change rate, %/yr  (definition fixed by the audit)
    d["rate_frac"] = d["retreat_rate_km2_per_year"] / d["db_area_km2"] * 100.0

    # invert the reported significance to recover the trend standard error,
    # exactly as SI Sect. S4 does:  se = |rate| / |t_obs|, t_obs from (p, df).
    d["df"] = d["n_years_clean"] - 2
    d = d[d["df"] >= 1].copy()
    t_obs = stats.t.isf(d["retreat_p"].clip(1e-300, 1 - 1e-12) / 2.0, d["df"])
    d["t_obs"] = t_obs
    d["se_frac"] = d["rate_frac"].abs() / t_obs
    # 95% two-sided detectable rate for THIS glacier (SI S4's quantity)
    d["detect_limit_frac"] = d["se_frac"] * stats.t.isf(0.025, d["df"])
    return d


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    d = load()
    out: dict = {
        "task": "T1 blind fraction: glaciology or power calculation",
        "git_sha": git_sha(),
        "definition_verbatim": (
            "blind = (retreat_p >= 0.05) & (abs(dmdtda) > 0.25); "
            "source scripts/make_fig5_blind_fraction.py:62; "
            "population = hugonnet_matched.csv after "
            "dropna(retreat_p, dmdtda, lat, lon)"
        ),
        "definition_note": (
            "the mass leg is a magnitude test on a point estimate; the area "
            "leg is a significance test. significance depends on effect size, "
            "residual scatter and record length, so 'blind' is a mixed "
            "glaciological/statistical-power quantity by construction."
        ),
    }

    # ---- 1. reproduction ------------------------------------------------
    n = len(d)
    k = int(d["blind"].sum())
    out["reproduction"] = {
        "n_matched": n,
        "n_blind": k,
        "blind_fraction": k / n,
        "wilson95": list(wilson(k, n)),
        "published_n_matched": 24941,
        "published_n_blind": 6294,
        "published_fraction": 0.252,
        "matches_published": bool(n == 24941 and k == 6294),
        "n_material": int(d["material"].sum()),
        "frac_material": float(d["material"].mean()),
        "n_undetected": int(d["undetected"].sum()),
        "frac_undetected": float(d["undetected"].mean()),
        "frac_undetected_given_material": float(
            d.loc[d["material"], "undetected"].mean()
        ),
    }
    print(f"[1] blind {k:,}/{n:,} = {k/n:.4f}   "
          f"(published 6,294/24,941 = 0.252)")
    print(f"    P(material) = {d['material'].mean():.4f}   "
          f"P(undetected) = {d['undetected'].mean():.4f}   "
          f"P(undetected|material) = "
          f"{d.loc[d['material'],'undetected'].mean():.4f}")

    # ---- 2. per-region table -------------------------------------------
    g = d.groupby("glacier_region")
    reg = pd.DataFrame({
        "n": g.size(),
        "n_blind": g["blind"].sum(),
        "blind_frac": g["blind"].mean(),
        "frac_material": g["material"].mean(),
        "frac_undetected": g["undetected"].mean(),
        "med_nyears": g["n_years_clean"].median(),
        "med_area": g["db_area_km2"].median(),
        "med_abs_dmdtda": g["dmdtda"].apply(lambda s: s.abs().median()),
        "med_detect_limit": g["detect_limit_frac"].median(),
        "med_se_frac": g["se_frac"].median(),
        "med_abs_rate_frac": g["rate_frac"].apply(lambda s: s.abs().median()),
    }).reset_index()
    reg["frac_undetected_given_material"] = (
        d[d["material"]].groupby("glacier_region")["undetected"].mean()
        .reindex(reg["glacier_region"]).to_numpy()
    )
    reg = reg[reg["n"] >= MIN_REGION_N].sort_values("blind_frac").reset_index(drop=True)
    reg[["blind_lo", "blind_hi"]] = pd.DataFrame(
        [wilson(int(r.n_blind), int(r.n)) for r in reg.itertuples()],
        index=reg.index,
    )
    out["per_region"] = reg.to_dict(orient="records")
    print("\n[2] per-region (n >= 50)")
    print(reg[["glacier_region", "n", "blind_frac", "frac_material",
               "frac_undetected", "med_nyears", "med_area",
               "med_detect_limit", "med_abs_dmdtda"]]
          .to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    # SI S4 cross-check on the detection-limit column
    out["si_s4_detection_limit_crosscheck"] = {
        r.glacier_region: {
            "recomputed_limit_pct_per_yr": float(r.med_detect_limit),
            "frac_below_own_region_limit": float(
                (d.loc[d["glacier_region"] == r.glacier_region, "rate_frac"].abs()
                 < r.med_detect_limit).mean()
            ),
        }
        for r in reg.itertuples()
    }

    # ---- 3. the four asserted region-level correlations ------------------
    corrs = {}
    for name, col, sign_note in [
        ("median_record_length", "med_nyears", "asserted -0.77"),
        ("median_area_km2", "med_area", "asserted -0.81"),
        ("region_detection_limit_pct_per_yr", "med_detect_limit", "asserted +0.84"),
        ("median_abs_dmdtda", "med_abs_dmdtda", "asserted +0.06 (P=0.85)"),
    ]:
        pe = boot_corr(reg[col].to_numpy(), reg["blind_frac"].to_numpy(), "pearson")
        sp = boot_corr(reg[col].to_numpy(), reg["blind_frac"].to_numpy(), "spearman")
        corrs[name] = {"asserted": sign_note, "pearson": pe, "spearman": sp}
        print(f"\n[3] blind_frac vs {name}: "
              f"pearson r = {pe['r']:+.3f} (P = {pe['p']:.3g}) "
              f"boot95 [{pe['boot_ci'][0]:+.3f},{pe['boot_ci'][1]:+.3f}] | "
              f"spearman {sp['r']:+.3f} (P = {sp['p']:.3g})   [{sign_note}]")
    # log-area too, since the physical scaling is in log
    corrs["log10_median_area"] = {
        "asserted": "not asserted; added because the scaling is logarithmic",
        "pearson": boot_corr(np.log10(reg["med_area"].to_numpy()),
                             reg["blind_frac"].to_numpy(), "pearson"),
    }
    out["region_level_correlations"] = corrs

    # ---- 4. blind fraction by record-length stratum ---------------------
    edges = [9, 20, 25, 30, 35, 38, 41, 100]
    labels = ["10-20", "21-25", "26-30", "31-35", "36-38", "39-41", "42+"]
    d["nyc_bin"] = pd.cut(d["n_years_clean"], edges, labels=labels)
    strat = d.groupby("nyc_bin", observed=True).agg(
        n=("blind", "size"), n_blind=("blind", "sum"),
        blind_frac=("blind", "mean"),
        frac_material=("material", "mean"),
        frac_undetected=("undetected", "mean"),
        med_area=("db_area_km2", "median"),
        med_abs_dmdtda=("dmdtda", lambda s: s.abs().median()),
        med_detect=("detect_limit_frac", "median"),
    ).reset_index()
    strat["nyc_bin"] = strat["nyc_bin"].astype(str)
    strat[["lo", "hi"]] = pd.DataFrame(
        [wilson(int(r.n_blind), int(r.n)) for r in strat.itertuples()],
        index=strat.index)
    out["by_record_length_stratum"] = strat.to_dict(orient="records")
    print("\n[4] blind fraction by record-length stratum (all regions pooled)")
    print(strat.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))
    out["asserted_gradient_check"] = {
        "asserted_le20yr": "0.525-0.546",
        "recomputed_le20yr": float(d.loc[d["n_years_clean"] <= 20, "blind"].mean()),
        "recomputed_le20yr_wilson": list(wilson(
            int(d.loc[d["n_years_clean"] <= 20, "blind"].sum()),
            int((d["n_years_clean"] <= 20).sum()))),
        "asserted_39_41yr": "0.084-0.108",
        "recomputed_39_41yr": float(
            d.loc[d["n_years_clean"].between(39, 41), "blind"].mean()),
        "recomputed_39_41yr_wilson": list(wilson(
            int(d.loc[d["n_years_clean"].between(39, 41), "blind"].sum()),
            int(d["n_years_clean"].between(39, 41).sum()))),
        "fine_bins": {
            lbl: {"n": int(m.sum()),
                  "blind_frac": float(d.loc[m, "blind"].mean()),
                  "wilson95": list(wilson(int(d.loc[m, "blind"].sum()),
                                          int(m.sum())))}
            for lbl, m in {
                "<=15": d["n_years_clean"] <= 15,
                "16-20": d["n_years_clean"].between(16, 20),
                "<=20": d["n_years_clean"] <= 20,
                "39": d["n_years_clean"] == 39,
                "40": d["n_years_clean"] == 40,
                "39-40": d["n_years_clean"].between(39, 40),
                ">=39": d["n_years_clean"] >= 39,
            }.items()
        },
    }

    # ---- 5. THE DECISIVE TEST -------------------------------------------
    # 5a. per-region blind fraction WITHIN record-length strata
    within = []
    for lab in labels:
        sub = d[d["nyc_bin"] == lab]
        gg = sub.groupby("glacier_region")["blind"].agg(["size", "sum", "mean"])
        gg = gg[gg["size"] >= 20]
        for r_, row in gg.iterrows():
            lo, hi = wilson(int(row["sum"]), int(row["size"]))
            within.append({"stratum": lab, "glacier_region": r_,
                           "n": int(row["size"]), "blind_frac": float(row["mean"]),
                           "lo": lo, "hi": hi})
    out["within_stratum_region_blind"] = within
    wdf = pd.DataFrame(within)

    # rank agreement between the pooled ordering and each stratum's ordering
    pooled_rank = reg.set_index("glacier_region")["blind_frac"]
    rank_agree = {}
    for lab in labels:
        s = wdf[wdf["stratum"] == lab]
        common = [r_ for r_ in s["glacier_region"] if r_ in pooled_rank.index]
        if len(common) >= 4:
            a = pooled_rank.loc[common].to_numpy()
            b = s.set_index("glacier_region").loc[common, "blind_frac"].to_numpy()
            rr = stats.spearmanr(a, b)
            rank_agree[lab] = {"n_regions": len(common),
                               "spearman_vs_pooled": float(rr[0]),
                               "p": float(rr[1]),
                               "regions": common,
                               "pooled": a.tolist(), "within": b.tolist(),
                               "spread_pooled": float(a.max() - a.min()),
                               "spread_within": float(b.max() - b.min())}
    out["rank_agreement_pooled_vs_stratum"] = rank_agree
    print("\n[5a] per-region blind fraction inside record-length strata "
          "(regions with n >= 20 in the stratum)")
    for lab in labels:
        s = wdf[wdf["stratum"] == lab].sort_values("blind_frac")
        if len(s) == 0:
            continue
        ra = rank_agree.get(lab, {})
        print(f"  --- {lab} yr ---  "
              f"spearman vs pooled ordering: "
              f"{ra.get('spearman_vs_pooled', float('nan')):+.3f} "
              f"(k = {ra.get('n_regions', 0)}); "
              f"spread {ra.get('spread_within', float('nan')):.3f} "
              f"vs pooled {ra.get('spread_pooled', float('nan')):.3f}")
        for _, row in s.iterrows():
            print(f"      {row.glacier_region:<22s} n={int(row.n):5d}  "
                  f"{row.blind_frac:.3f} [{row.lo:.3f},{row.hi:.3f}]")

    # 5b. common-support check: can regions even be compared at fixed length?
    support = pd.crosstab(d["glacier_region"], d["nyc_bin"])
    out["record_length_common_support"] = support.to_dict()
    out["record_length_overlap_note"] = {
        r_: {"n_total": int(support.loc[r_].sum()),
             "n_at_31plus_yr": int(support.loc[r_, ["31-35", "36-38", "39-41", "42+"]]
                                   .sum())}
        for r_ in support.index
    }

    # 5c. direct standardisation to the global record-length distribution
    wts = d["nyc_bin"].value_counts(normalize=True)
    std_rows = []
    for r_ in reg["glacier_region"]:
        sub = d[d["glacier_region"] == r_]
        cells = sub.groupby("nyc_bin", observed=True)["blind"].agg(["size", "mean"])
        cells = cells[cells["size"] >= 10]
        if len(cells) == 0:
            continue
        w = wts.reindex(cells.index).fillna(0.0)
        cover = float(w.sum())
        std = float((cells["mean"] * w).sum() / w.sum()) if w.sum() > 0 else np.nan
        std_rows.append({
            "glacier_region": r_,
            "crude_blind_frac": float(sub["blind"].mean()),
            "std_blind_frac": std,
            "weight_coverage": cover,
            "n_cells_used": int(len(cells)),
        })
    sdf = pd.DataFrame(std_rows).sort_values("crude_blind_frac")
    out["direct_standardisation_record_length"] = sdf.to_dict(orient="records")
    ok = sdf[sdf["weight_coverage"] >= 0.5]
    if len(ok) >= 4:
        rr = stats.spearmanr(ok["crude_blind_frac"], ok["std_blind_frac"])
        out["standardisation_rank_agreement"] = {
            "n_regions_with_coverage_ge_0.5": int(len(ok)),
            "spearman": float(rr[0]), "p": float(rr[1]),
            "crude_spread": float(ok["crude_blind_frac"].max()
                                  - ok["crude_blind_frac"].min()),
            "std_spread": float(ok["std_blind_frac"].max()
                                - ok["std_blind_frac"].min()),
        }
    print("\n[5c] direct standardisation to the global record-length mix")
    print(sdf.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))

    # 5d. logistic decomposition: how much of the region effect survives
    #     record length, then record length + size?
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf

        m = d[d["glacier_region"].isin(reg["glacier_region"])].copy()
        m["log_area"] = np.log10(m["db_area_km2"])
        m["abs_mb"] = m["dmdtda"].abs()
        m["log_se"] = np.log10(m["se_frac"].clip(1e-6))
        models = {
            "region_only": "blind ~ C(glacier_region)",
            "nyears_only": "blind ~ n_years_clean",
            "nyears_logarea": "blind ~ n_years_clean + log_area",
            "log_se_only": "blind ~ log_se",
            "nyears_logarea_region": "blind ~ n_years_clean + log_area + C(glacier_region)",
            "log_se_region": "blind ~ log_se + C(glacier_region)",
            "log_se_absmb": "blind ~ log_se + abs_mb",
        }
        fitres = {}
        for nm, f in models.items():
            fit = smf.glm(f, data=m, family=sm.families.Binomial()).fit()
            fitres[nm] = {
                "llf": float(fit.llf), "df_model": int(fit.df_model),
                "pseudo_r2_mcfadden": float(1 - fit.llf / fit.llnull),
                "aic": float(fit.aic),
            }
            print(f"[5d] {nm:<28s} McFadden R2 = "
                  f"{fitres[nm]['pseudo_r2_mcfadden']:.4f}  df = {fit.df_model}")
        # LR test: does region add anything beyond record length + size?
        f_red = smf.glm(models["nyears_logarea"], data=m,
                        family=sm.families.Binomial()).fit()
        f_full = smf.glm(models["nyears_logarea_region"], data=m,
                         family=sm.families.Binomial()).fit()
        lr = 2 * (f_full.llf - f_red.llf)
        ddf = int(f_full.df_model - f_red.df_model)
        fitres["lr_region_beyond_nyears_and_area"] = {
            "lr_stat": float(lr), "df": ddf,
            "p": float(stats.chi2.sf(lr, ddf)),
        }
        out["logistic_decomposition"] = fitres
    except Exception as exc:  # pragma: no cover
        out["logistic_decomposition"] = {"error": repr(exc)}

    # 5e. joint strata: record length AND glacier-size band
    d["area_band"] = pd.cut(d["db_area_km2"], [0, 2, 5, 20, 1e6],
                            labels=["1-2", "2-5", "5-20", ">20"])
    joint = []
    for lab in labels:
        for ab in ["1-2", "2-5", "5-20", ">20"]:
            sub = d[(d["nyc_bin"] == lab) & (d["area_band"] == ab)]
            gg = sub.groupby("glacier_region")["blind"].agg(["size", "sum", "mean"])
            gg = gg[gg["size"] >= 25]
            if len(gg) >= 4:
                joint.append({
                    "record_stratum": lab, "area_band": ab,
                    "n_regions": int(len(gg)),
                    "spread": float(gg["mean"].max() - gg["mean"].min()),
                    "min_region": str(gg["mean"].idxmin()),
                    "max_region": str(gg["mean"].idxmax()),
                    "per_region": {str(i): [int(r["size"]), float(r["mean"])]
                                   for i, r in gg.iterrows()},
                })
    out["joint_strata_recordlength_x_size"] = joint
    print("\n[5e] joint strata (record length x size band), regions with n >= 25")
    for jj in joint:
        print(f"  {jj['record_stratum']:>6s} yr / {jj['area_band']:>5s} km2  "
              f"k={jj['n_regions']:2d}  spread={jj['spread']:.3f}  "
              f"({jj['min_region']} -> {jj['max_region']})")

    # 5f. counterfactual decomposition of the regional geography.
    #     undetected  <=>  |rate| / se < t_crit.  Two knobs: the SIGNAL (the
    #     glacier's own fractional area-change rate, a glacier property) and
    #     the NOISE se (record length x residual scatter / sqrt(Sxx), a
    #     measurement property).  Swap one at a time.
    mat0 = d[d["material"]].copy()
    keep = mat0["glacier_region"].isin(reg["glacier_region"])
    mat0 = mat0[keep]
    g_se = float(mat0["se_frac"].median())
    g_df = float(mat0["df"].median())
    g_rate = float(mat0["rate_frac"].abs().median())
    tc_glob = float(stats.t.isf(0.025, g_df))
    cf = pd.DataFrame({
        "observed": mat0.groupby("glacier_region")["undetected"].mean(),
        "n": mat0.groupby("glacier_region").size(),
        # (A) equalise the measurement side: every glacier gets the global se/df
        "cf_common_noise": mat0.assign(
            u=(mat0["rate_frac"].abs() < tc_glob * g_se)
        ).groupby("glacier_region")["u"].mean(),
        # (B) equalise the glaciological side: every glacier gets the global
        #     median |rate|, keeps its own se and df
        "cf_common_signal": mat0.assign(
            u=(g_rate < stats.t.isf(0.025, mat0["df"]) * mat0["se_frac"])
        ).groupby("glacier_region")["u"].mean(),
    })
    obs_spread = float(cf["observed"].max() - cf["observed"].min())
    out["counterfactual_decomposition"] = {
        "description": (
            "undetected <=> |rate|/se < t_crit. cf_common_noise gives every "
            "glacier the global median standard error and df, keeping its own "
            "area-change rate: what survives is glaciological. "
            "cf_common_signal gives every glacier the global median |rate|, "
            "keeping its own standard error: what survives is measurement "
            "power."
        ),
        "global_median_se_frac_pct_per_yr": g_se,
        "global_median_df": g_df,
        "global_median_abs_rate_frac_pct_per_yr": g_rate,
        "per_region": cf.to_dict(orient="index"),
        "observed_spread": obs_spread,
        "spread_common_noise": float(cf["cf_common_noise"].max()
                                     - cf["cf_common_noise"].min()),
        "spread_common_signal": float(cf["cf_common_signal"].max()
                                      - cf["cf_common_signal"].min()),
        "spearman_obs_vs_common_noise": float(
            stats.spearmanr(cf["observed"], cf["cf_common_noise"])[0]),
        "spearman_obs_vs_common_signal": float(
            stats.spearmanr(cf["observed"], cf["cf_common_signal"])[0]),
    }
    print("\n[5f] counterfactual decomposition of P(undetected | material)")
    print(cf.to_string(float_format=lambda v: f"{v:9.3f}"))
    print(f"  observed spread {obs_spread:.3f} | "
          f"common-noise (glaciology only) "
          f"{out['counterfactual_decomposition']['spread_common_noise']:.3f} | "
          f"common-signal (power only) "
          f"{out['counterfactual_decomposition']['spread_common_signal']:.3f}")

    # 5g. implied residual scatter of the fractional-area series.
    #     se = sigma / sqrt(Sxx); with contiguous years Sxx = n(n^2-1)/12.
    #     Approximate, because clean years are not always contiguous.
    nn = d["n_years_clean"].to_numpy(float)
    d["sigma_frac_pct"] = d["se_frac"] * np.sqrt(nn * (nn * nn - 1) / 12.0)
    sig = d.groupby("glacier_region")["sigma_frac_pct"].median()
    sig = sig.reindex(reg["glacier_region"])
    out["implied_residual_scatter"] = {
        "note": ("sigma = se * sqrt(Sxx), Sxx approximated as n(n^2-1)/12 "
                 "(contiguous-year assumption). units: %/yr of db_area, i.e. "
                 "the year-to-year scatter of the classified area about its "
                 "own trend, in percent of glacier area."),
        "per_region_median_pct": sig.to_dict(),
        "corr_with_blind_frac": boot_corr(sig.to_numpy(),
                                          reg["blind_frac"].to_numpy(),
                                          "spearman"),
    }
    print("\n[5g] implied residual scatter of the area series (% of area)")
    print(sig.to_string(float_format=lambda v: f"{v:8.2f}"))

    # ---- 6. equivalence (TOST) on the blind glaciers ---------------------
    b = d[d["blind"]].copy()
    tost = {}
    for margin in [0.10, 0.25, 0.50, 1.00]:
        tcrit = stats.t.isf(0.05, b["df"])          # two one-sided at 0.05
        equiv = (b["rate_frac"].abs() + tcrit * b["se_frac"]) < margin
        kk = int(equiv.sum())
        # conservative variant: require the full 95% CI inside the margin
        tcrit95 = stats.t.isf(0.025, b["df"])
        kk95 = int(((b["rate_frac"].abs() + tcrit95 * b["se_frac"]) < margin).sum())
        tost[f"margin_{margin:.2f}_pct_per_yr"] = {
            "n_blind": int(len(b)),
            "n_equivalent_tost_alpha05_90pct_ci": kk,
            "frac_equivalent_tost_alpha05_90pct_ci": kk / len(b),
            "wilson95": list(wilson(kk, len(b))),
            "n_equivalent_conservative_95pct_ci": kk95,
            "frac_equivalent_conservative_95pct_ci": kk95 / len(b),
        }
        print(f"[6] TOST margin {margin:.2f} %/yr: "
              f"{kk:,}/{len(b):,} = {kk/len(b):.4f} of blind glaciers can be "
              f"POSITIVELY declared area-stable "
              f"(conservative 95% CI variant: {kk95/len(b):.4f})")
    tost["asserted_at_0.25"] = "3.1%"
    # the honest reformulation of R5: material mass change AND positively
    # demonstrated area stability, over the whole matched population
    tc90_all = stats.t.isf(0.05, d["df"])
    d["area_stable_025"] = (d["rate_frac"].abs() + tc90_all * d["se_frac"]) < 0.25
    tost["R5_under_equivalence_definition"] = {
        "definition": ("material |dmdtda| > 0.25 AND 90% CI on the fractional "
                       "area-change rate entirely inside +/-0.25 %/yr"),
        "n": int((d["material"] & d["area_stable_025"]).sum()),
        "fraction_of_matched": float((d["material"] & d["area_stable_025"]).mean()),
        "published_significance_based_fraction": k / n,
    }
    print(f"[6] R5 under an equivalence definition instead of a "
          f"non-significance definition: "
          f"{tost['R5_under_equivalence_definition']['n']:,}/{n:,} = "
          f"{tost['R5_under_equivalence_definition']['fraction_of_matched']:.4f}"
          f"  (published, significance-based: {k/n:.4f})")
    tost["median_ci95_halfwidth_pct_per_yr"] = float(
        b["detect_limit_frac"].median())
    tost["frac_blind_whose_ci95_includes_1pct_per_yr"] = float(
        ((b["rate_frac"].abs() + b["detect_limit_frac"]) > 1.0).mean())
    tost["frac_blind_whose_ci95_includes_0.25pct_per_yr"] = float(
        ((b["rate_frac"].abs() + b["detect_limit_frac"]) > 0.25).mean())
    out["equivalence_tost"] = tost

    # same thing per region, and for the non-blind comparison group
    tcrit = stats.t.isf(0.05, b["df"])
    b["equiv_025"] = (b["rate_frac"].abs() + tcrit * b["se_frac"]) < TOST_MARGIN
    per_eq = b.groupby("glacier_region")["equiv_025"].agg(["size", "sum", "mean"])
    out["equivalence_per_region_margin_0.25"] = {
        r_: {"n_blind": int(row["size"]), "n_equivalent": int(row["sum"]),
             "frac_equivalent": float(row["mean"])}
        for r_, row in per_eq.iterrows()
    }

    # ---- 7. Central Europe --------------------------------------------
    ce = d[d["glacier_region"] == "Central Europe"]
    ce_b = ce[ce["blind"]]
    tcrit_ce = stats.t.isf(0.05, ce_b["df"])
    ce_eq = ((ce_b["rate_frac"].abs() + tcrit_ce * ce_b["se_frac"])
             < TOST_MARGIN).sum()
    # what does Central Europe look like at a fixed record length?
    ce_by_len = ce.groupby("nyc_bin", observed=True)["blind"].agg(
        ["size", "sum", "mean"])
    out["central_europe"] = {
        "n_matched": int(len(ce)),
        "n_in_analysis_population_region": int(
            (pd.read_csv(ROOT / "glacier_outputs/paper/global_results_combined.csv",
                         usecols=["glacier_region"])["glacier_region"]
             == "Central Europe").sum()),
        "blind_frac": float(ce["blind"].mean()),
        "blind_wilson95": list(wilson(int(ce["blind"].sum()), int(len(ce)))),
        "frac_material": float(ce["material"].mean()),
        "frac_undetected": float(ce["undetected"].mean()),
        "frac_undetected_given_material": float(
            ce.loc[ce["material"], "undetected"].mean()),
        "median_record_length": float(ce["n_years_clean"].median()),
        "median_area_km2": float(ce["db_area_km2"].median()),
        "median_abs_dmdtda": float(ce["dmdtda"].abs().median()),
        "median_detect_limit_pct_per_yr": float(ce["detect_limit_frac"].median()),
        "median_abs_rate_frac_pct_per_yr": float(ce["rate_frac"].abs().median()),
        "n_blind": int(len(ce_b)),
        "n_blind_equivalent_at_0.25": int(ce_eq),
        "frac_blind_equivalent_at_0.25": float(ce_eq / len(ce_b)) if len(ce_b) else None,
        "by_record_length": {
            str(i): {"n": int(r["size"]), "n_blind": int(r["sum"]),
                     "blind_frac": float(r["mean"])}
            for i, r in ce_by_len.iterrows()},
        "match_rate_note": (
            "Central Europe contributes 161 matched glaciers; the quotable "
            "75% is 120 of 161."),
    }
    print("\n[7] Central Europe")
    for kk_, vv in out["central_europe"].items():
        if not isinstance(vv, dict):
            print(f"    {kk_}: {vv}")
    print("    by record length:")
    print(ce_by_len.to_string())

    # ---- 8. a direct falsifiable prediction of the power reading --------
    # If "blind" is only power, then the observed regional blind fractions
    # should be predictable from each glacier's OWN standard error alone,
    # with a single common assumed true fractional rate.  Fit that one
    # parameter globally and see how well the regional pattern comes out.
    mat = d[d["material"]].copy()

    def pred_undetected(rate_true: float) -> np.ndarray:
        # P(|t| < t_crit) for a true |rate| = rate_true, glacier-specific se
        ncp = rate_true / mat["se_frac"].to_numpy()
        tc = stats.t.isf(0.025, mat["df"].to_numpy())
        return stats.nct.cdf(tc, mat["df"].to_numpy(), ncp) - \
            stats.nct.cdf(-tc, mat["df"].to_numpy(), ncp)

    grid = np.linspace(0.05, 3.0, 60)
    obs = float(mat["undetected"].mean())
    preds = np.array([np.nanmean(pred_undetected(r_)) for r_ in grid])
    best = float(grid[np.nanargmin(np.abs(preds - obs))])
    p_hat = pred_undetected(best)
    mat["p_undetected_pred"] = p_hat
    pr = mat.groupby("glacier_region").agg(
        n=("undetected", "size"),
        obs=("undetected", "mean"),
        pred=("p_undetected_pred", "mean"))
    pr = pr[pr["n"] >= MIN_REGION_N]
    rr = stats.spearmanr(pr["obs"], pr["pred"])
    rp = stats.pearsonr(pr["obs"], pr["pred"])
    out["pure_power_forward_model"] = {
        "description": (
            "one global free parameter: a common true |fractional area-change "
            "rate| for every glacier. glacier-specific standard errors and "
            "dfs then give P(trend not significant) via the noncentral t. "
            "if the regional geography of blindness is reproduced, no "
            "glaciological variation between regions is needed to explain it."
        ),
        "fitted_common_true_rate_pct_per_yr": best,
        "observed_global_frac_undetected_given_material": obs,
        "predicted_global": float(np.nanmean(p_hat)),
        "per_region": {r_: {"n": int(row.n), "observed": float(row.obs),
                            "predicted": float(row.pred)}
                       for r_, row in pr.iterrows()},
        "spearman_obs_vs_pred": float(rr[0]),
        "spearman_p": float(rr[1]),
        "pearson_obs_vs_pred": float(rp[0]),
        "pearson_p": float(rp[1]),
    }
    print(f"\n[8] pure-power forward model: one common true rate "
          f"{best:.2f} %/yr reproduces the regional ordering of "
          f"P(undetected|material) at spearman {rr[0]:+.3f} "
          f"(P = {rr[1]:.3g}), pearson {rp[0]:+.3f}")
    print(pr.to_string(float_format=lambda v: f"{v:8.3f}"))

    # ---- 9. signal versus noise, the two terms of the significance test --
    # undetected <=> |rate| / se < t_crit.  Regress the regional blind
    # fraction on each term separately and partial each out of the other.
    def rank(a):
        return stats.rankdata(np.asarray(a, float))

    def partial_spearman(x, y, z):
        rx, ry, rz = rank(x), rank(y), rank(z)
        ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        rr = stats.pearsonr(ex, ey)
        return {"r": float(rr[0]), "p": float(rr[1])}

    bf = reg["blind_frac"].to_numpy()
    sig_v = reg["med_abs_rate_frac"].to_numpy()     # glaciological term
    noi_v = reg["med_se_frac"].to_numpy()           # measurement term
    snr = sig_v / noi_v
    sens = sig_v / reg["med_abs_dmdtda"].to_numpy()  # %/yr area per m w.e./yr
    out["signal_vs_noise"] = {
        "note": ("signal = regional median |fractional area-change rate| "
                 "(%/yr); noise = regional median standard error of that "
                 "rate (%/yr). the significance test compares their ratio "
                 "to t_crit."),
        "per_region": {
            r_: {"signal_pct_per_yr": float(s_), "noise_pct_per_yr": float(nz),
                 "snr": float(q), "area_sensitivity_pct_per_mwe": float(se_)}
            for r_, s_, nz, q, se_ in zip(reg["glacier_region"], sig_v,
                                          noi_v, snr, sens)},
        "spearman_blind_vs_noise": boot_corr(noi_v, bf, "spearman"),
        "spearman_blind_vs_signal": boot_corr(sig_v, bf, "spearman"),
        "spearman_blind_vs_snr": boot_corr(snr, bf, "spearman"),
        "spearman_blind_vs_area_sensitivity": boot_corr(sens, bf, "spearman"),
        "partial_blind_noise_given_signal": partial_spearman(noi_v, bf, sig_v),
        "partial_blind_signal_given_noise": partial_spearman(sig_v, bf, noi_v),
    }
    sv = out["signal_vs_noise"]
    print("\n[9] the two terms of the significance test, across 13 regions")
    print(f"    blind vs NOISE  (measurement): spearman "
          f"{sv['spearman_blind_vs_noise']['r']:+.3f} "
          f"(P = {sv['spearman_blind_vs_noise']['p']:.3g}, "
          f"boot95 [{sv['spearman_blind_vs_noise']['boot_ci'][0]:+.3f},"
          f"{sv['spearman_blind_vs_noise']['boot_ci'][1]:+.3f}])")
    print(f"    blind vs SIGNAL (glaciology) : spearman "
          f"{sv['spearman_blind_vs_signal']['r']:+.3f} "
          f"(P = {sv['spearman_blind_vs_signal']['p']:.3g}, "
          f"boot95 [{sv['spearman_blind_vs_signal']['boot_ci'][0]:+.3f},"
          f"{sv['spearman_blind_vs_signal']['boot_ci'][1]:+.3f}])")
    print(f"    partial noise | signal: "
          f"{sv['partial_blind_noise_given_signal']['r']:+.3f} "
          f"(P = {sv['partial_blind_noise_given_signal']['p']:.3g})")
    print(f"    partial signal | noise: "
          f"{sv['partial_blind_signal_given_noise']['r']:+.3f} "
          f"(P = {sv['partial_blind_signal_given_noise']['p']:.3g})")
    print(f"    blind vs area sensitivity (|rate| per unit |dmdtda|): "
          f"{sv['spearman_blind_vs_area_sensitivity']['r']:+.3f} "
          f"(P = {sv['spearman_blind_vs_area_sensitivity']['p']:.3g})")

    # ---- 10. does the area record itself look right where blindness is
    #          highest?  endpoint change is an independent read on the same
    #          series and does not use the trend fit at all.
    ep = d.dropna(subset=["ice_area_1990", "ice_area_2024"]).copy()
    ep = ep[ep["ice_area_1990"] > 0]
    ep["endpoint_pct"] = ((ep["ice_area_2024"] - ep["ice_area_1990"])
                          / ep["ice_area_1990"] * 100.0)
    epr = ep.groupby("glacier_region").agg(
        n_endpoint=("endpoint_pct", "size"),
        median_endpoint_pct_1990_2024=("endpoint_pct", "median"),
        median_fitted_rate_frac=("rate_frac", "median"))
    epr["implied_pct_per_yr"] = epr["median_endpoint_pct_1990_2024"] / 34.0
    epr = epr.reindex(reg["glacier_region"])
    out["endpoint_crosscheck"] = {
        "note": ("independent read on the same area series: the 1990->2024 "
                 "endpoint change, which does not use the trend fit. it "
                 "agrees with the fitted rate, so the small Alpine "
                 "fractional rate is a property of the classified area "
                 "record, not of the regression. whether ~9% Alpine area "
                 "loss over 34 years is credible is a question for the "
                 "authors; this script does not answer it."),
        "per_region": epr.to_dict(orient="index"),
    }
    print("\n[10] endpoint 1990->2024 cross-check on the area record")
    print(epr.to_string(float_format=lambda v: f"{v:9.3f}"))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
