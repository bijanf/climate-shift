#!/usr/bin/env python3
"""SI Sect. S5 - functional form and errors in variables.

Two jobs.

(1) RECOMPUTE the cross-validated functional-form comparison that the old SI
    Table S5 reports (linear / quadratic / LOWESS, 5-fold, plus mutual
    information), using the manuscript's own estimator
    (scripts/si_supporting_analyses.py:237-286) and then stress it: CV-seed,
    number of folds, LOWESS bandwidth, the trim, and the choice of null model
    in the out-of-fold R^2.  The old SI quotes 0.1439 ("0.144"); this script
    states what that number is sensitive to.

(2) ARCHIVE the reliability-ratio sweep behind the errors-in-variables
    paragraph.  lambda_x is a LOWER bound (both estimators charge every
    departure from a straight line to error), so the admissible range is
    [lambda_x_hat, 1].  Sweeping it says whether the >= 1/6 conclusion on the
    >= 25-valid-year subsample depends on the predictor-error correction at
    all.  R^2 point values themselves come from
    glacier_outputs/stage_a/a2_3_disattenuation.json and its verifier; this
    script only sweeps them.

Writes glacier_outputs/stage_a/si_S05_functional_form.json.
Read-only with respect to every other file in the repository.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from statsmodels.nonparametric.smoothers_lowess import lowess

ROOT = Path("/home/bijanf/Documents/climate_shift")
MATCHED = ROOT / "glacier_outputs/paper/validation/hugonnet_matched.csv"
A23 = ROOT / "glacier_outputs/stage_a/a2_3_disattenuation.json"
OUT = ROOT / "glacier_outputs/stage_a/si_S05_functional_form.json"
ONE_SIXTH = 1.0 / 6.0


def sha() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


df = pd.read_csv(MATCHED, low_memory=False)
denom = df["db_area_km2"].where(df["db_area_km2"] > 0)
df["x"] = df["retreat_rate_km2_per_year"] / denom * 100.0
df = df.dropna(subset=["x", "dmdtda"])
df = df[np.isfinite(df["x"]) & np.isfinite(df["dmdtda"])].copy()
X = df["x"].to_numpy(float)
Y = df["dmdtda"].to_numpy(float)
SY = df["err_dmdtda"].to_numpy(float)

out: dict = {
    "task": "SI S5 - functional form recomputation and lambda_x sweep",
    "git_sha": sha(),
    "n_matched": int(len(df)),
}


def cv_scores(x, y, seed=42, folds=5, frac=0.3, trim=(0.5, 99.5),
              null="train_mean", it=3):
    """Manuscript estimator; `null` selects the SST reference."""
    lo, hi = np.percentile(x, list(trim))
    keep = (x >= lo) & (x <= hi)
    xt, yt = x[keep], y[keep]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(xt))
    xt, yt = xt[perm], yt[perm]
    fold = np.array_split(np.arange(len(xt)), folds)
    gm = yt.mean()

    def cv(predict):
        sse = sst = 0.0
        for k in range(folds):
            te = fold[k]
            tr = np.concatenate([fold[j] for j in range(folds) if j != k])
            p = predict(xt[tr], yt[tr], xt[te])
            ref = yt[tr].mean() if null == "train_mean" else gm
            sse += float(((yt[te] - p) ** 2).sum())
            sst += float(((yt[te] - ref) ** 2).sum())
        return 1.0 - sse / sst

    return {
        "n_after_trim": int(len(xt)),
        "lin": float(cv(lambda a, b, c: np.polyval(np.polyfit(a, b, 1), c))),
        "quad": float(cv(lambda a, b, c: np.polyval(np.polyfit(a, b, 2), c))),
        "lowess": float(cv(lambda a, b, c: np.interp(
            c, *lowess(b, a, frac=frac, it=it, return_sorted=True).T))),
        "keep": keep,
    }


# ---- 1. the manuscript's own configuration, reproduced -------------------
base = cv_scores(X, Y)
keep = base.pop("keep")
xt, yt, syt = X[keep], Y[keep], SY[keep]
lam_y_trim = float(1.0 - np.mean(syt ** 2) / np.var(yt, ddof=1))
r2_in_sample = float(stats.linregress(xt, yt).rvalue ** 2)
mi = [float(mutual_info_regression(xt.reshape(-1, 1), yt, random_state=s)[0])
      for s in range(10)]

out["reproduction"] = {
    "config": "trim x to central 99%, shuffle seed 42, 5-fold, out-of-fold "
              "R2 against the training-fold mean, LOWESS frac=0.3",
    "n_after_trim": base["n_after_trim"],
    "cv_r2_linear": base["lin"],
    "cv_r2_quadratic": base["quad"],
    "cv_r2_lowess": base["lowess"],
    "r2_linear_in_sample": r2_in_sample,
    "in_sample_minus_out_of_fold_linear": r2_in_sample - base["lin"],
    "mutual_information_nats_seed0": mi[0],
    "mutual_information_nats_mean_seeds_0_9": float(np.mean(mi)),
    "mutual_information_nats_sd_seeds_0_9": float(np.std(mi, ddof=1)),
    "old_SI_table_S5": {"linear": 0.0896, "quadratic": 0.1328,
                        "lowess": 0.1439, "mutual_information_nats": 0.111,
                        "n": 24691},
    "archived_si_supporting_analyses_json": {
        "cv_r2_linear": 0.08963617502507248,
        "cv_r2_quadratic": 0.1327695146264385,
        "cv_r2_lowess": 0.14390847248248684,
        "r2_linear_in_sample": 0.08988072098623384,
        "mutual_information_nats": 0.11097690933686888,
        "n": 24691},
    "lambda_y_on_trimmed_sample": lam_y_trim,
    "cv_r2_lowess_response_corrected": base["lowess"] / lam_y_trim,
}

# ---- 2. what the 0.144 is sensitive to ----------------------------------
seeds = [cv_scores(X, Y, seed=s) for s in range(20)]
low = np.array([s["lowess"] for s in seeds])
lin = np.array([s["lin"] for s in seeds])
out["seed_stability"] = {
    "seeds": list(range(20)),
    "cv_r2_lowess_mean": float(low.mean()), "cv_r2_lowess_sd": float(low.std(ddof=1)),
    "cv_r2_lowess_min": float(low.min()), "cv_r2_lowess_max": float(low.max()),
    "cv_r2_linear_mean": float(lin.mean()), "cv_r2_linear_sd": float(lin.std(ddof=1)),
}

variants = {}
for tag, kw in [
    ("folds_10", dict(folds=10)),
    ("folds_20", dict(folds=20)),
    ("bandwidth_0.1", dict(frac=0.1)),
    ("bandwidth_0.2", dict(frac=0.2)),
    ("bandwidth_0.5", dict(frac=0.5)),
    ("no_trim", dict(trim=(0.0, 100.0))),
    ("trim_central_95pct", dict(trim=(2.5, 97.5))),
    ("null_global_mean", dict(null="global_mean")),
    ("lowess_it_0", dict(it=0)),
    ("lowess_it_1", dict(it=1)),
    ("no_trim_lowess_it_0", dict(trim=(0.0, 100.0), it=0)),
    ("no_trim_lowess_it_1", dict(trim=(0.0, 100.0), it=1)),
]:
    v = cv_scores(X, Y, **kw)
    v.pop("keep")
    variants[tag] = v
out["variants"] = variants

# ---- 3. lambda_x sweep on the disattenuated linear R^2 -------------------
a23 = json.loads(A23.read_text())
sweep = {}
for tag, blk in [("full_sample", a23["full_sample"]),
                 ("subset_n_years_clean_ge_25", a23["subset_n_years_clean_ge_25"])]:
    r2o = blk["r2_observed"]
    lam_y = blk["lambda_y"]
    lam_x_hat = blk["lambda_x"]
    grid = list(np.round(np.arange(0.775, 1.0001, 0.025), 4))
    vals = {f"{g:.3f}": float(r2o / (g * lam_y)) for g in grid}
    sweep[tag] = {
        "n": blk["n"],
        "r2_observed": r2o,
        "lambda_y": lam_y,
        "lambda_x_point_estimate": lam_x_hat,
        "admissible_lambda_x_range": [0.778, 1.0],
        "r2_both_at_lambda_x_0.778": float(r2o / (0.778 * lam_y)),
        "r2_both_at_lambda_x_1.000": float(r2o / lam_y),
        "grid": vals,
        "min_over_admissible_range": float(r2o / lam_y),
        "max_over_admissible_range": float(r2o / (0.778 * lam_y)),
        "entire_range_above_one_sixth": bool(r2o / lam_y > ONE_SIXTH),
        "entire_range_below_one_sixth": bool(r2o / (0.778 * lam_y) < ONE_SIXTH),
    }
out["lambda_x_sweep"] = sweep

# ---- 4. the knife-edge: tail sensitivity of the full-sample both-error R^2 --
# NUMBERS_LEDGER.csv row "main:48-51, title" quotes 0.1775 after a 0.1% trim
# and 0.2000 winsorised at 1% without defining either operation.  Both are
# reproduced here exactly, so the definitions are on the record: the trim and
# the winsorisation are applied to BOTH variables, at the stated percentage in
# EACH tail.
bb = df.dropna(subset=["dmdtda"]).copy()
b = bb["retreat_rate_km2_per_year"]
rr = bb["retreat_r2"]
nn = bb["n_years_clean"]
bb["sx"] = (b.abs() * np.sqrt((1 - rr) / (rr * (nn - 2)))) / bb["db_area_km2"] * 100.0
bb["sy"] = bb["err_dmdtda"]
bb = bb[np.isfinite(bb["x"]) & np.isfinite(bb["dmdtda"])
        & np.isfinite(bb["sx"]) & np.isfinite(bb["sy"])]
xx = bb["x"].to_numpy(float); yy = bb["dmdtda"].to_numpy(float)
sxx = bb["sx"].to_numpy(float); syy = bb["sy"].to_numpy(float)


def eiv(x, y, sx, sy):
    lx = float(1 - np.mean(sx ** 2) / np.var(x, ddof=1))
    ly = float(1 - np.mean(sy ** 2) / np.var(y, ddof=1))
    r2 = float(stats.pearsonr(x, y)[0] ** 2)
    return {"n": int(len(x)), "r2_observed": r2, "lambda_x": lx, "lambda_y": ly,
            "r2_both": r2 / (lx * ly), "above_one_sixth": bool(r2 / (lx * ly) > ONE_SIXTH)}


tail = {"as_computed": eiv(xx, yy, sxx, syy)}
for p in (0.05, 0.1, 0.5):
    lo1, hi1 = np.percentile(xx, [p, 100 - p])
    lo2, hi2 = np.percentile(yy, [p, 100 - p])
    k = (xx >= lo1) & (xx <= hi1) & (yy >= lo2) & (yy <= hi2)
    tail[f"trim_both_{p}pct_each_tail"] = eiv(xx[k], yy[k], sxx[k], syy[k])
for p in (0.5, 1.0):
    xw = np.clip(xx, *np.percentile(xx, [p, 100 - p]))
    yw = np.clip(yy, *np.percentile(yy, [p, 100 - p]))
    tail[f"winsorise_both_{p}pct_each_tail"] = eiv(xw, yw, sxx, syy)
tail["ledger_quoted"] = {"trim_0.1pct": 0.1775, "winsorised_1pct": 0.2000}
out["tail_sensitivity_full_sample"] = tail

OUT.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "variants"}, indent=2)[:4000])
print("\nvariants:")
for k, v in variants.items():
    print(f"  {k:22s} n={v['n_after_trim']:>6,} lin={v['lin']:.4f} "
          f"quad={v['quad']:.4f} lowess={v['lowess']:.4f}")
print(f"\nwrote {OUT}")
