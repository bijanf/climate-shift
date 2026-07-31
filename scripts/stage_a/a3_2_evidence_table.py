#!/usr/bin/env python3
"""Stage A / A3.2 --- the per-region evidence table.

Real Reviewer #1 asked, in his own words, for

    "a transparent region-by-region assessment of the evidence ... and to
     acknowledge that confidence in these benchmarks varies substantially
     among regions"
    "explicitly document the evidence ... for each region and provide an
     assessment of confidence or uncertainty"

No AI reviewer asked for this.  This script builds it: ONE ROW PER REGION for
ALL FIFTEEN regions of the analysis population, including the regions that drop
silently out of one analysis or another.  Those regions appear here with their
absence marked, because the silent omission is itself an audit finding.

Columns, per region:
  * sample flow: extracted -> analysed -> matched -> used
  * Hugonnet match rate, and the match rate restricted to well-measured
    glaciers (n_years_clean >= 25, the filter the Methods claim was applied)
  * median and full range of valid years  -- this is where the ">= 25 valid
    years" misstatement at main:384-386 gets surfaced region by region
  * the area--mass Spearman rho with a SPATIALLY-AWARE interval (bootstrap
    resampling 1-degree lat/lon cells, not glaciers), alongside the naive iid
    interval so the reader can see the inflation
  * tau_R with its scaling uncertainty, NOT AVAILABLE where the region has no
    Dussaillant (2025) mass-balance coverage
  * the region's fractional-size-gradient rho (main:212-216 claims a single
    global steepening; it is significantly POSITIVE in three regions)
  * a STATED CONFIDENCE LEVEL derived from five mechanical gates, defined
    before they are applied, so a reader can disagree with a gate rather than
    with a judgement.

Outputs:
  glacier_outputs/stage_a/a3_2_evidence_table.json
  glacier_outputs/stage_a/a3_2_evidence_table.csv
  paper/review/PER_REGION_EVIDENCE.md
"""

from __future__ import annotations

import json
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
OUT_JSON = OUT_DIR / "a3_2_evidence_table.json"
OUT_CSV = OUT_DIR / "a3_2_evidence_table.csv"
OUT_MD = ROOT / "paper" / "review" / "PER_REGION_EVIDENCE.md"

SEED = 20260731
N_BOOT = 2000
CELL_DEG = 1.0  # spatial bootstrap cluster size, degrees

# ---------------------------------------------------------------------------
# CRITERIA.  Defined here, ABOVE the code that applies them, so they can be
# read and disputed independently of any result.
# ---------------------------------------------------------------------------
#
# The claim being graded, per region, is the manuscript's own regional claim
# (main:179-186): "fractional satellite area change rate ranks glaciers by
# specific mass balance in this region".
#
# G1 SAMPLE       n_used >= 50 glaciers with a finite specific mass balance.
#                 Threshold taken from the manuscript's OWN per-region
#                 inclusion rule (Fig. 2 caption, main:517: "Regions with
#                 >= 50 pairs").
# G2 COVERAGE     Hugonnet match rate (n_used / n_analysed) >= 0.50, i.e. the
#                 mass evidence covers at least half of the region's analysed
#                 glaciers, so the matched subset can be argued to describe
#                 the region rather than a corner of it.
# G3 RECORD       median n_years_clean >= 25 -- the record length the Methods
#                 CLAIM was enforced (main:384-386).  The filter that actually
#                 ran used 10 (refit_with_coverage_filter.py:40,115).
# G4 SIGN         the 95% SPATIAL cluster-bootstrap interval on the regional
#                 area--mass Spearman rho excludes zero.
# G5 SENSITIVITY  on the >= 25-valid-year subsample the region still has
#                 n >= 50, the same sign of rho, and a spatial 95% interval
#                 excluding zero -- i.e. the regional claim survives the
#                 filter the Methods describe.
#
# CONFIDENCE (mechanical, no discretion):
#   none      G1 fails             -- no evaluable regional mass evidence
#   high      all five gates pass
#   moderate  three or four gates pass
#   low       two or fewer gates pass (with G1 passing)
#
BAHR_C = 0.034
BAHR_THICK_EXP = 0.375  # H_bar[m] = 1000 * BAHR_C * A[km2] ** BAHR_THICK_EXP
# Mechanical sweep of the thickness exponent used to price the volume-area
# scaling step.  This is a SWEEP WE CHOSE, not a published uncertainty; no
# uncertainty on the Bahr exponent is stated anywhere in this repository.
BAHR_EXP_SWEEP = (0.300, 0.375, 0.450)

ALL_REGIONS = [
    "Alaska",
    "Arctic Canada North",
    "Arctic Canada South",
    "Caucasus and Middle East",
    "Central Asia",
    "Central Europe",
    "Greenland Periphery",
    "Iceland",
    "Low Latitudes",
    "New Zealand",
    "Scandinavia",
    "South Asia East",
    "South Asia West",
    "Southern Andes",
    "Svalbard",
]

NA = "NOT AVAILABLE"


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()


# ---------------------------------------------------------------------------
# bootstrap helpers
# ---------------------------------------------------------------------------
def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 5:
        return float("nan")
    if np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def cluster_bootstrap_rho(
    x: np.ndarray, y: np.ndarray, cell: np.ndarray, rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict:
    """Spearman rho with a cluster bootstrap over spatial cells.

    Resamples CELLS with replacement (all members of a drawn cell travel
    together), which is the interval a referee who believes glaciers a few km
    apart are not independent observations would want.  Also returns the naive
    iid-over-glaciers interval for contrast.
    """
    n = len(x)
    out = {
        "n": int(n),
        "rho": None,
        "ci95_spatial": None,
        "ci95_iid": None,
        "n_cells": None,
        "median_glaciers_per_cell": None,
        "p_two_sided": None,
    }
    if n < 5:
        return out
    rho = _spearman(x, y)
    out["rho"] = None if not np.isfinite(rho) else float(rho)
    out["p_two_sided"] = float(stats.spearmanr(x, y).pvalue) if n >= 5 else None

    codes, uniq = pd.factorize(cell)
    members = [np.flatnonzero(codes == k) for k in range(len(uniq))]
    out["n_cells"] = int(len(uniq))
    out["median_glaciers_per_cell"] = float(np.median([len(m) for m in members]))

    # spatial cluster bootstrap
    boots = np.empty(n_boot)
    boots[:] = np.nan
    n_cells = len(members)
    for b in range(n_boot):
        pick = rng.integers(0, n_cells, size=n_cells)
        idx = np.concatenate([members[p] for p in pick])
        boots[b] = _spearman(x[idx], y[idx])
    good = boots[np.isfinite(boots)]
    if len(good) >= 50:
        out["ci95_spatial"] = [
            float(np.percentile(good, 2.5)),
            float(np.percentile(good, 97.5)),
        ]

    # naive iid bootstrap
    boots2 = np.empty(n_boot)
    boots2[:] = np.nan
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots2[b] = _spearman(x[idx], y[idx])
    good2 = boots2[np.isfinite(boots2)]
    if len(good2) >= 50:
        out["ci95_iid"] = [
            float(np.percentile(good2, 2.5)),
            float(np.percentile(good2, 97.5)),
        ]
    return out


def cell_key(lat: np.ndarray, lon: np.ndarray, deg: float = CELL_DEG) -> np.ndarray:
    return (np.floor(lat / deg).astype(int) * 100000
            + np.floor(lon / deg).astype(int))


# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    rng = np.random.default_rng(SEED)

    print(f"[a3.2] git sha {sha}")

    # -- 1. sample flow ------------------------------------------------------
    canon = pd.read_csv(PAPER / "canonical_glacier_index.csv", low_memory=False)
    canon_dom = canon[canon["in_domain"].astype(bool)]
    n_extracted = canon_dom.groupby("glacier_region").size()
    print(f"[a3.2] canonical index: {len(canon):,} glaciers, "
          f"{len(canon_dom):,} in-domain across {n_extracted.size} regions")

    pop = pd.read_csv(PAPER / "global_results_combined.csv", low_memory=False)
    assert pop["glac_id"].is_unique, "global_results_combined has duplicate glac_id"
    print(f"[a3.2] analysis population: {len(pop):,} glaciers")

    matched = pd.read_csv(PAPER / "validation" / "hugonnet_matched.csv",
                          low_memory=False)
    assert matched["glac_id"].is_unique, "hugonnet_matched has duplicate glac_id"
    n_periods = matched["period"].nunique()
    print(f"[a3.2] matched: {len(matched):,} rows, {n_periods} distinct period(s), "
          f"{int(matched['dmdtda'].notna().sum()):,} with finite dmdtda")

    # manuscript's own fractional rate (Fig. 3B definition)
    for frame in (pop, matched):
        denom = frame["db_area_km2"].where(frame["db_area_km2"] > 0)
        frame["frac_rate_pct_yr"] = (
            frame["retreat_rate_km2_per_year"] / denom * 100.0
        )

    used = matched[np.isfinite(matched["dmdtda"])
                   & np.isfinite(matched["frac_rate_pct_yr"])].copy()
    print(f"[a3.2] usable area-mass pairs: {len(used):,}")

    # -- 2. size-gradient sample: the pooled 1-99% clip Fig. 3B applies ------
    sg = pop[np.isfinite(pop["frac_rate_pct_yr"])].copy()
    lo, hi = np.percentile(sg["frac_rate_pct_yr"], [1, 99])
    sg = sg[(sg["frac_rate_pct_yr"] >= lo) & (sg["frac_rate_pct_yr"] <= hi)].copy()
    print(f"[a3.2] size-gradient sample after the Fig. 3B 1-99% clip: {len(sg):,}")

    # -- 3. tau_R from the Dussaillant (2025) series ------------------------
    dus = pd.read_csv(
        PAPER / "glacier_mass_balance_dussaillant2025.csv",
        usecols=["rgi_id", "glacier_region", "year", "smb_m_we_yr", "area_km2"],
    )
    per_g = dus.groupby(["rgi_id", "glacier_region"], as_index=False).agg(
        smb_mean_m_we_yr=("smb_m_we_yr", "mean"),
        area_km2=("area_km2", "last"),
    )
    per_g["b_t"] = 2.0 * per_g["smb_mean_m_we_yr"]
    print(f"[a3.2] Dussaillant: {len(dus):,} rows -> {len(per_g):,} glaciers, "
          f"{per_g['glacier_region'].nunique()} regions")

    published_tau = pd.read_csv(PAPER / "response_time_per_region.csv")
    pub_tau = published_tau.set_index("region")

    # -- 4. per-region assembly ---------------------------------------------
    rows: list[dict] = []
    for region in ALL_REGIONS:
        r: dict = {"region": region}

        # ---- sample flow
        r["n_extracted_in_domain"] = int(n_extracted.get(region, 0))
        p = pop[pop["glacier_region"] == region]
        r["n_analysed"] = int(len(p))
        m = matched[matched["glacier_region"] == region]
        r["n_matched"] = int(len(m))
        u = used[used["glacier_region"] == region]
        r["n_used"] = int(len(u))
        r["match_rate"] = (r["n_used"] / r["n_analysed"]) if r["n_analysed"] else None

        # ---- valid years
        yrs = p["n_years_clean"].dropna().to_numpy()
        r["years_median"] = float(np.median(yrs)) if len(yrs) else None
        r["years_min"] = int(yrs.min()) if len(yrs) else None
        r["years_max"] = int(yrs.max()) if len(yrs) else None
        r["years_p05"] = float(np.percentile(yrs, 5)) if len(yrs) else None
        r["years_p95"] = float(np.percentile(yrs, 95)) if len(yrs) else None
        wm = p[p["n_years_clean"] >= 25]
        r["n_analysed_ge25"] = int(len(wm))
        r["frac_analysed_ge25"] = (len(wm) / len(p)) if len(p) else None
        u25 = u[u["n_years_clean"] >= 25]
        r["n_used_ge25"] = int(len(u25))
        r["match_rate_wellmeasured"] = (
            len(u25) / len(wm) if len(wm) else None
        )

        # ---- area-mass rho, spatially aware
        if r["n_used"] >= 5:
            res = cluster_bootstrap_rho(
                u["frac_rate_pct_yr"].to_numpy(float),
                u["dmdtda"].to_numpy(float),
                cell_key(u["lat"].to_numpy(float), u["lon"].to_numpy(float)),
                rng,
            )
            r["rho_area_mass"] = res["rho"]
            r["rho_ci95_spatial"] = res["ci95_spatial"]
            r["rho_ci95_iid"] = res["ci95_iid"]
            r["rho_n_cells"] = res["n_cells"]
            r["rho_median_per_cell"] = res["median_glaciers_per_cell"]
            r["rho_p"] = res["p_two_sided"]
            pr = stats.pearsonr(u["frac_rate_pct_yr"], u["dmdtda"])
            r["pearson_r2_area_mass"] = float(pr.statistic ** 2)
        else:
            for k in ("rho_area_mass", "rho_ci95_spatial", "rho_ci95_iid",
                      "rho_n_cells", "rho_median_per_cell", "rho_p",
                      "pearson_r2_area_mass"):
                r[k] = None

        # ---- rho on the >=25-valid-year subsample (the Methods' own filter)
        if len(u25) >= 5:
            res25 = cluster_bootstrap_rho(
                u25["frac_rate_pct_yr"].to_numpy(float),
                u25["dmdtda"].to_numpy(float),
                cell_key(u25["lat"].to_numpy(float), u25["lon"].to_numpy(float)),
                rng,
            )
            r["rho_area_mass_ge25"] = res25["rho"]
            r["rho_ge25_ci95_spatial"] = res25["ci95_spatial"]
        else:
            r["rho_area_mass_ge25"] = None
            r["rho_ge25_ci95_spatial"] = None

        # ---- fractional size gradient
        s = sg[sg["glacier_region"] == region]
        if len(s) >= 5:
            ressg = cluster_bootstrap_rho(
                s["db_area_km2"].to_numpy(float),
                s["frac_rate_pct_yr"].to_numpy(float),
                cell_key(s["lat"].to_numpy(float), s["lon"].to_numpy(float)),
                rng,
            )
            r["rho_size_gradient"] = ressg["rho"]
            r["rho_size_gradient_ci95_spatial"] = ressg["ci95_spatial"]
            r["rho_size_gradient_ci95_iid"] = ressg["ci95_iid"]
            r["rho_size_gradient_p"] = ressg["p_two_sided"]
            r["n_size_gradient"] = ressg["n"]
        else:
            for k in ("rho_size_gradient", "rho_size_gradient_ci95_spatial",
                      "rho_size_gradient_ci95_iid", "rho_size_gradient_p"):
                r[k] = None
            r["n_size_gradient"] = int(len(s))

        # ---- tau_R
        d = per_g[(per_g["glacier_region"] == region) & (per_g["b_t"] < 0)]
        if len(d) == 0:
            r["tau_R_median_yr"] = None
            r["tau_R_status"] = NA
            r["tau_R_note"] = (
                "no Dussaillant et al. (2025) mass-balance coverage; this "
                "region was never tested for the property main:236 denies to "
                "every region"
            )
            for k in ("tau_R_iqr_yr", "tau_R_ci95_yr", "tau_R_n_glaciers",
                      "tau_R_median_area_km2", "tau_R_frac_below_1km2",
                      "tau_R_exp_sweep_yr", "tau_R_rescaled_to_analysed_yr",
                      "w40_over_tau_R", "w10_over_tau_R"):
                r[k] = None
        else:
            area = d["area_km2"].to_numpy(float)
            bt = d["b_t"].to_numpy(float)
            tau = (1000.0 * BAHR_C * area ** BAHR_THICK_EXP) / (-bt)
            med = float(np.median(tau))
            r["tau_R_status"] = "available"
            r["tau_R_note"] = ""
            r["tau_R_median_yr"] = med
            r["tau_R_iqr_yr"] = float(np.percentile(tau, 75)
                                      - np.percentile(tau, 25))
            bmed = np.array([
                np.median(tau[rng.integers(0, len(tau), size=len(tau))])
                for _ in range(N_BOOT)
            ])
            r["tau_R_ci95_yr"] = [float(np.percentile(bmed, 2.5)),
                                  float(np.percentile(bmed, 97.5))]
            r["tau_R_n_glaciers"] = int(len(d))
            r["tau_R_median_area_km2"] = float(np.median(area))
            r["tau_R_frac_below_1km2"] = float(np.mean(area < 1.0))
            sweep = []
            for e in BAHR_EXP_SWEEP:
                t = (1000.0 * BAHR_C * area ** e) / (-bt)
                sweep.append(float(np.median(t)))
            r["tau_R_exp_sweep_yr"] = sweep
            # rescale the thickness term to the areas of the glaciers the
            # paper actually analyses in this region (all >= 1 km2)
            if len(p):
                a_pop = float(np.median(p["db_area_km2"]))
                r["tau_R_rescaled_to_analysed_yr"] = float(
                    med * (a_pop / np.median(area)) ** BAHR_THICK_EXP
                )
                r["tau_R_analysed_median_area_km2"] = a_pop
            else:
                r["tau_R_rescaled_to_analysed_yr"] = None
                r["tau_R_analysed_median_area_km2"] = None
            r["w40_over_tau_R"] = 40.0 / med
            r["w10_over_tau_R"] = 10.0 / med
            # cross-check against the published table
            if region in pub_tau.index:
                r["tau_R_published_yr"] = float(
                    pub_tau.loc[region, "tau_R_years_johannesson"]
                )
                r["tau_R_reproduces_published"] = bool(
                    abs(med - r["tau_R_published_yr"]) < 1e-6
                )
            else:
                r["tau_R_published_yr"] = None
                r["tau_R_reproduces_published"] = None

        rows.append(r)

    # -- 5. GATES and CONFIDENCE --------------------------------------------
    for r in rows:
        g1 = r["n_used"] >= 50
        g2 = bool(r["match_rate"] is not None and r["match_rate"] >= 0.50)
        g3 = bool(r["years_median"] is not None and r["years_median"] >= 25)
        ci = r["rho_ci95_spatial"]
        g4 = bool(ci is not None and (ci[0] > 0 or ci[1] < 0))
        ci25 = r["rho_ge25_ci95_spatial"]
        g5 = bool(
            r["n_used_ge25"] >= 50
            and ci25 is not None
            and (ci25[0] > 0 or ci25[1] < 0)
            and r["rho_area_mass"] is not None
            and r["rho_area_mass_ge25"] is not None
            and np.sign(r["rho_area_mass"]) == np.sign(r["rho_area_mass_ge25"])
        )
        gates = {"G1_sample": g1, "G2_coverage": g2, "G3_record": g3,
                 "G4_sign": g4, "G5_sensitivity": g5}
        n_pass = int(sum(gates.values()))
        if not g1:
            conf = "none"
        elif n_pass == 5:
            conf = "high"
        elif n_pass >= 3:
            conf = "moderate"
        else:
            conf = "low"
        r["gates"] = gates
        r["gates_passed"] = n_pass
        r["confidence"] = conf

        fails = [k for k, v in gates.items() if not v]
        if conf == "none":
            r["justification"] = (
                f"{r['n_used']} glaciers with a specific mass balance "
                f"({r['n_matched']} matched of {r['n_analysed']} analysed): "
                "below the manuscript's own 50-pair inclusion rule, so no "
                "regional area-mass claim is evaluable here at all."
            )
        else:
            bits = [f"{n_pass}/5 gates"]
            if fails:
                bits.append("fails " + ", ".join(
                    f.split("_")[0] for f in fails))
            detail = []
            if not g2:
                detail.append(
                    f"only {100 * r['match_rate']:.1f}% of the region's "
                    "glaciers carry mass data")
            if not g3:
                detail.append(
                    f"median record {r['years_median']:.0f} yr, below the 25 "
                    "the Methods state")
            if not g4:
                detail.append("spatial 95% interval on rho includes zero")
            if not g5:
                detail.append(
                    "the claim does not survive restriction to >= 25-year "
                    "records")
            r["justification"] = "; ".join(
                [" (".join([bits[0], ", ".join(bits[1:])]) + ")"
                 if len(bits) > 1 else bits[0]] + detail)

    # -- 6. contradictions ---------------------------------------------------
    contradictions: list[str] = []

    # (a) main:179-182 -- sign and range of per-region rho
    have = [r for r in rows if r["n_used"] >= 50]
    pos = [r for r in have if r["rho_area_mass"] > 0]
    rmin = min(r["rho_area_mass"] for r in have)
    rmax = max(r["rho_area_mass"] for r in have)
    acn = next(r for r in rows if r["region"] == "Arctic Canada North")
    contradictions.append(
        f"main:179-182 says the area-mass correlation is 'positive in 12 of 13 "
        f"matched regions (rho = +0.09 to +0.39; the exception is Arctic Canada "
        f"North at -0.06)'. Under the manuscript's own primary fractional "
        f"metric the table gives {len(pos)} of {len(have)} regions positive, "
        f"spanning {rmin:+.3f} to {rmax:+.3f}, with Arctic Canada North at "
        f"{acn['rho_area_mass']:+.3f} -- not negative. Both the count and the "
        f"quoted range are wrong, and the named exception is not an exception."
    )

    # (b) main:384-386 -- the >=25 valid-year filter
    below = [r for r in rows if r["years_median"] is not None
             and r["years_median"] < 25]
    nz = next(r for r in rows if r["region"] == "New Zealand")
    contradictions.append(
        f"main:384-386 states a coverage filter retaining 'glaciers with >= 25 "
        f"valid years'. The minimum n_years_clean in the shipped table is 10. "
        f"{len(below)} of 15 regions have a MEDIAN record shorter than the "
        f"stated 25 yr ("
        + ", ".join(f"{r['region']} {r['years_median']:.0f}" for r in below)
        + f"), and New Zealand's LONGEST record is {nz['years_max']} yr, so the "
        f"stated filter would delete the region entirely."
    )

    # (c) size gradient
    sg_pos = [r for r in rows if r["rho_size_gradient"] is not None
              and r["rho_size_gradient_ci95_spatial"] is not None
              and r["rho_size_gradient_ci95_spatial"][0] > 0]
    sg_neg = [r for r in rows if r["rho_size_gradient"] is not None
              and r["rho_size_gradient_ci95_spatial"] is not None
              and r["rho_size_gradient_ci95_spatial"][1] < 0]
    contradictions.append(
        f"main:212-216 claims fractional area loss steepens monotonically with "
        f"glacier size. Within regions the gradient reverses: it is "
        f"significantly POSITIVE (larger glaciers lose fractionally LESS) in "
        f"{len(sg_pos)} regions ("
        + ", ".join(f"{r['region']} {r['rho_size_gradient']:+.3f}"
                    for r in sg_pos)
        + f") and significantly negative in only {len(sg_neg)}, on spatial "
        f"cluster intervals."
    )

    # (d) tau_R coverage and the Caucasus
    no_tau = [r["region"] for r in rows if r["tau_R_status"] == NA]
    cauc = next(r for r in rows if r["region"] == "Caucasus and Middle East")
    contradictions.append(
        f"main:236 ('No region passes a response-time admissibility test at 40 "
        f"years') and main:242-246 ('regional median response times run from 32 "
        f"to 139 years') are stated over 11 of the 15 regions. "
        + ", ".join(no_tau)
        + " have no Dussaillant (2025) coverage and were never tested. And the "
        f"Caucasus tau_R = {cauc['tau_R_median_yr']:.2f} yr gives "
        f"40/tau_R = {cauc['w40_over_tau_R']:.3f} >= 1, so on the manuscript's "
        f"own table one region DOES pass at 40 years."
    )

    # (e) the undocumented matched-sample selection
    worst = sorted([r for r in rows if r["n_analysed"] >= 100],
                   key=lambda r: r["match_rate"])[:5]
    best = sorted([r for r in rows if r["n_analysed"] >= 100],
                  key=lambda r: -r["match_rate"])[:3]
    contradictions.append(
        "The 48,285 -> 24,941 step is nowhere described in the manuscript and "
        "is strongly region-dependent: "
        + ", ".join(f"{r['region']} {100 * r['match_rate']:.1f}%" for r in worst)
        + " against "
        + ", ".join(f"{r['region']} {100 * r['match_rate']:.1f}%" for r in best)
        + ". main:156-157 calls the 24,941 'matched glaciers with finite "
        "size-normalised area trends', but the area trend is finite for all "
        "25,513 matched glaciers -- the mass side is the sole binding "
        "constraint."
    )

    # (f) two orders of magnitude
    r2s = [r["pearson_r2_area_mass"] for r in have]
    contradictions.append(
        f"main:52 says regional 'explanatory power spans two orders of "
        f"magnitude between regions'. Across the {len(have)} evaluable regions "
        f"the linear R^2 spans {min(r2s):.4f} to {max(r2s):.4f}, a factor of "
        f"{max(r2s) / min(r2s):.0f} -- "
        + ("consistent with " if max(r2s) / min(r2s) >= 100
           else "short of ")
        + "two orders of magnitude."
    )

    # (g) Svalbard / Caucasus disappearance
    contradictions.append(
        "Two regions of the 15 disappear from every regional mass analysis "
        "without the manuscript saying so: Caucasus and Middle East (0 of 428 "
        "matched) and Svalbard (12 of 1,269 matched, 8 usable). The paper "
        "reports '13 matched regions' and never names the two that are missing "
        "or why."
    )

    # -- 7. cross-checks against the A1/A2 inputs ---------------------------
    xchecks: list[dict] = []
    a1_2b = json.loads((OUT_DIR / "a1_2b_size_gradient.json").read_text())
    for r in rows:
        prev = a1_2b["per_region"].get(r["region"], {}).get("spearman", {})
        if prev.get("rho") is None or r["rho_size_gradient"] is None:
            continue
        xchecks.append({
            "quantity": f"size-gradient rho, {r['region']}",
            "a1_2b": prev["rho"],
            "a3_2": r["rho_size_gradient"],
            "abs_diff": abs(prev["rho"] - r["rho_size_gradient"]),
            "n_a1_2b": prev["n"],
            "n_a3_2": r["n_size_gradient"],
            "agrees": abs(prev["rho"] - r["rho_size_gradient"]) < 1e-9,
        })
    for r in rows:
        if r["tau_R_published_yr" if r["tau_R_status"] == "available" else "region"] is None:
            continue
        if r["tau_R_status"] != "available":
            continue
        xchecks.append({
            "quantity": f"tau_R, {r['region']}",
            "published": r["tau_R_published_yr"],
            "a3_2": r["tau_R_median_yr"],
            "agrees": r["tau_R_reproduces_published"],
        })
    n_disagree = sum(1 for c in xchecks if not c["agrees"])
    print(f"[a3.2] cross-checks: {len(xchecks)} compared, {n_disagree} disagree")

    # -- 8. print ------------------------------------------------------------
    print("\n[a3.2] PER-REGION EVIDENCE TABLE")
    hdr = (f"{'region':<26s} {'extr':>6s} {'anal':>6s} {'matc':>6s} {'used':>6s} "
           f"{'rate':>6s} {'wm':>6s} {'yrs':>4s} {'rho':>7s} {'spatial 95%':>17s} "
           f"{'tauR':>7s} {'sizegrad':>9s} {'conf':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        ci = r["rho_ci95_spatial"]
        cis = f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else NA
        print(
            f"{r['region']:<26s} {r['n_extracted_in_domain']:>6d} "
            f"{r['n_analysed']:>6d} {r['n_matched']:>6d} {r['n_used']:>6d} "
            f"{100 * r['match_rate']:>5.1f}% "
            + (f"{100 * r['match_rate_wellmeasured']:>5.1f}% "
               if r["match_rate_wellmeasured"] is not None else f"{'n/a':>6s} ")
            + f"{r['years_median']:>4.0f} "
            + (f"{r['rho_area_mass']:>+7.3f} " if r["rho_area_mass"] is not None
               else f"{'--':>7s} ")
            + f"{cis:>17s} "
            + (f"{r['tau_R_median_yr']:>7.1f} " if r["tau_R_median_yr"]
               else f"{'--':>7s} ")
            + (f"{r['rho_size_gradient']:>+9.3f} "
               if r["rho_size_gradient"] is not None else f"{'--':>9s} ")
            + f"{r['confidence']:>9s}"
        )

    print("\n[a3.2] confidence tally: " + ", ".join(
        f"{lvl} {sum(1 for r in rows if r['confidence'] == lvl)}"
        for lvl in ("high", "moderate", "low", "none")))
    print("\n[a3.2] CONTRADICTIONS FOUND:")
    for i, c in enumerate(contradictions, 1):
        print(f"  ({i}) {c}\n")

    # -- 9. write ------------------------------------------------------------
    payload = {
        "provenance": {
            "script": "scripts/stage_a/a3_2_evidence_table.py",
            "git_sha": sha,
            "seed": SEED,
            "n_bootstrap": N_BOOT,
            "spatial_cluster_cell_deg": CELL_DEG,
            "inputs": [
                "glacier_outputs/paper/canonical_glacier_index.csv",
                "glacier_outputs/paper/global_results_combined.csv",
                "glacier_outputs/paper/validation/hugonnet_matched.csv",
                "glacier_outputs/paper/glacier_mass_balance_dussaillant2025.csv",
                "glacier_outputs/paper/response_time_per_region.csv",
                "glacier_outputs/stage_a/a1_2b_size_gradient.json",
            ],
            "definitions": {
                "fractional_area_change_rate_pct_yr":
                    "retreat_rate_km2_per_year / db_area_km2 * 100 "
                    "(make_fig3_drivers.py:161-162)",
                "bahr_mean_thickness_m":
                    f"1000 * {BAHR_C} * area_km2 ** {BAHR_THICK_EXP}",
                "tau_R": "median over the region of H_bar / |b_t| with "
                         "b_t = 2 * mean SMB (wp20's own construction)",
            },
        },
        "criteria": {
            "claim_graded": "In this region, the fractional satellite area "
                            "change rate ranks glaciers by specific mass "
                            "balance (main:179-186).",
            "G1_sample": "n_used >= 50 glaciers with finite specific mass "
                         "balance (the manuscript's own per-region inclusion "
                         "rule, Fig. 2 caption main:517).",
            "G2_coverage": "Hugonnet match rate (n_used / n_analysed) >= 0.50.",
            "G3_record": "median n_years_clean >= 25, the record length the "
                         "Methods claim was enforced (main:384-386).",
            "G4_sign": "the 95% spatial cluster-bootstrap interval on the "
                       "regional area-mass Spearman rho excludes zero.",
            "G5_sensitivity": "on the >= 25-valid-year subsample the region "
                              "still has n >= 50, the same sign of rho, and a "
                              "spatial 95% interval excluding zero.",
            "confidence_rule": "none if G1 fails; high if 5/5; moderate if "
                               "3 or 4 of 5; low if <= 2 of 5.",
        },
        "regions": rows,
        "contradictions": contradictions,
        "cross_checks_against_prior_stage_a_items": xchecks,
        "n_cross_checks_disagreeing": n_disagree,
        "confidence_tally": {
            lvl: sum(1 for r in rows if r["confidence"] == lvl)
            for lvl in ("high", "moderate", "low", "none")
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[a3.2] wrote {OUT_JSON}")

    flat = []
    for r in rows:
        ci = r["rho_ci95_spatial"]
        ci_sg = r["rho_size_gradient_ci95_spatial"]
        flat.append({
            "region": r["region"],
            "n_extracted_in_domain": r["n_extracted_in_domain"],
            "n_analysed": r["n_analysed"],
            "n_matched": r["n_matched"],
            "n_used": r["n_used"],
            "match_rate_pct": None if r["match_rate"] is None
                              else round(100 * r["match_rate"], 2),
            "match_rate_wellmeasured_pct":
                None if r["match_rate_wellmeasured"] is None
                else round(100 * r["match_rate_wellmeasured"], 2),
            "years_median": r["years_median"],
            "years_min": r["years_min"],
            "years_max": r["years_max"],
            "frac_ge25_years_pct": None if r["frac_analysed_ge25"] is None
                                   else round(100 * r["frac_analysed_ge25"], 2),
            "rho_area_mass": r["rho_area_mass"],
            "rho_ci95_spatial_lo": ci[0] if ci else None,
            "rho_ci95_spatial_hi": ci[1] if ci else None,
            "rho_ci95_iid_lo": r["rho_ci95_iid"][0] if r["rho_ci95_iid"] else None,
            "rho_ci95_iid_hi": r["rho_ci95_iid"][1] if r["rho_ci95_iid"] else None,
            "linear_r2_area_mass": r["pearson_r2_area_mass"],
            "rho_area_mass_ge25": r["rho_area_mass_ge25"],
            "tau_R_median_yr": r["tau_R_median_yr"],
            "tau_R_status": r["tau_R_status"],
            "tau_R_ci95_lo": r["tau_R_ci95_yr"][0] if r["tau_R_ci95_yr"] else None,
            "tau_R_ci95_hi": r["tau_R_ci95_yr"][1] if r["tau_R_ci95_yr"] else None,
            "tau_R_exp_sweep_lo": (r["tau_R_exp_sweep_yr"][0]
                                   if r["tau_R_exp_sweep_yr"] else None),
            "tau_R_exp_sweep_hi": (r["tau_R_exp_sweep_yr"][2]
                                   if r["tau_R_exp_sweep_yr"] else None),
            "tau_R_rescaled_to_analysed_yr": r["tau_R_rescaled_to_analysed_yr"],
            "rho_size_gradient": r["rho_size_gradient"],
            "rho_size_gradient_ci95_lo": ci_sg[0] if ci_sg else None,
            "rho_size_gradient_ci95_hi": ci_sg[1] if ci_sg else None,
            "G1_sample": r["gates"]["G1_sample"],
            "G2_coverage": r["gates"]["G2_coverage"],
            "G3_record": r["gates"]["G3_record"],
            "G4_sign": r["gates"]["G4_sign"],
            "G5_sensitivity": r["gates"]["G5_sensitivity"],
            "gates_passed": r["gates_passed"],
            "confidence": r["confidence"],
            "justification": r["justification"],
        })
    pd.DataFrame(flat).to_csv(OUT_CSV, index=False)
    print(f"[a3.2] wrote {OUT_CSV}")

    write_markdown(rows, contradictions, sha, xchecks, n_disagree)
    print(f"[a3.2] wrote {OUT_MD}")


def fmt(v, spec="+.3f", na=NA):
    return na if v is None else format(v, spec)


def fmt_ci(ci, spec="+.3f", na=NA):
    return na if ci is None else f"[{format(ci[0], spec)}, {format(ci[1], spec)}]"


def write_markdown(rows, contradictions, sha, xchecks, n_disagree) -> None:
    L: list[str] = []
    A = L.append
    A("# Per-region evidence and confidence")
    A("")
    A(f"Generated by `scripts/stage_a/a3_2_evidence_table.py` at git sha `{sha}`.")
    A("Machine-readable copies: `glacier_outputs/stage_a/a3_2_evidence_table.json`,")
    A("`glacier_outputs/stage_a/a3_2_evidence_table.csv`.")
    A("")
    A("Reviewer #1 asked for \"a transparent region-by-region assessment of the")
    A("evidence\" and for the authors \"to acknowledge that confidence in these")
    A("benchmarks varies substantially among regions\". This is that table. All")
    A("**fifteen** regions of the analysis population appear, including the four")
    A("that drop out of the response-time analysis and the two that drop out of")
    A("every regional mass analysis. Where a region has no data for a column the")
    A("cell reads NOT AVAILABLE rather than being omitted; the silent omission of")
    A("those regions from the manuscript's regional statements is one of the")
    A("findings this table exists to surface.")
    A("")
    A("---")
    A("")
    A("## 1. The confidence criteria, stated before they are applied")
    A("")
    A("The graded claim, per region, is the manuscript's own regional claim at")
    A("main:179--186: *the fractional satellite area change rate ranks glaciers by")
    A("specific mass balance in this region*. Five gates are evaluated")
    A("mechanically. A reader who disagrees with the grade should be able to")
    A("point at the gate they reject rather than at our judgement.")
    A("")
    A("| Gate | Test | Where the threshold comes from |")
    A("| --- | --- | --- |")
    A("| **G1 sample** | `n_used >= 50` glaciers with a finite specific mass "
      "balance | The manuscript's own per-region inclusion rule (Fig. 2 caption, "
      "main:517, \"Regions with $\\geq$50 pairs\") |")
    A("| **G2 coverage** | Hugonnet match rate `n_used / n_analysed >= 0.50` | "
      "Our choice: a majority of the region's glaciers must carry mass evidence "
      "for the matched subset to describe the region rather than a corner of it |")
    A("| **G3 record** | median `n_years_clean >= 25` | The record length the "
      "Methods state was enforced (main:384--386). The filter that ran used 10 |")
    A("| **G4 sign** | the 95% **spatial** cluster-bootstrap interval on the "
      "regional area--mass Spearman $\\rho$ excludes zero | Glaciers a few km "
      "apart are not independent observations; the interval resamples "
      "1-degree cells, not glaciers |")
    A("| **G5 sensitivity** | on the $\\geq$25-valid-year subsample the region "
      "still has `n >= 50`, the same sign of $\\rho$, and a spatial 95% interval "
      "excluding zero | Whether the regional claim survives the filter the "
      "Methods describe |")
    A("")
    A("**Confidence rule, applied without discretion:**")
    A("")
    A("- **none** --- G1 fails. No evaluable regional mass evidence exists.")
    A("- **high** --- all five gates pass.")
    A("- **moderate** --- three or four of five pass.")
    A("- **low** --- two or fewer pass (G1 passing).")
    A("")
    tally = {lvl: sum(1 for r in rows if r["confidence"] == lvl)
             for lvl in ("high", "moderate", "low", "none")}
    A(f"Outcome: **high {tally['high']}, moderate {tally['moderate']}, "
      f"low {tally['low']}, none {tally['none']}** of 15 regions.")
    A("")
    A("---")
    A("")
    A("## 2. Sample flow and observational coverage")
    A("")
    A("`extracted` = in-domain glaciers in `canonical_glacier_index.csv`. "
      "`analysed` = `global_results_combined.csv`, the population the abstract "
      "describes. `matched` = rows in `validation/hugonnet_matched.csv`. "
      "`used` = of those, the ones with a finite specific mass balance --- the "
      "glaciers behind the headline $n = 24{,}941$.")
    A("")
    A("| Region | extracted | analysed | matched | used | match rate | match rate, "
      "well-measured ($\\geq$25 yr) | valid years median | valid years range | "
      "% with $\\geq$25 yr |")
    A("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        wm = (NA if r["match_rate_wellmeasured"] is None
              else f"{100 * r['match_rate_wellmeasured']:.1f}%")
        A(f"| {r['region']} | {r['n_extracted_in_domain']:,} | "
          f"{r['n_analysed']:,} | {r['n_matched']:,} | {r['n_used']:,} | "
          f"{100 * r['match_rate']:.1f}% | {wm} | "
          f"{r['years_median']:.0f} | {r['years_min']}--{r['years_max']} | "
          f"{100 * r['frac_analysed_ge25']:.1f}% |")
    tot_e = sum(r["n_extracted_in_domain"] for r in rows)
    tot_a = sum(r["n_analysed"] for r in rows)
    tot_m = sum(r["n_matched"] for r in rows)
    tot_u = sum(r["n_used"] for r in rows)
    A(f"| **All 15** | **{tot_e:,}** | **{tot_a:,}** | **{tot_m:,}** | "
      f"**{tot_u:,}** | **{100 * tot_u / tot_a:.1f}%** | | | | |")
    A("")
    A("Two things a referee should read off this block directly. First, the")
    A("48,285 $\\to$ 24,941 selection is the largest undocumented step in the")
    A("paper and it is nowhere near random across regions. Second, the")
    A("\"valid years\" columns are the honest form of the Methods misstatement:")
    A("main:384--386 says the coverage filter retained glaciers with")
    A("$\\geq$25 valid years, but `refit_with_coverage_filter.py` used 10, and")
    A("the shipped table's minimum is exactly 10. Three regions have a median")
    A("record below the stated 25 years, and New Zealand's longest record is 23")
    A("years --- the stated filter would have deleted the region outright.")
    A("")
    A("---")
    A("")
    A("## 3. The regional evidence itself")
    A("")
    A("$\\rho$ is Spearman's rank correlation between the fractional area change")
    A("rate (%/yr, GLIMS denominator --- the manuscript's own Fig. 3B definition)")
    A("and the Hugonnet 2000--2020 specific mass balance. Two intervals are")
    A("given: the **spatial** one resamples 1-degree lat/lon cells with")
    A("replacement (the honest interval when neighbouring glaciers share weather,")
    A("terrain and geodetic error), the **iid** one resamples glaciers (what a")
    A("naive bootstrap gives). The gap between them is the price of spatial")
    A("dependence and it is large.")
    A("")
    A("| Region | $n$ used | 1-deg cells | $\\rho$ | spatial 95% CI | iid 95% CI | "
      "linear $R^2$ | $\\rho$ on $\\geq$25-yr subsample |")
    A("| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |")
    for r in rows:
        A(f"| {r['region']} | {r['n_used']:,} | "
          f"{r['rho_n_cells'] if r['rho_n_cells'] else NA} | "
          f"{fmt(r['rho_area_mass'])} | {fmt_ci(r['rho_ci95_spatial'])} | "
          f"{fmt_ci(r['rho_ci95_iid'])} | "
          f"{fmt(r['pearson_r2_area_mass'], '.4f')} | "
          f"{fmt(r['rho_area_mass_ge25'])} |")
    A("")
    A("---")
    A("")
    A("## 4. Response time $\\tau_R$ and its scaling uncertainty")
    A("")
    A("$\\tau_R$ = median over the region of $\\bar{H}/|b_t|$, with")
    A("$\\bar{H} = 1000 \\times 0.034 \\times A^{0.375}$ m (Bahr 1997 volume--area")
    A("scaling) and $b_t = 2\\times$ the glacier-mean SMB --- wp20's own")
    A("construction, reproduced here from the Dussaillant et al. (2025) series.")
    A("Four columns price the uncertainty:")
    A("")
    A("- **bootstrap 95% CI** on the regional median (resampling glaciers).")
    A("- **exponent sweep**: the median $\\tau_R$ when the thickness exponent is")
    A("  moved to 0.300 and 0.450. This is a sweep *we chose* to price the")
    A("  volume--area step; no uncertainty on the Bahr exponent is stated")
    A("  anywhere in this repository, and we have not invented one.")
    A("- **rescaled to the analysed population**: $\\tau_R$ recomputed with the")
    A("  thickness term evaluated at the median area of the glaciers the paper")
    A("  actually analyses in that region (all $\\geq$1 km$^2$) instead of the")
    A("  median area of the Dussaillant glaciers behind the published number.")
    A("  Where these two columns diverge, the published $\\tau_R$ is not a")
    A("  response time for the population under study.")
    A("- $40/\\tau_R$: the admissibility ratio at the full record length.")
    A("")
    A("| Region | $\\tau_R$ (yr) | bootstrap 95% CI | IQR | exponent sweep "
      "0.30--0.45 | $n$ glaciers | their median area (km$^2$) | % below "
      "1 km$^2$ | analysed median area (km$^2$) | $\\tau_R$ rescaled | "
      "$40/\\tau_R$ |")
    A("| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        if r["tau_R_status"] != "available":
            A(f"| {r['region']} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | "
              f"{NA} | {NA} | {NA} | {NA} |")
            continue
        sw = r["tau_R_exp_sweep_yr"]
        A(f"| {r['region']} | {r['tau_R_median_yr']:.1f} | "
          f"{fmt_ci(r['tau_R_ci95_yr'], '.1f')} | {r['tau_R_iqr_yr']:.1f} | "
          f"{sw[0]:.1f}--{sw[2]:.1f} | {r['tau_R_n_glaciers']:,} | "
          f"{r['tau_R_median_area_km2']:.3f} | "
          f"{100 * r['tau_R_frac_below_1km2']:.0f}% | "
          f"{r['tau_R_analysed_median_area_km2']:.3f} | "
          f"{r['tau_R_rescaled_to_analysed_yr']:.1f} | "
          f"{r['w40_over_tau_R']:.2f} |")
    A("")
    na_tau = [r["region"] for r in rows if r["tau_R_status"] != "available"]
    A("**" + ", ".join(na_tau) + "** have no Dussaillant (2025) mass-balance")
    A("coverage. They carry no response time at all, and were never tested for")
    A("the property main:236 denies to every region.")
    A("")
    A("---")
    A("")
    A("## 5. The fractional size gradient, region by region")
    A("")
    A("main:212--216 reports a single pooled gradient: fractional area loss")
    A("steepening monotonically with glacier size, $-0.25$ to $-0.5$ %/yr. That")
    A("pooled statement is arithmetically correct. Within regions it does not")
    A("survive: the sign reverses in several regions, and in three of them the")
    A("reversal is significant on a spatial interval --- larger glaciers lose")
    A("fractionally **less**.")
    A("")
    A("| Region | $n$ | $\\rho$(area, fractional rate) | spatial 95% CI | "
      "iid 95% CI | sign vs pooled claim |")
    A("| --- | ---: | ---: | --- | --- | --- |")
    for r in rows:
        ci = r["rho_size_gradient_ci95_spatial"]
        if r["rho_size_gradient"] is None:
            verdict = NA
        elif ci is None:
            verdict = "undetermined"
        elif ci[0] > 0:
            verdict = "**CONTRADICTS** (significantly positive)"
        elif ci[1] < 0:
            verdict = "consistent (significantly negative)"
        else:
            verdict = "indistinguishable from zero"
        A(f"| {r['region']} | {r['n_size_gradient']:,} | "
          f"{fmt(r['rho_size_gradient'])} | {fmt_ci(ci)} | "
          f"{fmt_ci(r['rho_size_gradient_ci95_iid'])} | {verdict} |")
    A("")
    A("---")
    A("")
    A("## 6. Confidence, per region, with the gate vector")
    A("")
    A("| Region | G1 sample | G2 coverage | G3 record | G4 sign | G5 sensitivity | "
      "passed | **confidence** | justification |")
    A("| --- | :-: | :-: | :-: | :-: | :-: | ---: | --- | --- |")
    for r in rows:
        g = r["gates"]
        tick = {True: "yes", False: "no"}
        A(f"| {r['region']} | {tick[g['G1_sample']]} | {tick[g['G2_coverage']]} | "
          f"{tick[g['G3_record']]} | {tick[g['G4_sign']]} | "
          f"{tick[g['G5_sensitivity']]} | {r['gates_passed']}/5 | "
          f"**{r['confidence']}** | {r['justification']} |")
    A("")
    A("---")
    A("")
    A("## 7. Where this table contradicts the manuscript")
    A("")
    for i, c in enumerate(contradictions, 1):
        A(f"{i}. {c}")
        A("")
    A("---")
    A("")
    A("## 8. Cross-checks against the earlier audit items")
    A("")
    A(f"{len(xchecks)} quantities in this table were recomputed independently "
      f"of the Stage A items that first reported them; **{n_disagree} disagree**.")
    A("The per-region size-gradient $\\rho$ is checked against A1.2b and the")
    A("$\\tau_R$ medians against the published `response_time_per_region.csv`.")
    A("")
    for c in xchecks:
        if not c["agrees"]:
            A(f"- DISAGREEMENT: {c['quantity']}: {c}")
    if n_disagree == 0:
        A("No disagreements.")
    A("")
    OUT_MD.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
