#!/usr/bin/env python3
"""Stage A / T4 — claims the paper makes about its own robustness.

Seven assertions in `paper/main_sciadv.tex` and `paper/SI_sciadv.tex` describe
a robustness check.  For each we establish one of three states:

    RAN AND ARCHIVED         producer script + output file both exist
    RAN BUT NO OUTPUT ARCHIVED  producer exists, no archived product
    NOT RUN                  no producer, no output; the sentence is an assertion

Read-only with respect to the manuscript.  Writes exactly one file,
``glacier_outputs/stage_a/t4_asserted_not_computed.json``.

Items
-----
1  SI:143-145  "leaves every sign and every load-bearing significance intact",
   pointing at dedup_audit.csv.  Count flips / alpha crossings / effect-floor
   crossings.  Locate the main:200 exemplar in that file.
2  SI S12      blind-fraction threshold sweep ("at any threshold pair we
   examined").  Look for the archive; if absent, run the sweep here.
3  SI S8       ARFIMA / threshold-AR surrogate families (wp17).
4  SI S13      the "consensus-thickness product"; what thickness actually
   entered the response times.
5  main:435-436  Harrison (2001) "accurate to ~20%".  Was any 20% bound
   computed?
6  wp24_surrogate_aggregate_type1.json — in the repo, unmentioned by the
   paper.  What does it actually show, and does it bear on main:255-265?
7  main:419-421  "both regions" while naming three; which regions the
   ERA5-Land extraction actually lacks.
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

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs" / "paper"
OUT = ROOT / "glacier_outputs" / "stage_a" / "t4_asserted_not_computed.json"

MAIN_TEX = ROOT / "paper" / "main_sciadv.tex"
SI_TEX = ROOT / "paper" / "SI_sciadv.tex"
BIB = ROOT / "paper" / "references_sciadv.bib"

ALPHA_PROD = 0.05
MB_PROD = 0.25

# Definitions fixed by the audit.
BAHR_C = 0.034
BAHR_GAMMA = 1.375


def git_sha() -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def md5(path: Path) -> str:
    return subprocess.run(
        ["md5sum", str(path)], capture_output=True, text=True, check=True
    ).stdout.split()[0]


def rule(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# Item 1 — SI:143-145 versus dedup_audit.csv
# ---------------------------------------------------------------------------
def item1() -> dict:
    rule("ITEM 1  SI:143-145  'leaves every sign and every load-bearing "
         "significance intact'")

    audit = pd.read_csv(PAPER / "dedup_audit.csv")
    n_rows = len(audit)
    n_flip = int(audit["flips_sign"].sum())
    n_sig = int(audit["crosses_significance"].sum())
    n_floor = int(audit["crosses_effect_floor"].sum())
    n_conseq = int(audit["consequential"].sum())

    print(f"dedup_audit.csv rows            : {n_rows:,}")
    print(f"  SI:537 states                 : 2,792")
    print(f"  flips_sign                    : {n_flip}")
    print(f"  crosses_significance          : {n_sig}")
    print(f"  crosses_effect_floor          : {n_floor}")
    print(f"  consequential                 : {n_conseq}")

    # --- the main:200 exemplar -------------------------------------------
    # main:196-200 : "the change in rolling lag-1 autocorrelation of detrended
    # area correlates with mass balance at only rho = +0.055 globally, and its
    # per-region values reverse sign: significantly negative in Greenland
    # Periphery (rho = -0.13), positive in South Asia East (+0.30) and South
    # Asia West (+0.19)".  The exemplar carried on line 200 is South Asia East
    # +0.30; the producing statistic is
    # wp8_hugonnet_walltowall.json : per_region.South Asia East.rho_delta_ar1.
    key = "per_region.South Asia East.rho_delta_ar1"
    row = audit[(audit["table"] == "wp8_hugonnet_walltowall.json")
                & (audit["statistic"] == key)]
    exemplar = row.iloc[0].to_dict() if len(row) else {}

    def grab(stat: str) -> dict:
        r = audit[(audit["table"] == "wp8_hugonnet_walltowall.json")
                  & (audit["statistic"] == stat)]
        return r.iloc[0].to_dict() if len(r) else {}

    sae_ci_lo = grab("per_region.South Asia East.ci_lo")
    sae_ci_hi = grab("per_region.South Asia East.ci_hi")
    sae_p = grab("per_region.South Asia East.p_delta_ar1")

    print(f"\nmain:200 exemplar  ->  {key}")
    if exemplar:
        print(f"  old = {exemplar['old']:+.4f}   new = {exemplar['new']:+.4f}")
        print(f"  flips_sign = {exemplar['flips_sign']}   "
              f"crosses_significance = {exemplar['crosses_significance']}   "
              f"crosses_effect_floor = {exemplar['crosses_effect_floor']}")
        print(f"  95% CI  old [{sae_ci_lo['old']:+.4f}, {sae_ci_hi['old']:+.4f}]"
              f"  ->  new [{sae_ci_lo['new']:+.4f}, {sae_ci_hi['new']:+.4f}]")
        print(f"  p       old {sae_p['old']:.4g}  ->  new {sae_p['new']:.4g}")

    ci_excl_zero_old = sae_ci_lo["old"] * sae_ci_hi["old"] > 0
    ci_excl_zero_new = sae_ci_lo["new"] * sae_ci_hi["new"] > 0

    # --- the whole family main:198 calls "reverse sign" -------------------
    fam = audit[(audit["table"] == "wp8_hugonnet_walltowall.json")
                & audit["statistic"].str.match(r"per_region\..*\.rho_delta_ar1$")]
    fam_flips = fam[fam["flips_sign"]]
    print(f"\nper-region rho(delta_ar1, mass balance): {len(fam)} regions in the "
          f"audit, {len(fam_flips)} flipped sign under the dedup:")
    for _, r in fam_flips.iterrows():
        reg = r["statistic"].split(".")[1]
        print(f"    {reg:<26s} {r['old']:+.4f}  ->  {r['new']:+.4f}")

    # --- every number main:197-200 quotes, before and after the dedup -----
    quoted = {
        "global rho (+0.055)": "rho_delta_ar1",
        "Greenland Periphery (-0.13)": "per_region.Greenland Periphery.rho_delta_ar1",
        "South Asia East (+0.30)": "per_region.South Asia East.rho_delta_ar1",
        "South Asia West (+0.19)": "per_region.South Asia West.rho_delta_ar1",
    }
    quoted_rows = {}
    print("\nevery value main:197-200 quotes, pre- and post-dedup:")
    for label, stat in quoted.items():
        r = grab(stat)
        quoted_rows[label] = {"statistic": stat, "old": float(r["old"]),
                              "new": float(r["new"]),
                              "flips_sign": bool(r["flips_sign"])}
        print(f"    {label:<30s} {r['old']:+.4f}  ->  {r['new']:+.4f}   "
              f"flips_sign={bool(r['flips_sign'])}   (the manuscript quotes the "
              f"post-dedup value)")

    # --- do any alpha crossings sit on a manuscript-quoted number? --------
    main_txt = MAIN_TEX.read_text()
    si_txt = SI_TEX.read_text()
    tex = main_txt + si_txt
    sig = audit[audit["crosses_significance"]]
    sig_tables = sorted(sig["table"].unique().tolist())
    # Producers whose regime-classification / power output the SI explicitly
    # disclaims (SI:244 "Nothing in this paper's argument requires a regime
    # classification").
    print(f"\n{n_sig} alpha crossings, spread over {len(sig_tables)} tables:")
    for t in sig_tables:
        print(f"    {t:<52s} {int((sig['table'] == t).sum())}")
    print("  manuscript mentions 'regime classification' as not required: "
          f"{'Nothing in this paper' in si_txt}")

    flips = audit[audit["flips_sign"]]
    flip_by_table = flips["table"].value_counts().to_dict()

    return {
        "assertion": "SI:143-145 'Deduplication ... leaves every sign and every "
                     "load-bearing significance intact'",
        "state": "RAN AND ARCHIVED",
        "producer": "scripts/compare_prededup.py",
        "archive": "glacier_outputs/paper/dedup_audit.csv",
        "n_rows_actual": n_rows,
        "n_rows_stated_in_SI_537": 2792,
        "n_flips_sign": n_flip,
        "n_crosses_significance": n_sig,
        "n_crosses_effect_floor": n_floor,
        "n_consequential": n_conseq,
        "flips_by_table": {str(k): int(v) for k, v in flip_by_table.items()},
        "alpha_crossings_by_table": {
            str(t): int((sig["table"] == t).sum()) for t in sig_tables},
        "main200_exemplar": {
            "manuscript_text": "positive in South Asia East ($+0.30$)",
            "producing_statistic": f"wp8_hugonnet_walltowall.json :: {key}",
            "old": float(exemplar["old"]),
            "new": float(exemplar["new"]),
            "flips_sign": bool(exemplar["flips_sign"]),
            "crosses_significance_flag": bool(exemplar["crosses_significance"]),
            "crosses_effect_floor": bool(exemplar["crosses_effect_floor"]),
            "ci_old": [float(sae_ci_lo["old"]), float(sae_ci_hi["old"])],
            "ci_new": [float(sae_ci_lo["new"]), float(sae_ci_hi["new"])],
            "ci_excludes_zero_old": bool(ci_excl_zero_old),
            "ci_excludes_zero_new": bool(ci_excl_zero_new),
            "p_old": float(sae_p["old"]),
            "p_new": float(sae_p["new"]),
            "in_the_19_alpha_crossings": bool(exemplar["crosses_significance"]),
            "in_the_40_sign_flips": bool(exemplar["flips_sign"]),
        },
        "values_quoted_at_main_197_200": quoted_rows,
        "per_region_rho_delta_ar1": {
            "n_regions_in_audit": int(len(fam)),
            "n_flipped": int(len(fam_flips)),
            "flipped": {r["statistic"].split(".")[1]: [float(r["old"]), float(r["new"])]
                        for _, r in fam_flips.iterrows()},
        },
        "flag_blind_spot": (
            "crosses_significance fires only when a p-like leaf crosses 0.05. "
            "A statistic that is significant before AND after but with the "
            "opposite sign is scored False. The main:200 exemplar is exactly "
            "that case."
        ),
    }


# ---------------------------------------------------------------------------
# Item 2 — SI S12 blind-fraction threshold sweep
# ---------------------------------------------------------------------------
def item2() -> dict:
    rule("ITEM 2  SI S12 blind-fraction threshold sweep")

    # Hunt for an archived sweep.
    hits = []
    for p in sorted(PAPER.rglob("*")):
        if p.is_file() and re.search(r"blind", p.name, re.I):
            hits.append(str(p.relative_to(ROOT)))
    for p in sorted((ROOT / "paper" / "figures").glob("*")):
        if re.search(r"blind", p.name, re.I):
            hits.append(str(p.relative_to(ROOT)))
    print("files in glacier_outputs/paper or paper/figures matching 'blind':")
    for h in hits:
        print("   ", h)

    cap = ROOT / "paper/figures/fig5_blind_fraction.caption_numbers.json"
    cap_json = json.loads(cap.read_text()) if cap.exists() else {}
    print(f"\nfig5 caption numbers: single cell alpha={cap_json.get('alpha')} "
          f"mb_threshold={cap_json.get('mb_threshold')} -> "
          f"global blind fraction {cap_json.get('blind_fraction_global'):.4f}")

    # No sweep archived.  Run it.
    matched = pd.read_csv(PAPER / "validation" / "hugonnet_matched.csv",
                          low_memory=False)
    df = matched.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
    print(f"\nrunning the sweep on {len(df):,} matched glaciers with finite "
          "retreat_p and dmdtda")

    alphas = [0.01, 0.05, 0.10, 0.20]
    mbs = [0.10, 0.15, 0.25, 0.40, 0.50]
    region_n = df.groupby("glacier_region").size()
    keep = region_n[region_n >= 50].index

    cells = []
    per_region_frames = {}
    for a in alphas:
        for mb in mbs:
            blind = (df["retreat_p"] >= a) & (df["dmdtda"].abs() > mb)
            g = df.assign(blind=blind).groupby("glacier_region")["blind"].mean()
            g = g.loc[[r for r in keep if r in g.index]]
            cells.append({
                "alpha": a, "mb_threshold": mb,
                "n": int(len(df)),
                "global_blind_fraction": float(blind.mean()),
                "top4": list(g.sort_values(ascending=False).head(4).index),
                "bottom3": list(g.sort_values().head(3).index),
            })
            per_region_frames[(a, mb)] = g

    print("\n  alpha   mb    global blind    top-4 blind regions")
    for c in cells:
        mark = "  <-- production" if (c["alpha"] == ALPHA_PROD
                                      and c["mb_threshold"] == MB_PROD) else ""
        print(f"  {c['alpha']:<6.2f} {c['mb_threshold']:<5.2f} "
              f"{c['global_blind_fraction']:.4f}        "
              f"{', '.join(c['top4'])}{mark}")

    prod = per_region_frames[(ALPHA_PROD, MB_PROD)]
    prod_rank = prod.rank(ascending=False)
    si_top4 = {"Central Europe", "South Asia East", "New Zealand",
               "Southern Andes"}
    si_bottom = {"Greenland Periphery", "Arctic Canada South",
                 "Arctic Canada North"}

    rho_vs_prod = []
    top4_holds = []
    bottom_holds = []
    for (a, mb), g in per_region_frames.items():
        common = prod.index.intersection(g.index)
        r = stats.spearmanr(prod.loc[common], g.loc[common]).correlation
        rho_vs_prod.append({"alpha": a, "mb_threshold": mb,
                            "spearman_rho_of_region_ranks_vs_production": float(r)})
        top4_holds.append(set(g.sort_values(ascending=False).head(4).index) == si_top4)
        bottom_holds.append(set(g.sort_values().head(3).index) == si_bottom)

    broken = []
    for (a, mb), g in per_region_frames.items():
        t4 = set(g.sort_values(ascending=False).head(4).index)
        if t4 != si_top4:
            broken.append({"alpha": a, "mb_threshold": mb,
                           "dropped_from_SI_top4": sorted(si_top4 - t4),
                           "entered": sorted(t4 - si_top4)})
    print("\ncells where the SI's named top-four is NOT the top-four:")
    for b in broken:
        print(f"    alpha={b['alpha']:.2f} mb={b['mb_threshold']:.2f}   "
              f"out: {b['dropped_from_SI_top4']}   in: {b['entered']}")

    highest_always = all(g.idxmax() == "Central Europe"
                         for g in per_region_frames.values())
    lowest_always = all(g.idxmin() == "Greenland Periphery"
                        for g in per_region_frames.values())
    print(f"\nCentral Europe is the single highest-blind region in all "
          f"{len(per_region_frames)} cells: {highest_always}")
    print(f"Greenland Periphery is the single lowest in all cells: "
          f"{lowest_always}")

    rhos = [d["spearman_rho_of_region_ranks_vs_production"] for d in rho_vs_prod]
    print(f"\nregion-rank Spearman against the production cell across the "
          f"{len(rhos)} cells: min {min(rhos):.4f}, median "
          f"{float(np.median(rhos)):.4f}, max {max(rhos):.4f}")
    print(f"SI's named top-4 exactly reproduced in {sum(top4_holds)}/"
          f"{len(top4_holds)} cells")
    print(f"SI's named lowest three exactly reproduced in {sum(bottom_holds)}/"
          f"{len(bottom_holds)} cells")

    globals_ = [c["global_blind_fraction"] for c in cells]
    print(f"global blind fraction across the grid: {min(globals_):.4f} to "
          f"{max(globals_):.4f}  (production {cap_json.get('blind_fraction_global'):.4f})")

    return {
        "assertion": "SI S12 (SI:498-509) 'Raising the mass threshold ... lowers "
                     "the fraction; raising the significance threshold ... raises "
                     "it ... stable under these choices ... at any threshold pair "
                     "we examined'; main:338-340 'other criteria shift its level "
                     "but not its geography (Supplementary Sect. S12)'",
        "state": "NOT RUN",
        "evidence_state_not_run": {
            "producer_computes_only_one_cell":
                "scripts/make_fig5_blind_fraction.py hard-codes MB_THRESHOLD = "
                "0.25 and ALPHA = 0.05 (module constants, no loop).",
            "archived_blind_files": hits,
            "archived_sweep_output": None,
            "si_supporting_analyses_json_covers": "Sects. S4-S7 only (SI:541-542)",
        },
        "production_cell": cap_json,
        "sweep_computed_here": {
            "alphas": alphas, "mb_thresholds": mbs,
            "n_matched": int(len(df)),
            "cells": cells,
            "rank_stability": rho_vs_prod,
            "global_blind_fraction_range": [float(min(globals_)), float(max(globals_))],
            "si_named_top4_exactly_reproduced_in_n_cells": int(sum(top4_holds)),
            "si_named_bottom3_exactly_reproduced_in_n_cells": int(sum(bottom_holds)),
            "n_cells": len(cells),
            "cells_where_si_top4_fails": broken,
            "central_europe_highest_in_every_cell": bool(highest_always),
            "greenland_periphery_lowest_in_every_cell": bool(lowest_always),
        },
        "verdict": (
            "The sentence is true on the evidence computed here, but no such "
            "computation is archived anywhere in the repository: SI S12's "
            "'at any threshold pair we examined' had nothing behind it."
        ),
    }


# ---------------------------------------------------------------------------
# Item 3 — SI S8 ARFIMA / threshold-AR surrogates (wp17)
# ---------------------------------------------------------------------------
def item3() -> dict:
    rule("ITEM 3  SI S8  ARFIMA and threshold-AR surrogate families (wp17)")

    producer = ROOT / "scripts" / "wp17_arfima_thresholdar_surrogates.py"
    outs = {
        "surrogate_fp_rate_stratified.csv": PAPER / "surrogate_fp_rate_stratified.csv",
        "surrogate_power_delta_phi_0p2.csv": PAPER / "surrogate_power_delta_phi_0p2.csv",
        "paper/figures/fig_surrogate_comparison.pdf":
            ROOT / "paper/figures/fig_surrogate_comparison.pdf",
    }
    print(f"producer exists : {producer.exists()}  ({producer.name})")
    for label, p in outs.items():
        print(f"  {label:<48s} exists={p.exists()}  "
              f"{p.stat().st_size if p.exists() else 0} bytes")

    fp = pd.read_csv(outs["surrogate_fp_rate_stratified.csv"])
    print("\nwp17 stratified FP table:")
    print(fp.to_string(index=False))

    by_family = fp.groupby("surrogate_type")["fp_rate_at_alpha_005"].agg(
        ["min", "median", "max", "count"])
    print("\nby surrogate family:")
    print(by_family.to_string())

    n40 = fp[fp["n_years"] == 40]
    print(f"\nat the paper's record length n = 40: "
          f"{n40['fp_rate_at_alpha_005'].min():.3f} to "
          f"{n40['fp_rate_at_alpha_005'].max():.3f}")

    lo, hi = float(fp["fp_rate_at_alpha_005"].min()), float(fp["fp_rate_at_alpha_005"].max())
    below_23 = fp[fp["fp_rate_at_alpha_005"] < 0.23]
    print(f"SI S8 states the band is 0.23-0.34.  wp17's ARFIMA/TAR/AR1 cells "
          f"span {lo:.3f}-{hi:.3f}; {len(below_23)} of {len(fp)} cells fall "
          f"below 0.23.")

    # The floor table for contrast.
    floor = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")
    print(f"\nempirical_floor_diagnostic.csv noise models: "
          f"{sorted(floor['noise_model'].unique())}  "
          f"-> no ARFIMA or threshold-AR cell in the 112-cell table; "
          f"the two extra families live only in wp17's own file.")
    w10 = floor[floor["window"] == 10]["fp_rate"]
    print(f"floor table at w = 10 (production window): "
          f"{w10.min():.3f}-{w10.max():.3f}, median {w10.median():.3f}")

    return {
        "assertion": "SI S8 (SI:431-432) 'ARFIMA and threshold-AR surrogate "
                     "families reproduce the same floor'; main:258-259 'ARFIMA "
                     "and threshold-AR families (Supplementary Sect. S8)'",
        "state": "RAN AND ARCHIVED",
        "producer": "scripts/wp17_arfima_thresholdar_surrogates.py",
        "archives": {k: {"exists": bool(v.exists()),
                         "bytes": int(v.stat().st_size) if v.exists() else 0}
                     for k, v in outs.items()},
        "wp17_cells": fp.to_dict(orient="records"),
        "wp17_range": [lo, hi],
        "wp17_by_family": {str(k): {kk: float(vv) if kk != "count" else int(vv)
                                    for kk, vv in row.items()}
                           for k, row in by_family.to_dict(orient="index").items()},
        "wp17_at_n40": [float(n40["fp_rate_at_alpha_005"].min()),
                        float(n40["fp_rate_at_alpha_005"].max())],
        "cells_below_SI_stated_lower_bound_0.23": int(len(below_23)),
        "wp17_fixes_window_at_10": True,
        "empirical_floor_noise_models": sorted(floor["noise_model"].unique().tolist()),
        "caveat": (
            "wp17 fixes window = 10 and phi_ar = 0.5 throughout, so it verifies "
            "'the same floor' only against the w = 10 AR(1) cell (0.232-0.252), "
            "not against the 0.30-0.31 that SI:427-428 calls 'production "
            "parameters' (those are the w = 15 cells; see A1.7)."
        ),
    }


# ---------------------------------------------------------------------------
# Item 4 — SI S13 consensus-thickness product
# ---------------------------------------------------------------------------
def item4() -> dict:
    rule("ITEM 4  SI S13  the 'consensus-thickness product'")

    tau = pd.read_csv(PAPER / "response_time_per_region.csv")

    # What thickness actually entered?  Reconstruct Bahr from the Dussaillant
    # per-glacier areas and check it against the archived regional medians.
    dus = pd.read_csv(PAPER / "glacier_mass_balance_dussaillant2025.csv")
    per_g = dus.groupby(["rgi_id", "glacier_region"], as_index=False).agg(
        smb_mean_m_we_yr=("smb_m_we_yr", "mean"),
        area_km2=("area_km2", "last"),
    )
    per_g["H_bahr_m"] = 1000.0 * BAHR_C * per_g["area_km2"] ** (BAHR_GAMMA - 1.0)
    med = per_g.groupby("glacier_region")["H_bahr_m"].median()
    chk = tau.set_index("region")["median_thickness_m"].to_frame("archived")
    chk["bahr_recomputed"] = med
    chk["abs_diff"] = (chk["archived"] - chk["bahr_recomputed"]).abs()
    print("median thickness, archived vs Bahr recomputed here:")
    print(chk.to_string())
    max_diff = float(chk["abs_diff"].max())
    print(f"max |archived - Bahr| = {max_diff:.3e} m  -> Bahr volume-area "
          "scaling is the only thickness that entered tau_R.")

    # Is any consensus / Farinotti thickness product in the tree?
    found = subprocess.run(
        ["bash", "-lc",
         f"find {ROOT} -iname '*farinotti*' -o -iname '*thickness*' "
         "-o -iname '*consensus*' 2>/dev/null"],
        capture_output=True, text=True).stdout.strip()
    print(f"\nfiles in the tree matching farinotti|thickness|consensus: "
          f"{found if found else '(none)'}")

    bib = BIB.read_text()
    bibkeys = re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M)
    farinotti_entry = [k for k in bibkeys if "farinotti" in k.lower()]
    print(f"\nreferences_sciadv.bib has {len(bibkeys)} entries; entries keyed "
          f"on farinotti: {farinotti_entry if farinotti_entry else '(none)'}")
    print(f"  the string 'Farinotti' does occur in the file, but only as a "
          f"co-author of hugonnet2021: "
          f"{'Farinotti, Daniel' in bib and not farinotti_entry}")
    for k in ("bahr1997", "johannesson1989", "roebaker2014", "harrison2001"):
        print(f"  {k:<18s} is a bib entry: {k in bibkeys}")

    # Reproduce the SI S13 numbers.
    med_lo, med_hi = float(tau["tau_R_years_johannesson"].min()), \
        float(tau["tau_R_years_johannesson"].max())
    w10_lo, w10_hi = float(tau["w10_over_tauR"].min()), float(tau["w10_over_tauR"].max())
    print(f"\nSI:518-519 'Regional medians range from 32 to 139 years, giving "
          f"w/tau_R in [0.07, 0.31]'")
    print(f"  archived: {med_lo:.2f} to {med_hi:.2f} yr; "
          f"w10/tau_R {w10_lo:.4f} to {w10_hi:.4f}   -> reproduces")
    print(f"SI:522-525 'moves w/tau_R to at most 0.62': "
          f"2 x {w10_hi:.4f} = {2 * w10_hi:.4f}  -> pure arithmetic, no product "
          "was consulted")
    print(f"threefold: 3 x {w10_hi:.4f} = {3 * w10_hi:.4f} (< 1, SI:526 holds "
          "arithmetically); tenfold: {:.3f}".format(10 * w10_hi))

    # The population behind those medians (context from A1.4).
    print(f"\nn_glaciers behind the archived medians (Dussaillant, all sizes): "
          f"{int(tau['n_glaciers'].sum()):,} over {len(tau)} regions "
          f"(the analysis population has 15 regions)")

    return {
        "assertion": "SI S13 (SI:522-523) 'A consensus-thickness product "
                     "differing from volume--area scaling by a factor of two ...'; "
                     "main:441-442 'Sensitivity of tau_R to the thickness source "
                     "and the terminus factor is bounded in Supplementary Sect. S13'",
        "state": "NOT RUN",
        "what_thickness_actually_entered": "Bahr (1997) volume-area scaling, "
                                           "H_bar = 1000 * 0.034 * A_km2 ** 0.375",
        "bahr_recomputation_max_abs_diff_m": max_diff,
        "bahr_recomputation_table": {
            str(k): {"archived_m": float(v["archived"]),
                     "bahr_recomputed_m": float(v["bahr_recomputed"])}
            for k, v in chk.to_dict(orient="index").items()},
        "code_comment": "scripts/wp20_response_time_per_region.py:5-6 — "
                        "'Bahr 1997 V-A scaling fallback because Farinotti 2019 "
                        "is not in the local data tree'",
        "consensus_product_files_in_tree": found.splitlines() if found else [],
        "n_bib_entries": len(bibkeys),
        "farinotti_bib_entry": farinotti_entry,
        "farinotti_appears_only_as_hugonnet2021_coauthor":
            bool("Farinotti, Daniel" in bib and not farinotti_entry),
        "si_S13_numbers_reproduce": {
            "regional_median_tau_R_years": [med_lo, med_hi],
            "w10_over_tauR": [w10_lo, w10_hi],
            "si_stated": "32 to 139 years; w/tau_R in [0.07, 0.31]",
            "reproduces": True,
        },
        "the_bound_is_arithmetic": {
            "max_w10_over_tauR": w10_hi,
            "times_two": 2 * w10_hi,
            "si_stated_at_most": 0.62,
            "times_three": 3 * w10_hi,
            "times_ten": 10 * w10_hi,
        },
        "verdict": (
            "The 'sensitivity bound' in SI S13 is a multiplication, not a "
            "comparison. No consensus-thickness product exists anywhere in the "
            "repository, Farinotti is absent from references_sciadv.bib, and "
            "the producing script says so in a comment. The arithmetic is "
            "correct; the sentence's implication that a second thickness source "
            "was consulted is not supported."
        ),
    }


# ---------------------------------------------------------------------------
# Item 5 — main:435-436 Harrison "accurate to ~20%"
# ---------------------------------------------------------------------------
def item5() -> dict:
    rule("ITEM 5  main:435-436  Harrison (2001) 'accurate to ~20%'")

    wp20 = (ROOT / "scripts" / "wp20_response_time_per_region.py").read_text()
    tau = pd.read_csv(PAPER / "response_time_per_region.csv")
    d = (tau["tau_R_years_harrison"] - tau["tau_R_years_johannesson"]).abs()
    print(f"max |tau_R_harrison - tau_R_johannesson| across the archived table: "
          f"{float(d.max()):.3e} yr  (identical by construction)")
    print("wp20:102  per_g['tau_R_years_harrison'] = per_g['tau_R_years_johannesson']")

    # Hunt for any 20% computation anywhere.
    grep = subprocess.run(
        ["bash", "-lc",
         "grep -rniE '0\\.2[^0-9]|20 ?%|twenty per' "
         f"{ROOT}/scripts {ROOT}/glacier_toolkit --include='*.py' "
         "| grep -iE 'harrison|terminus|roe.?baker|tau_r|response.time' "
         "| grep -v '/stage_a/' || true"],
        capture_output=True, text=True).stdout.strip()
    print(f"\ngrep for a 20% bound tied to Harrison / terminus balance / tau_R:\n"
          f"{grep if grep else '  (no hit)'}")

    any_harrison = subprocess.run(
        ["bash", "-lc",
         f"grep -rni harrison {ROOT}/scripts {ROOT}/glacier_toolkit "
         "--include='*.py' | grep -v stage_a || true"],
        capture_output=True, text=True).stdout.strip()
    print(f"\nevery 'harrison' hit in production code:\n{any_harrison}")

    # Any archived sensitivity on the terminus factor?
    cols = tau.columns.tolist()
    print(f"\nresponse_time_per_region.csv columns: {cols}")
    print("  -> no column varies the terminus factor; the only alternative "
          "column is identical to the baseline.")

    print("\nWhat main:433-436 attaches Harrison to:")
    print("  'terminus balance approximated as twice the glacier-mean specific")
    print("   balance [roebaker2014], an approximation accurate to ~20% for")
    print("   mountain glaciers [harrison2001].'")
    print("What wp20:97-102 uses Harrison for:")
    print("  tau_R = -H/(b_t + alpha dH/dt) -- Harrison's volume-timescale")
    print("  correction, a different formula, and it is not evaluated: the")
    print("  column is assigned equal to the Johannesson column.")

    return {
        "assertion": "main:433-436 'terminus balance approximated as twice the "
                     "glacier-mean specific balance [roebaker2014], an "
                     "approximation accurate to ~20% for mountain glaciers "
                     "[harrison2001]'",
        "state": "NOT RUN",
        "max_abs_diff_harrison_minus_johannesson_years": float(d.max()),
        "identical_by_construction": bool(float(d.max()) == 0.0),
        "wp20_assignment_line": "scripts/wp20_response_time_per_region.py:102",
        "grep_for_20pct_bound": grep.splitlines() if grep else [],
        "all_harrison_hits_in_production_code": any_harrison.splitlines(),
        "response_time_columns": cols,
        "formula_mismatch": (
            "The manuscript cites Harrison as bounding the Roe-Baker 2x "
            "terminus-balance approximation to ~20%. wp20 invokes Harrison for "
            "a different quantity — the dH/dt correction to the volume "
            "timescale, tau = -H/(b_t + alpha dH/dt) — and then does not "
            "evaluate it. No 20% figure is computed, asserted in code, or "
            "archived anywhere in the repository."
        ),
    }


# ---------------------------------------------------------------------------
# Item 6 — wp24_surrogate_aggregate_type1.json
# ---------------------------------------------------------------------------
def item6() -> dict:
    rule("ITEM 6  wp24_surrogate_aggregate_type1.json versus main:255-265")

    wp24 = json.loads((PAPER / "wp24_surrogate_aggregate_type1.json").read_text())
    print(json.dumps(wp24, indent=2))

    rates = wp24["per_method_type1_rate"]
    n_outer = wp24["metadata"]["n_outer"]
    se = float(np.sqrt(0.05 * 0.95 / n_outer))
    print(f"\nper-method Type-I rates: {min(rates.values()):.4f} to "
          f"{max(rates.values()):.4f} at nominal alpha = 0.05")
    print(f"binomial SE at n_outer = {n_outer} on a true 0.05 rate: {se:.4f}  "
          f"(so a rate is indistinguishable from 0.05 inside "
          f"[{0.05 - 2 * se:.4f}, {0.05 + 2 * se:.4f}])")
    inside = {k: bool(abs(v - 0.05) <= 2 * se) for k, v in rates.items()}
    print(f"methods within 2 SE of nominal: {sum(inside.values())} of {len(inside)}")

    # Is this the same procedure family as the floor?
    print("\nIs it the same family of procedures as the false-positive floor?")
    print("  wp24 imports detrend / rolling_ar1 / csd_kendall_tau from")
    print("  glacier_toolkit.analyze.resilience -- the same three functions the")
    print("  floor diagnostic calls; WINDOW = 10, DETREND = 'poly2'.  Same")
    print("  statistic (Kendall tau on the rolling AR(1) series).")
    print("\nWhat differs is how the tau is referenced:")
    print("  floor  (resilience_mass.empirical_null_fp_rate:344-345):")
    print("      tau, p = csd_kendall_tau(ar1_vals); reject if tau > 0 and")
    print("      p < alpha   -- the NOMINAL Kendall-tau p-value, one-sided.")
    print("  wp24   (wp24:198-201, p_two_sided):")
    print("      p = rank of |tau_obs| in a SURROGATE null distribution of tau,")
    print("      two-sided.")

    floor = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")
    w10 = floor[floor["window"] == 10]["fp_rate"]
    print(f"\nnominal-p floor at the production window w = 10: "
          f"{w10.min():.3f}-{w10.max():.3f} (median {w10.median():.3f})")
    print(f"surrogate-referenced Type-I on the same statistic: "
          f"{min(rates.values()):.4f}-{max(rates.values()):.4f}")

    print("\nHonest reading:")
    print("  wp24 does NOT show the floor is wrong. It shows the floor is a")
    print("  property of the nominal Kendall-tau p-value, and that the same")
    print("  pipeline referenced to a surrogate null is correctly sized --")
    print("  which is precisely the remedy SI:437-439 and main:265-267 claim.")
    print("  It weakens only the unqualified sentence at main:264-265, 'on")
    print("  records this short, the pipeline manufactures positives'.")
    print("\n  Two caveats against over-reading wp24 the other way:")
    print("   - its null is anchored at phi = -0.0735 (essentially white) and")
    print("     n = 49 years, not the floor's phi = 0.5 at n = 40;")
    print("   - methods (iii) ARFIMA and (iv) TAR are MISSPECIFIED relative to")
    print("     the AR(1) truth and still come in at 0.0375 and 0.0575, which")
    print("     strengthens the size result rather than weakening it.")

    return {
        "assertion": "glacier_outputs/paper/wp24_surrogate_aggregate_type1.json "
                     "is not referenced anywhere in main_sciadv.tex or "
                     "SI_sciadv.tex",
        "state": "RAN AND ARCHIVED (and unmentioned by the paper)",
        "producer": "scripts/wp24_surrogate_aggregate_type1.py",
        "contents": wp24,
        "per_method_type1_range": [float(min(rates.values())),
                                   float(max(rates.values()))],
        "binomial_se_at_nominal_005": se,
        "n_methods_within_2se_of_nominal": int(sum(inside.values())),
        "n_methods": len(inside),
        "aggregate_rule_at_least_5_of_7": float(
            wp24["aggregate_rule_type1_rate"]["at_least_5_of_7"]),
        "same_statistic_as_the_floor": True,
        "difference": {
            "floor": "nominal one-sided Kendall-tau p on the rolling-AR1 series "
                     "(resilience_mass.empirical_null_fp_rate:344-345)",
            "wp24": "two-sided rank of |tau| in a surrogate null of tau "
                    "(wp24:198-201)",
        },
        "floor_w10_range": [float(w10.min()), float(w10.max())],
        "floor_w10_median": float(w10.median()),
        "asserted_claim_tested": (
            "Asserted by the brief: wp24 shows the same family of procedures is "
            "correctly sized when the null is constructed properly, which would "
            "contradict main:255-265."
        ),
        "what_it_actually_shows": (
            "PARTLY. It does show the family is correctly sized under a "
            "properly constructed null (0.0325-0.0575 per method; 0.050 for the "
            "5-of-7 aggregate rule), including under two misspecified nulls. "
            "It does not contradict the existence of the 23-34% floor, because "
            "the floor is measured on the NOMINAL Kendall-tau p-value and wp24 "
            "on a surrogate-referenced one. What it contradicts is the "
            "unqualified generalisation at main:264-265, 'on records this "
            "short, the pipeline manufactures positives' — the pipeline "
            "manufactures positives only when read against a nominal p-value. "
            "The paper's own remedy (main:265-267, SI:437-439) is validated by "
            "a file the paper never cites."
        ),
        "caveats": [
            "wp24's H0 is anchored at phi = -0.0735 (near white noise) with "
            "n = 49 years; the floor's AR(1) cells use phi in [0.2, 0.8] at "
            "n = 40.",
            "n_outer = 400 gives a binomial SE of 0.0109 on a true 0.05 rate.",
            "wp24 tests a regional-mean SMB series, not per-glacier area.",
        ],
    }


# ---------------------------------------------------------------------------
# Item 7 — main:419-421 "both regions" while naming three
# ---------------------------------------------------------------------------
def item7() -> dict:
    rule("ITEM 7  main:419-421  'both regions' while naming three")

    main_txt = MAIN_TEX.read_text().splitlines()
    quoted = " ".join(l.strip() for l in main_txt[414:421])
    print("main:415-421 as written:\n  " + quoted)
    n_named = sum(quoted.count(r) for r in
                  ("Alaska", "Greenland Periphery", "Arctic Canada North"))
    print(f"\nregions named in the parenthesis: {n_named}; the sentence says "
          f"'both regions': {'both regions' in quoted}")

    si_txt = SI_TEX.read_text()
    print(f"SI S10 (SI:462-474) says the same three are 'not covered' and, "
          f"unlike the main text, gets the count right: "
          f"{'Alaska, Greenland Periphery and Arctic Canada North are not' in si_txt}")

    merged = pd.read_csv(PAPER / "era5_seb" / "per_glacier_with_precip_and_seb.csv",
                         low_memory=False)
    seb_cols = [c for c in merged.columns
                if c.startswith("era5_") and c.endswith("_per_decade")]
    tcol = "era5_temperature_2m_trend_per_decade"

    cov = merged.groupby("glacier_region").apply(
        lambda x: pd.Series({
            "n_population": len(x),
            "n_finite_era5_T": int(np.isfinite(x[tcol]).sum()),
        }), include_groups=False)
    cov["coverage"] = cov["n_finite_era5_T"] / cov["n_population"]
    cov = cov.sort_values("coverage")
    print("\nERA5-Land SEB coverage per region, on the 48,285 analysis "
          "population:")
    print(cov.to_string())

    fully_absent = cov[cov["n_finite_era5_T"] == 0].index.tolist()
    near_absent = cov[(cov["coverage"] > 0) & (cov["coverage"] < 0.05)].index.tolist()
    essentially_complete = cov[cov["coverage"] >= 0.98].index.tolist()
    print(f"\nfully absent (0 glaciers)      : {fully_absent}")
    print(f"near-absent (<5% covered)      : "
          f"{[(r, int(cov.loc[r, 'n_finite_era5_T']), int(cov.loc[r, 'n_population'])) for r in near_absent]}")
    print(f"regions >= 98% covered         : {len(essentially_complete)} of "
          f"{len(cov)}")

    # Where does 34,552 come from?
    raw = pd.read_csv(PAPER / "era5_seb" / "per_glacier_era5_seb.csv")
    pop_ids = set(pd.read_csv(PAPER / "global_results_combined.csv",
                              usecols=["glac_id"], low_memory=False)["glac_id"])
    in_pop = int(raw["glac_id"].isin(pop_ids).sum())
    finite_raw = int(np.isfinite(raw[tcol]).sum())
    print(f"\nmain:418 / SI:463 state the extraction 'covers 34,552 glaciers'.")
    print(f"  per_glacier_era5_seb.csv rows                   : {len(raw):,}")
    print(f"  of those with finite trend values               : {finite_raw:,}")
    print(f"  of those present in the 48,285 dedup population : {in_pop:,}")
    print(f"  in the population AND finite                    : "
          f"{int(cov['n_finite_era5_T'].sum()):,}")
    print(f"  -> 34,552 is a pre-deduplication row count; "
          f"{len(raw) - in_pop:,} of its rows are glac_ids that no longer exist "
          f"in the analysis table.")

    # SI:468-469 "fully covered"
    for reg in ("Low Latitudes", "Southern Andes"):
        n_pop = int(cov.loc[reg, "n_population"])
        n_fin = int(cov.loc[reg, "n_finite_era5_T"])
        print(f"\nSI:468-469 calls {reg} (n = {n_pop:,}) 'fully covered': "
              f"{n_fin:,} of {n_pop:,} have finite ERA5 trends "
              f"({100 * n_fin / n_pop:.1f}%)")

    # Effective n of the SEB-controlled partial correlations.
    need = ["retreat_rate_km2_per_year", "warming_rate_c_per_decade",
            "precip_trend_mm_per_decade", "elevation_median_m", "slope_deg",
            *seb_cols]
    have = [c for c in need if c in merged.columns]
    m = merged.copy()
    if "log_area" not in m.columns:
        base = "rgi_area_km2" if "rgi_area_km2" in m.columns else "db_area_km2"
        m["log_area"] = np.log(m[base].clip(lower=0.01))
    have = have + ["log_area"]
    eff = m.groupby("glacier_region").apply(
        lambda x: int(x[have].apply(pd.to_numeric, errors="coerce")
                      .replace([np.inf, -np.inf], np.nan).dropna().shape[0]),
        include_groups=False)
    seb_tab = pd.read_csv(PAPER / "era5_seb" /
                          "per_region_multipathway_with_seb_table.csv")
    seb_tab = seb_tab.set_index("region")
    seb_tab["effective_n_for_seb_partial"] = eff
    print("\nper_region_multipathway_with_seb_table.csv: the 'n' column against "
          "the number of glaciers the SEB-controlled partial could actually use")
    print(seb_tab[["n", "effective_n_for_seb_partial",
                   "partial_rho_T_given_controls", "partial_p",
                   "n_controls_used"]].to_string())

    misleading = seb_tab[(seb_tab["effective_n_for_seb_partial"] < 0.5 * seb_tab["n"])
                         & seb_tab["partial_rho_T_given_controls"].notna()]
    print(f"\nregions where the SEB partial is reported against an 'n' more than "
          f"twice its usable sample: {list(misleading.index)}")

    # --- the load-bearing rung: Fig 3D / main:225-234 --------------------
    # per_region_multipathway uses controls = predictors[1:] and drops NaN on
    # [x, y, *controls] inside partial_spearman_with_controls, so each rung of
    # the ladder sits on a different sample.
    base_controls = ["precip_trend_mm_per_decade", "elevation_median_m",
                     "slope_deg", "log_area"]
    ladder = {}
    print("\nFig. 3D attribution ladder (main:225-234) — sample size at each rung:")
    for reg in ("Low Latitudes", "Southern Andes"):
        sub = m[m["glacier_region"] == reg]
        s0 = sub.dropna(subset=["retreat_rate_km2_per_year",
                                "warming_rate_c_per_decade"])
        c4 = ["warming_rate_c_per_decade", "retreat_rate_km2_per_year",
              *base_controls]
        c8 = c4 + seb_cols
        n4 = int(s0[c4].dropna().shape[0])
        n8 = int(s0[c8].dropna().shape[0])
        uni = stats.spearmanr(s0["warming_rate_c_per_decade"],
                              s0["retreat_rate_km2_per_year"])
        # Each rung drops a different set of rows.  How much of the fall from
        # rung 1 to rung 3 is the controls, and how much is the change of
        # population?  Recompute the *uncontrolled* rho on the rung-3 sample.
        s3 = s0[c8].dropna()
        uni3 = stats.spearmanr(s3["warming_rate_c_per_decade"],
                               s3["retreat_rate_km2_per_year"])
        ladder[reg] = {
            "rho_univariate_on_rung3_sample": float(uni3.correlation),
            "p_univariate_on_rung3_sample": float(uni3.pvalue),
            "n_univariate": int(len(s0)),
            "rho_univariate": float(uni.correlation),
            "n_partial_geometry_precip": n4,
            "n_partial_plus_seb": n8,
            "archived_partial_geometry_precip": float(
                pd.read_csv(PAPER / "multipathway" /
                            "per_region_multipathway_table.csv")
                .set_index("region").loc[reg, "partial_rho_T_given_controls"]),
            "archived_partial_plus_seb": float(
                seb_tab.loc[reg, "partial_rho_T_given_controls"]),
        }
        L = ladder[reg]
        print(f"  {reg}:")
        print(f"    rung 1 univariate rho            = {L['rho_univariate']:+.4f}"
              f"   n = {L['n_univariate']:,}")
        print(f"    rung 2 + geometry & precip       = "
              f"{L['archived_partial_geometry_precip']:+.4f}   n = {n4:,}")
        print(f"    rung 3 + ERA5-Land SEB           = "
              f"{L['archived_partial_plus_seb']:+.4f}   n = {n8:,}")
        print(f"    control: UNcontrolled rho on the rung-3 sample = "
              f"{L['rho_univariate_on_rung3_sample']:+.4f} "
              f"(P = {L['p_univariate_on_rung3_sample']:.3g}) — the ladder "
              f"changes population as well as controls")

    return {
        "assertion": "main:418-421 'extracted per unique grid cell for 34,552 "
                     "glaciers covering 12 of the 15 regions (Alaska, Greenland "
                     "Periphery and Arctic Canada North are outside the "
                     "extraction's historical coverage --- both regions where "
                     "the multipathway analysis is not load-bearing)'",
        "state": "RAN AND ARCHIVED (the extraction), text wrong",
        "both_regions_while_naming_three": True,
        "si_S10_states_it_correctly": True,
        "coverage_per_region": {
            str(k): {"n_population": int(v["n_population"]),
                     "n_finite_era5": int(v["n_finite_era5_T"]),
                     "coverage": float(v["coverage"])}
            for k, v in cov.to_dict(orient="index").items()},
        "fully_absent_regions": fully_absent,
        "near_absent_regions": {
            r: [int(cov.loc[r, "n_finite_era5_T"]), int(cov.loc[r, "n_population"])]
            for r in near_absent},
        "n_regions_at_least_98pct_covered": len(essentially_complete),
        "the_34552": {
            "extraction_file_rows": int(len(raw)),
            "rows_with_finite_values": finite_raw,
            "rows_still_in_the_48285_population": in_pop,
            "in_population_and_finite": int(cov["n_finite_era5_T"].sum()),
            "stale_rows_dropped_by_dedup": int(len(raw) - in_pop),
        },
        "si_468_fully_covered_check": {
            reg: {"n_stated": int(cov.loc[reg, "n_population"]),
                  "n_finite": int(cov.loc[reg, "n_finite_era5_T"]),
                  "coverage": float(cov.loc[reg, "coverage"])}
            for reg in ("Low Latitudes", "Southern Andes")},
        "seb_partial_effective_n": {
            str(k): {"n_reported": int(v["n"]),
                     "effective_n": int(v["effective_n_for_seb_partial"]),
                     "partial_rho": (None if pd.isna(v["partial_rho_T_given_controls"])
                                     else float(v["partial_rho_T_given_controls"])),
                     "n_controls_used": int(v["n_controls_used"])}
            for k, v in seb_tab.to_dict(orient="index").items()},
        "regions_with_seb_partial_on_less_than_half_the_reported_n":
            list(misleading.index),
        "fig3D_ladder_sample_sizes": ladder,
    }


def main() -> int:
    sha = git_sha()
    print(f"git sha : {sha}")
    print(f"main_sciadv.tex md5 : {md5(MAIN_TEX)}")
    print(f"SI_sciadv.tex   md5 : {md5(SI_TEX)}")

    result = {
        "task": "T4 — claims the paper makes about its own robustness that may "
                "not have been run",
        "git_sha": sha,
        "manuscript_md5": {"main_sciadv.tex": md5(MAIN_TEX),
                           "SI_sciadv.tex": md5(SI_TEX)},
        "items": {
            "1_dedup_audit_signs_and_significance": item1(),
            "2_si_s12_blind_fraction_threshold_sweep": item2(),
            "3_si_s8_arfima_thresholdar_surrogates": item3(),
            "4_si_s13_consensus_thickness": item4(),
            "5_main435_harrison_20pct_bound": item5(),
            "6_wp24_surrogate_aggregate_type1": item6(),
            "7_main419_era5land_coverage": item7(),
        },
    }

    rule("SUMMARY")
    for k, v in result["items"].items():
        print(f"  {k:<46s} {v['state']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nwrote {OUT}")

    # Exit condition: the manuscript must be untouched.
    assert md5(MAIN_TEX) == "2675fedeb824bf95b363b0a5791f05d0"
    assert md5(SI_TEX) == "49faf7751fdc893651dc124d806fc9af"
    return 0


if __name__ == "__main__":
    sys.exit(main())
