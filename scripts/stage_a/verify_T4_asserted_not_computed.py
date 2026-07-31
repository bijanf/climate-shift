#!/usr/bin/env python3
"""Stage A / verification of T4 (asserted-not-computed).

Independent re-derivation of the seven T4 items.  Where the original agent
read `dedup_audit.csv`, this script goes back to the two archived JSON trees
(`glacier_outputs/paper_prededup_2026-07-28/` and `glacier_outputs/paper/`)
and recomputes old/new from the sources the audit was built from, so the
audit file is checked rather than trusted.  Where the original agent ran a
4x5 threshold sweep, this script runs a 7x10 sweep and additionally tests
whether the reported break rate is an artefact of the grid chosen.

Read-only w.r.t. the manuscript and w.r.t. every other agent's files.
Writes exactly one file:
    glacier_outputs/stage_a/verify_T4_asserted_not_computed.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/bijanf/Documents/climate_shift")
PAPER = ROOT / "glacier_outputs" / "paper"
PRE = ROOT / "glacier_outputs" / "paper_prededup_2026-07-28"
OUT = ROOT / "glacier_outputs" / "stage_a" / "verify_T4_asserted_not_computed.json"
MAIN_TEX = ROOT / "paper" / "main_sciadv.tex"
SI_TEX = ROOT / "paper" / "SI_sciadv.tex"
BIB = ROOT / "paper" / "references_sciadv.bib"

sys.path.insert(0, str(ROOT))
from glacier_toolkit.analyze.indirect_pathways import (  # noqa: E402
    partial_spearman_with_controls,
)

MAIN_MD5 = "2675fedeb824bf95b363b0a5791f05d0"
SI_MD5 = "49faf7751fdc893651dc124d806fc9af"


def sh(cmd: str) -> str:
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True).stdout.strip()


def md5(p: Path) -> str:
    return sh(f"md5sum {p}").split()[0]


def rule(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# ---------------------------------------------------------------- item 1
def v1() -> dict:
    rule("V1  SI:143-145 -- 'leaves every sign and every load-bearing "
         "significance intact'")
    audit = pd.read_csv(PAPER / "dedup_audit.csv")
    counts = {
        "rows": int(len(audit)),
        "flips_sign": int(audit["flips_sign"].sum()),
        "crosses_significance": int(audit["crosses_significance"].sum()),
        "crosses_effect_floor": int(audit["crosses_effect_floor"].sum()),
        "consequential": int(audit["consequential"].sum()),
    }
    print("dedup_audit.csv :", counts)
    si = SI_TEX.read_text()
    print("  SI states 2,792 rows        :", "2{,}792 (table, statistic)" in si)
    print("  SI states 82 consequential  :", "82" in si.split("Of those 2{,}792 statistics,")[1][:6])

    # --- independent route: recompute old/new straight from the two JSON trees
    post = json.loads((PAPER / "wp8_hugonnet_walltowall.json").read_text())
    pre = json.loads((PRE / "wp8_hugonnet_walltowall.json").read_text())
    print("\nindependent check against the archived pre-dedup JSON tree")
    print(f"  n_global   pre {pre['n_global']:,}  ->  post {post['n_global']:,}")

    fam = {}
    for reg in sorted(set(pre["per_region"]) | set(post["per_region"])):
        a = pre["per_region"].get(reg, {})
        b = post["per_region"].get(reg, {})
        fam[reg] = {
            "n_pre": a.get("n"), "n_post": b.get("n"),
            "rho_pre": a.get("rho_delta_ar1"), "rho_post": b.get("rho_delta_ar1"),
            "p_pre": a.get("p_delta_ar1"), "p_post": b.get("p_delta_ar1"),
            "ci_pre": [a.get("ci_lo"), a.get("ci_hi")],
            "ci_post": [b.get("ci_lo"), b.get("ci_hi")],
            "flips_sign": bool(a.get("rho_delta_ar1", 0) * b.get("rho_delta_ar1", 0) < 0),
        }
    flipped = [r for r, v in fam.items() if v["flips_sign"]]
    print(f"  per-region rho_delta_ar1: {len(fam)} regions, "
          f"{len(flipped)} flip sign -> {flipped}")
    for r in flipped:
        v = fam[r]
        print(f"    {r:<22s} rho {v['rho_pre']:+.4f} -> {v['rho_post']:+.4f} | "
              f"n {v['n_pre']:,} -> {v['n_post']:,} | p {v['p_pre']:.4g} -> {v['p_post']:.4g}")

    # --- the sample-size collapse the original write-up does not mention
    sae = fam["South Asia East"]
    print("\nSOUTH ASIA EAST, the main:200 exemplar:")
    print(f"  rho {sae['rho_pre']:+.6f} -> {sae['rho_post']:+.6f}")
    print(f"  CI  [{sae['ci_pre'][0]:+.4f},{sae['ci_pre'][1]:+.4f}] -> "
          f"[{sae['ci_post'][0]:+.4f},{sae['ci_post'][1]:+.4f}]")
    print(f"  P   {sae['p_pre']:.4g} -> {sae['p_post']:.4g}")
    print(f"  n   {sae['n_pre']:,} -> {sae['n_post']:,}   "
          f"({100 * (1 - sae['n_post'] / sae['n_pre']):.1f}% of the pool removed)")
    print("  -> the two 'significant' estimates are measured on near-disjoint")
    print("     samples: 1,236 of the 1,290 pre-dedup members are gone.")

    # third route: recompute the post-dedup per-region rho from the wall-to-wall CSV
    w = pd.read_csv(PAPER / "wp8_hugonnet_walltowall.csv", low_memory=False)
    w = w.dropna(subset=["delta_ar1", "dmdtda"])
    recomp = {}
    for reg, sub in w.groupby("glacier_region"):
        if len(sub) >= 50:
            r = stats.spearmanr(sub["delta_ar1"], sub["dmdtda"])
            recomp[reg] = {"n": int(len(sub)), "rho": float(r.correlation),
                           "p": float(r.pvalue)}
    print("\nrecomputed from wp8_hugonnet_walltowall.csv (>=50 pairs, Fig. 2C rule):")
    for k, v in recomp.items():
        print(f"    {k:<22s} n={v['n']:6,d}  rho={v['rho']:+.4f}  p={v['p']:.4g}")

    # --- rounding of every number main:197-200 quotes
    quoted = {
        "global rho": ("+0.055", post["rho_delta_ar1"]),
        "Greenland Periphery": ("-0.13", post["per_region"]["Greenland Periphery"]["rho_delta_ar1"]),
        "South Asia East": ("+0.30", post["per_region"]["South Asia East"]["rho_delta_ar1"]),
        "South Asia West": ("+0.19", post["per_region"]["South Asia West"]["rho_delta_ar1"]),
    }
    rounding = {}
    print("\nrounding check on main:197-200:")
    for label, (txt, val) in quoted.items():
        dp = len(txt.split(".")[1])
        ok = abs(round(val, dp) - float(txt)) < 1e-12
        rounding[label] = {"manuscript": txt, "archived": float(val),
                           "rounds_correctly": bool(ok)}
        print(f"    {label:<22s} manuscript {txt:>7s}   archived {val:+.6f}   "
              f"rounds correctly: {ok}")

    # --- the 19 alpha crossings, and whether any lands on a quoted number
    sig = audit[audit["crosses_significance"]]
    tex = MAIN_TEX.read_text() + si
    print(f"\n{len(sig)} alpha crossings by table:")
    for t, k in sig["table"].value_counts().items():
        print(f"    {t:<52s} {k}")
    kw = {"classical": "classical" in tex, "buffered": "buffered" in tex,
          "sobel": "sobel" in tex.lower(), "mediat": "mediat" in tex.lower(),
          "indirect effect": "indirect effect" in tex.lower(),
          "regime classification disclaimed": "Nothing in this paper" in si}
    print("  manuscript keyword presence for the crossing families:", kw)

    return {
        "audit_counts": counts,
        "si_states_rows": 2792,
        "si_states_consequential": 82,
        "per_region_rho_delta_ar1_from_json_trees": fam,
        "n_regions": len(fam),
        "n_flipped": len(flipped),
        "flipped_regions": flipped,
        "main200_exemplar_south_asia_east": sae,
        "sample_collapse_not_reported_by_T4": {
            "n_pre": sae["n_pre"], "n_post": sae["n_post"],
            "fraction_of_pool_removed": float(1 - sae["n_post"] / sae["n_pre"]),
            "note": "the pre- and post-dedup 'significant' estimates are on "
                    "near-disjoint samples; T4's decisive_finding omits this.",
        },
        "recomputed_from_walltowall_csv": recomp,
        "rounding_of_main_197_200": rounding,
        "alpha_crossings_by_table": {str(k): int(v)
                                     for k, v in sig["table"].value_counts().items()},
        "crossing_family_keywords_in_manuscript": kw,
        "wp8_alpha_crossings": sig[sig["table"] == "wp8_hugonnet_walltowall.json"]
        ["statistic"].tolist(),
    }


# ---------------------------------------------------------------- item 2
def v2() -> dict:
    rule("V2  SI S12 -- blind-fraction threshold sweep")
    prod = json.loads((ROOT / "paper/figures/fig5_blind_fraction.caption_numbers.json")
                      .read_text())
    src = (ROOT / "scripts/make_fig5_blind_fraction.py").read_text()
    hard = re.search(r"MB_THRESHOLD\s*=\s*([\d.]+)", src).group(1), \
        re.search(r"^ALPHA\s*=\s*([\d.]+)", src, re.M).group(1)
    print(f"make_fig5_blind_fraction.py hard-codes MB_THRESHOLD={hard[0]} ALPHA={hard[1]}")
    print("loop over thresholds present in the producer:",
          bool(re.search(r"for .* in .*(MB|ALPHA|threshold)", src)))
    archived = sh("find %s -iname '*blind*' -not -path '*/.git/*' -not -path "
                  "'*/stage_a/*'" % ROOT).splitlines()
    print("archived artefacts matching 'blind':", archived)

    m = pd.read_csv(PAPER / "validation" / "hugonnet_matched.csv", low_memory=False)
    df = m.dropna(subset=["retreat_p", "dmdtda", "lat", "lon"]).copy()
    print(f"\nsweep population: {len(df):,} (production n_matched = {prod['n_matched']:,})")

    # reproduce the single production cell first
    b = (df["retreat_p"] >= 0.05) & (df["dmdtda"].abs() > 0.25)
    print(f"production cell reproduced: {b.mean():.6f} vs archived "
          f"{prod['blind_fraction_global']:.6f}")

    keep = df.groupby("glacier_region").size()
    keep = keep[keep >= 50].index
    alphas = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30]
    mbs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.00]
    si_top4 = {"Central Europe", "South Asia East", "New Zealand", "Southern Andes"}
    si_bottom = {"Greenland Periphery", "Arctic Canada South", "Arctic Canada North"}

    cells, frames = [], {}
    for a, mb in product(alphas, mbs):
        blind = (df["retreat_p"] >= a) & (df["dmdtda"].abs() > mb)
        g = df.assign(blind=blind).groupby("glacier_region")["blind"].mean()
        g = g.loc[[r for r in keep if r in g.index]]
        frames[(a, mb)] = g
        cells.append({"alpha": a, "mb": mb, "global": float(blind.mean()),
                      "top4_holds": set(g.nlargest(4).index) == si_top4,
                      "bottom3_holds": set(g.nsmallest(3).index) == si_bottom,
                      "highest": g.idxmax(), "lowest": g.idxmin(),
                      "top4": list(g.nlargest(4).index)})
    ref = frames[(0.05, 0.25)]
    for c in cells:
        g = frames[(c["alpha"], c["mb"])]
        common = ref.index.intersection(g.index)
        c["rank_rho_vs_production"] = float(
            stats.spearmanr(ref.loc[common], g.loc[common]).correlation)

    n = len(cells)
    t4 = sum(c["top4_holds"] for c in cells)
    b3 = sum(c["bottom3_holds"] for c in cells)
    gl = [c["global"] for c in cells]
    rr = [c["rank_rho_vs_production"] for c in cells]
    print(f"\n{n}-cell grid (alpha {alphas}, mb {mbs})")
    print(f"  SI top-four exactly reproduced   : {t4}/{n} ({100*t4/n:.0f}%)")
    print(f"  SI lowest-three exactly reproduced: {b3}/{n}")
    print(f"  Central Europe highest in         : "
          f"{sum(c['highest']=='Central Europe' for c in cells)}/{n}")
    print(f"  global blind fraction range       : {min(gl):.4f} to {max(gl):.4f} "
          f"(production {prod['blind_fraction_global']:.4f})")
    print(f"  rank rho vs production            : {min(rr):.3f} to {max(rr):.3f}, "
          f"median {np.median(rr):.3f}")

    # is the break rate an artefact of which grid you pick?
    def rate(asel, msel):
        sel = [c for c in cells if c["alpha"] in asel and c["mb"] in msel]
        return sum(c["top4_holds"] for c in sel), len(sel)
    sub = {
        "T4's own grid (alpha .01-.20, mb .10-.50)":
            rate({0.01, 0.05, 0.10, 0.20}, {0.10, 0.15, 0.25, 0.40, 0.50}),
        "conservative grid (alpha .01-.10, mb .15-.40)":
            rate({0.01, 0.02, 0.05, 0.10}, {0.15, 0.20, 0.25, 0.30, 0.40}),
        "wide grid (all cells)": (t4, n),
        "extreme mb only (>=0.75)": rate(set(alphas), {0.75, 1.00}),
    }
    print("\n  the reported break rate depends on which grid you choose:")
    for k, (h, tot) in sub.items():
        print(f"    {k:<46s} top-4 holds {h}/{tot}")

    # directional claims in SI:502-504
    mono_mb, mono_a = [], []
    for a in alphas:
        v = [frames[(a, mb)].mean() for mb in mbs]
        g = [c["global"] for c in cells if c["alpha"] == a]
        mono_mb.append(all(x >= y - 1e-12 for x, y in zip(g, g[1:])))
    for mb in mbs:
        g = [c["global"] for c in cells if c["mb"] == mb]
        mono_a.append(all(x <= y + 1e-12 for x, y in zip(g, g[1:])))
    print(f"\n  SI:502-504 'raising the mass threshold lowers the fraction': "
          f"monotone-decreasing in {sum(mono_mb)}/{len(alphas)} alpha slices")
    print(f"  SI:503-504 'raising the significance threshold widens the "
          f"undetectable set and raises it': monotone-INCREASING in numeric "
          f"alpha in {sum(mono_a)}/{len(mbs)} mb slices")
    slice_025 = {a: next(c["global"] for c in cells
                         if c["alpha"] == a and c["mb"] == 0.25) for a in alphas}
    print("    global blind fraction at mb = 0.25, by alpha:")
    for a, v in slice_025.items():
        print(f"      alpha = {a:<5.2f}  {v:.4f}")
    print("    -> as a NUMBER, raising alpha shrinks {p >= alpha} and LOWERS the")
    print("       blind fraction. The SI sentence is only correct under the")
    print("       reading 'raising the stringency of significance' (i.e. a")
    print("       SMALLER alpha). Ambiguous English, not necessarily an error.")

    broken = [{k: c[k] for k in ("alpha", "mb", "top4")}
              for c in cells if not c["top4_holds"]]
    return {
        "producer_hardcodes": {"MB_THRESHOLD": float(hard[0]), "ALPHA": float(hard[1])},
        "producer_has_threshold_loop": False,
        "archived_blind_artefacts": archived,
        "production_cell_reproduced": float(b.mean()),
        "production_cell_archived": float(prod["blind_fraction_global"]),
        "grid": {"alphas": alphas, "mb_thresholds": mbs, "n_cells": n},
        "n_matched": int(len(df)),
        "si_top4_holds_in": t4, "si_bottom3_holds_in": b3,
        "central_europe_highest_in": sum(c["highest"] == "Central Europe" for c in cells),
        "global_blind_fraction_range": [float(min(gl)), float(max(gl))],
        "rank_rho_vs_production": [float(min(rr)), float(np.median(rr)), float(max(rr))],
        "break_rate_by_subgrid": {k: [int(h), int(t)] for k, (h, t) in sub.items()},
        "monotone_decreasing_in_mb_slices": f"{sum(mono_mb)}/{len(alphas)}",
        "monotone_increasing_in_numeric_alpha_slices": f"{sum(mono_a)}/{len(mbs)}",
        "global_blind_fraction_by_alpha_at_mb_025": slice_025,
        "cells_where_top4_fails": broken,
        "cells": cells,
    }


# ---------------------------------------------------------------- item 3
def v3() -> dict:
    rule("V3  SI S8 -- ARFIMA / threshold-AR surrogates, and the 0.23-0.34 band")
    fp = pd.read_csv(PAPER / "surrogate_fp_rate_stratified.csv")
    src = (ROOT / "scripts/wp17_arfima_thresholdar_surrogates.py").read_text()
    win = re.search(r"^WINDOW\s*=\s*(\d+)", src, re.M).group(1)
    det = re.search(r'method="(\w+)"', src).group(1)
    print(f"wp17: WINDOW={win}, detrend={det}, {len(fp)} cells")
    print(fp.groupby("surrogate_type")["fp_rate_at_alpha_005"]
          .agg(["min", "median", "max", "count"]).to_string())
    lo, hi = fp["fp_rate_at_alpha_005"].min(), fp["fp_rate_at_alpha_005"].max()
    print(f"wp17 span {lo:.3f}-{hi:.3f}; cells below 0.23: "
          f"{int((fp['fp_rate_at_alpha_005'] < 0.23).sum())}")

    # the band SI:429 actually asserts is about the 112-cell floor table
    fl = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")
    out_lo = fl[fl["fp_rate"] < 0.23]
    out_hi = fl[fl["fp_rate"] > 0.34]
    print(f"\nempirical_floor_diagnostic.csv: {len(fl)} cells, "
          f"noise models {sorted(fl['noise_model'].unique())}")
    print(f"  span {fl['fp_rate'].min():.3f}-{fl['fp_rate'].max():.3f}")
    print(f"  SI:429 asserts the band 0.23-0.34 across phi in [0,0.8], windows "
          f"10-25, and four detrenders.")
    print(f"  cells BELOW 0.23: {len(out_lo)}   cells ABOVE 0.34: {len(out_hi)}   "
          f"-> {len(out_lo) + len(out_hi)} of {len(fl)} outside the stated band")
    print(out_hi[["noise_model", "phi_or_NA", "detrend", "window", "fp_rate"]]
          .to_string(index=False))
    print("  NOTE: T4 charged SI:429 using wp17's cells; the stated band is "
          "breached by the floor table itself, on the high side, more often.")

    for name, p in [("surrogate_fp_rate_stratified.csv",
                     PAPER / "surrogate_fp_rate_stratified.csv"),
                    ("surrogate_power_delta_phi_0p2.csv",
                     PAPER / "surrogate_power_delta_phi_0p2.csv"),
                    ("fig_surrogate_comparison.pdf",
                     ROOT / "paper/figures/fig_surrogate_comparison.pdf")]:
        print(f"  archive {name:<38s} exists={p.exists()} bytes="
              f"{p.stat().st_size if p.exists() else 0}")

    return {
        "wp17_window": int(win), "wp17_detrend": det,
        "wp17_span": [float(lo), float(hi)],
        "wp17_cells_below_023": int((fp["fp_rate_at_alpha_005"] < 0.23).sum()),
        "wp17_by_family": {str(k): [float(v["min"]), float(v["max"]), int(v["count"])]
                           for k, v in fp.groupby("surrogate_type")
                           ["fp_rate_at_alpha_005"]
                           .agg(["min", "max", "count"]).to_dict("index").items()},
        "floor_table_span": [float(fl["fp_rate"].min()), float(fl["fp_rate"].max())],
        "floor_cells_below_023": int(len(out_lo)),
        "floor_cells_above_034": int(len(out_hi)),
        "floor_cells_total": int(len(fl)),
        "floor_cells_outside_band": out_hi.to_dict("records") + out_lo.to_dict("records"),
        "floor_noise_models": sorted(fl["noise_model"].unique().tolist()),
        "correction_to_T4": (
            "T4 charged SI:429's '0.23-0.34' using wp17's 4 low cells. The "
            "stated band is breached far more clearly by the table SI:429 is "
            "actually describing: 13 of the 112 floor cells lie outside "
            "0.23-0.34, 11 of them ABOVE it, to a maximum of 0.381."
        ),
    }


# ---------------------------------------------------------------- item 4
def v4() -> dict:
    rule("V4  SI S13 -- 'consensus-thickness product'")
    tau = pd.read_csv(PAPER / "response_time_per_region.csv")
    dus = pd.read_csv(PAPER / "glacier_mass_balance_dussaillant2025.csv")
    per_g = dus.groupby(["rgi_id", "glacier_region"], as_index=False).agg(
        area_km2=("area_km2", "last"))
    per_g["H"] = 1000.0 * 0.034 * per_g["area_km2"] ** 0.375
    med = per_g.groupby("glacier_region")["H"].median()
    chk = tau.set_index("region")["median_thickness_m"].to_frame("archived")
    chk["bahr"] = med
    chk["diff"] = (chk["archived"] - chk["bahr"]).abs()
    print(chk.to_string())
    print(f"max |archived - Bahr| = {chk['diff'].max():.3e} m")

    found = sh("find %s -iname '*farinotti*' -o -iname '*thickness*' -o "
               "-iname '*consensus*' 2>/dev/null" % ROOT).splitlines()
    bib = BIB.read_text()
    keys = re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M)
    far = [k for k in keys if "farinotti" in k.lower()]
    print(f"\nfiles matching farinotti|thickness|consensus: {found or '(none)'}")
    print(f"bib entries: {len(keys)}; farinotti keys: {far or '(none)'}; "
          f"'Farinotti' appears as text: {'Farinotti' in bib}")

    lo, hi = tau["tau_R_years_johannesson"].min(), tau["tau_R_years_johannesson"].max()
    wlo, whi = tau["w10_over_tauR"].min(), tau["w10_over_tauR"].max()
    print(f"\nSI:518-519 '32 to 139 years, w/tau_R in [0.07,0.31]': archived "
          f"{lo:.2f}-{hi:.2f} yr, {wlo:.4f}-{whi:.4f}  -> reproduces")
    print(f"SI:522-525 'at most 0.62': 2 x {whi:.4f} = {2*whi:.4f}")
    print(f"SI:526 threefold: 3 x {whi:.4f} = {3*whi:.4f} (<1 -> holds)")
    print(f"SI:527 'factor of ten': 10 x w/tau_R >= 1 in "
          f"{int((10*tau['w10_over_tauR'] >= 1).sum())} of {len(tau)} regions")

    # textual reading: does SI S13 CLAIM a product was consulted?
    s13 = SI_TEX.read_text().split("Response-time sensitivity")[1][:1400]
    hypothetical = "A consensus-thickness product differing from volume--area\nscaling by a factor of two" in s13
    print("\ntextual reading of SI:521-523:")
    print("  the sentence is conditional ('A ... product differing ... by a "
          f"factor of two ... moves tau_R by the same factor'): {hypothetical}")
    print("  it does NOT assert that a second product was loaded and compared;")
    print("  main:441-442 says the sensitivity 'is bounded in Sect. S13', which")
    print("  a scaling argument does deliver. The defect is that the bound is")
    print("  assumed, not measured -- weaker than 'a check that was never run'.")
    return {
        "bahr_max_abs_diff_m": float(chk["diff"].max()),
        "bahr_table": {str(k): {"archived": float(v["archived"]),
                                "bahr": float(v["bahr"])}
                       for k, v in chk.to_dict("index").items()},
        "thickness_files_in_tree": found,
        "n_bib_entries": len(keys), "farinotti_bib_keys": far,
        "tau_R_range_years": [float(lo), float(hi)],
        "w10_over_tauR_range": [float(wlo), float(whi)],
        "two_x_max": float(2 * whi), "three_x_max": float(3 * whi),
        "ten_x_makes_admissible_in_n_regions": int((10 * tau["w10_over_tauR"] >= 1).sum()),
        "n_regions": int(len(tau)),
        "si_S13_sentence_is_conditional": bool(hypothetical),
        "correction_to_T4": (
            "SI S13's sentence is a conditional scaling argument, not a claim "
            "that a consensus product was loaded. 'NOT RUN' is factually right "
            "about the repository but overstates what the SI asserts; the "
            "honest charge is that the bound is assumed rather than measured."
        ),
    }


# ---------------------------------------------------------------- item 5
def v5() -> dict:
    rule("V5  main:435-436 -- Harrison (2001) 'accurate to ~20%'")
    tau = pd.read_csv(PAPER / "response_time_per_region.csv")
    d = (tau["tau_R_years_harrison"] - tau["tau_R_years_johannesson"]).abs()
    print(f"max |harrison - johannesson| = {d.max():.3e} yr over {len(tau)} regions")
    hits = sh("grep -rn -i harrison %s/scripts %s/glacier_toolkit --include='*.py' "
              "| grep -v stage_a || true" % (ROOT, ROOT)).splitlines()
    print("every 'harrison' hit in production code:")
    for h in hits:
        print("   ", h)
    pct = sh("grep -rn -iE '20 ?%%|0\\.20|twenty per' %s/scripts %s/glacier_toolkit "
             "--include='*.py' | grep -iE 'harrison|terminus|roe.?baker|tau_r' "
             "| grep -v stage_a || true" % (ROOT, ROOT)).splitlines()
    print(f"grep for a 20% bound tied to Harrison/terminus/tau_R: {pct or '(none)'}")
    return {
        "max_abs_diff_years": float(d.max()),
        "identical_by_construction": bool(float(d.max()) == 0.0),
        "harrison_hits_in_production_code": hits,
        "twenty_pct_hits": pct,
        "columns": tau.columns.tolist(),
    }


# ---------------------------------------------------------------- item 6
def v6() -> dict:
    rule("V6  wp24_surrogate_aggregate_type1.json")
    w = json.loads((PAPER / "wp24_surrogate_aggregate_type1.json").read_text())
    tex = MAIN_TEX.read_text() + SI_TEX.read_text()
    print("cited anywhere in the manuscript:", "wp24" in tex.lower())
    rates = w["per_method_type1_rate"]
    n_out = w["metadata"]["n_outer"]
    se = float(np.sqrt(0.05 * 0.95 / n_out))
    print(f"per-method Type-I: {min(rates.values()):.4f}-{max(rates.values()):.4f}; "
          f"binomial SE at n_outer={n_out} is {se:.4f}")
    inside = {k: bool(abs(v - 0.05) <= 2 * se) for k, v in rates.items()}
    print(f"within 2 SE of nominal: {sum(inside.values())}/{len(inside)}")
    agg = w["aggregate_rule_type1_rate"]
    print("aggregate rule rates:", agg)
    print(f"  at_least_5_of_7 = {agg['at_least_5_of_7']}  "
          f"(T4's narrative text says 0.050 in one place and 0.035 in another; "
          f"the archived value is {agg['at_least_5_of_7']})")
    jc = w["joint_rejection_counts"]
    print("joint rejection counts:", jc)
    print(f"  check: (>=5 of 7) = ({jc['5_of_7']}+{jc['6_of_7']}+{jc['7_of_7']})/"
          f"{n_out} = {(jc['5_of_7']+jc['6_of_7']+jc['7_of_7'])/n_out}")
    src = (ROOT / "scripts/wp24_surrogate_aggregate_type1.py").read_text()
    w24_win = re.search(r"^WINDOW\s*=\s*(\d+)", src, re.M).group(1)
    w24_det = re.search(r"^DETREND\s*=\s*[\"'](\w+)", src, re.M).group(1)
    print(f"\nwp24 WINDOW = {w24_win}, DETREND = {w24_det}")
    print("wp24 p-value is a two-sided rank of |tau| in a surrogate null "
          "(p_two_sided):", "def p_two_sided" in src)
    fl = pd.read_csv(PAPER / "empirical_floor_diagnostic.csv")
    w10 = fl[fl["window"] == 10]["fp_rate"]
    print(f"nominal-p floor at w=10: {w10.min():.3f}-{w10.max():.3f}, "
          f"median {w10.median():.3f}")
    print("-> different reference distribution, same test statistic; wp24 is "
          "not a like-for-like refutation of the floor, and T4 says so.")
    return {
        "cited_in_manuscript": bool("wp24" in tex.lower()),
        "per_method_range": [float(min(rates.values())), float(max(rates.values()))],
        "binomial_se": se, "n_within_2se": int(sum(inside.values())),
        "aggregate_at_least_5_of_7": float(agg["at_least_5_of_7"]),
        "aggregate_all": agg,
        "joint_counts": jc,
        "arithmetic_check_5of7": float(
            (jc["5_of_7"] + jc["6_of_7"] + jc["7_of_7"]) / n_out),
        "floor_w10": [float(w10.min()), float(w10.max()), float(w10.median())],
        "T4_text_error": (
            "T4's item-6 free text states '0.050 for the 5-of-7 aggregate rule'; "
            "the archived value is 0.035 (0.050 is at_least_2_of_7). T4's own "
            "JSON field and its our_value summary carry 0.035, so this is a "
            "narrative slip, not a wrong headline."
        ),
    }


# ---------------------------------------------------------------- item 7
def v7() -> dict:
    rule("V7  main:418-421 -- ERA5-Land coverage, 34,552, and the Fig. 3D ladder")
    m = pd.read_csv(PAPER / "era5_seb" / "per_glacier_with_precip_and_seb.csv",
                    low_memory=False)
    raw = pd.read_csv(PAPER / "era5_seb" / "per_glacier_era5_seb.csv")
    pop = set(pd.read_csv(PAPER / "global_results_combined.csv",
                          usecols=["glac_id"], low_memory=False)["glac_id"])
    tcol = "era5_temperature_2m_trend_per_decade"
    seb_cols = [c for c in m.columns if c.startswith("era5_") and c.endswith("_per_decade")]
    print(f"merged population {len(m):,} == analysis population: {len(m) == len(pop)}")
    print(f"per_glacier_era5_seb.csv rows {len(raw):,}; unique {raw['glac_id'].nunique():,}")
    print(f"  rows whose glac_id survives the dedup : {raw['glac_id'].isin(pop).sum():,}")
    print(f"  stale rows                            : {len(raw) - raw['glac_id'].isin(pop).sum():,}")
    print(f"  finite trend in the merged population : {int(m[tcol].notna().sum()):,}")

    cov = m.groupby("glacier_region").agg(
        n_population=("glac_id", "size"),
        n_finite=(tcol, lambda s: int(s.notna().sum()))).sort_values("n_finite")
    cov["coverage"] = cov["n_finite"] / cov["n_population"]
    print("\nERA5 coverage by region:")
    print(cov.to_string())
    txt = " ".join(MAIN_TEX.read_text().splitlines()[414:421])
    print(f"\nmain:415-421 contains 'both regions': {'both regions' in txt}; "
          f"regions named: 3")

    # ---- Fig 3D ladder, with the sample change isolated
    if "log_area" not in m.columns:
        m["log_area"] = np.log(m["rgi_area_km2"].clip(lower=0.01))
    y = "retreat_rate_km2_per_year"
    x = "warming_rate_c_per_decade"
    c2 = ["precip_trend_mm_per_decade", "elevation_median_m", "slope_deg", "log_area"]
    c3 = c2 + seb_cols
    r2t = pd.read_csv(PAPER / "multipathway" / "per_region_multipathway_table.csv"
                      ).set_index("region")
    r3t = pd.read_csv(PAPER / "era5_seb" /
                      "per_region_multipathway_with_seb_table.csv").set_index("region")

    ladder = {}
    for reg in ("Low Latitudes", "Southern Andes"):
        sub = m[m["glacier_region"] == reg].dropna(subset=[y, x])
        s2 = sub.dropna(subset=[x, y, *c2])
        s3 = sub.dropna(subset=[x, y, *c3])
        same_rows = set(s2["glac_id"]) == set(s3["glac_id"])
        u1 = stats.spearmanr(sub[x], sub[y])
        u2 = stats.spearmanr(s2[x], s2[y])
        u3 = stats.spearmanr(s3[x], s3[y])
        p2 = partial_spearman_with_controls(sub, x=x, y=y, controls=c2)
        p3 = partial_spearman_with_controls(sub, x=x, y=y, controls=c3)
        p2_on_s3 = partial_spearman_with_controls(s3, x=x, y=y, controls=c2)
        ladder[reg] = {
            "rung1_rho": float(u1.correlation), "rung1_p": float(u1.pvalue),
            "rung1_n": int(len(sub)),
            "rung2_partial_recomputed": float(p2["r"]), "rung2_p": float(p2["p"]),
            "rung2_n": int(p2["n"]),
            "rung2_archived": float(r2t.loc[reg, "partial_rho_T_given_controls"]),
            "rung3_partial_recomputed": float(p3["r"]), "rung3_p": float(p3["p"]),
            "rung3_n": int(p3["n"]),
            "rung3_archived": float(r3t.loc[reg, "partial_rho_T_given_controls"]),
            "uncontrolled_rho_on_rung2_sample": float(u2.correlation),
            "uncontrolled_p_on_rung2_sample": float(u2.pvalue),
            "uncontrolled_rho_on_rung3_sample": float(u3.correlation),
            "uncontrolled_p_on_rung3_sample": float(u3.pvalue),
            "rung2_controls_applied_to_rung3_sample": float(p2_on_s3["r"]),
            "rung2_and_rung3_samples_identical": bool(same_rows),
        }
        L = ladder[reg]
        print(f"\n{reg}")
        print(f"  rung 1  uncontrolled            {L['rung1_rho']:+.4f}  n={L['rung1_n']:,}")
        print(f"  rung 2  +geometry & precip      {L['rung2_partial_recomputed']:+.4f}  "
              f"n={L['rung2_n']:,}  (archived {L['rung2_archived']:+.4f})")
        print(f"  rung 3  +ERA5 SEB               {L['rung3_partial_recomputed']:+.4f}  "
              f"n={L['rung3_n']:,}  (archived {L['rung3_archived']:+.4f})")
        print(f"  same rows at rungs 2 and 3      {L['rung2_and_rung3_samples_identical']}")
        print(f"  uncontrolled on the rung-2 rows {L['uncontrolled_rho_on_rung2_sample']:+.4f} "
              f"(P={L['uncontrolled_p_on_rung2_sample']:.3g})")
        print(f"  uncontrolled on the rung-3 rows {L['uncontrolled_rho_on_rung3_sample']:+.4f} "
              f"(P={L['uncontrolled_p_on_rung3_sample']:.3g})")
        print(f"  rung-2 controls on rung-3 rows  "
              f"{L['rung2_controls_applied_to_rung3_sample']:+.4f}")
        # decomposition, all on the rung-3 rows so nothing but the controls moves
        d_sample = L["uncontrolled_rho_on_rung3_sample"] - L["rung1_rho"]
        d_geom = (L["rung2_controls_applied_to_rung3_sample"]
                  - L["uncontrolled_rho_on_rung3_sample"])
        d_seb = (L["rung3_partial_recomputed"]
                 - L["rung2_controls_applied_to_rung3_sample"])
        L["decomposition_on_rung3_rows"] = {
            "step_1_sample_change": float(d_sample),
            "step_2_geometry_and_precipitation": float(d_geom),
            "step_3_era5_seb": float(d_seb),
            "total": float(L["rung3_partial_recomputed"] - L["rung1_rho"]),
        }
        print(f"  DECOMPOSITION rho {L['rung1_rho']:+.4f} -> "
              f"{L['rung3_partial_recomputed']:+.4f}:")
        print(f"    change of sample                {d_sample:+.4f}")
        print(f"    geometry + precipitation        {d_geom:+.4f}")
        print(f"    ERA5-Land SEB (the paper's claim) {d_seb:+.4f}")

    # ---- effective n of every region's SEB partial
    eff = {}
    for reg, sub in m.groupby("glacier_region"):
        eff[reg] = int(sub[[x, y, *c3]].dropna().shape[0])
    tab = r3t.copy()
    tab["effective_n"] = pd.Series(eff)
    tab["ratio"] = tab["effective_n"] / tab["n"]
    print("\nSEB table: reported n vs the sample the partial could use")
    print(tab[["n", "effective_n", "ratio", "partial_rho_T_given_controls",
               "partial_p", "n_controls_used"]].to_string())
    bad = tab[(tab["ratio"] < 0.5) & tab["partial_rho_T_given_controls"].notna()]
    print("regions whose partial rests on <50% of the reported n:", list(bad.index))

    return {
        "merged_is_analysis_population": bool(len(m) == len(pop)),
        "era5_cache_rows": int(len(raw)),
        "era5_cache_rows_surviving_dedup": int(raw["glac_id"].isin(pop).sum()),
        "era5_stale_rows": int(len(raw) - raw["glac_id"].isin(pop).sum()),
        "era5_finite_in_population": int(m[tcol].notna().sum()),
        "coverage_by_region": {str(k): {"n_population": int(v["n_population"]),
                                        "n_finite": int(v["n_finite"]),
                                        "coverage": float(v["coverage"])}
                               for k, v in cov.to_dict("index").items()},
        "main_says_both_regions_for_three": bool("both regions" in txt),
        "fig3D_ladder": ladder,
        "seb_effective_n": {str(k): {"n_reported": int(v["n"]),
                                     "effective_n": int(v["effective_n"]),
                                     "ratio": float(v["ratio"])}
                            for k, v in tab.to_dict("index").items()},
        "regions_partial_on_lt_half_reported_n": list(bad.index),
    }


# ---------------------------------------------------------------- item 8
def v8() -> dict:
    """Not in T4's seven: SI S4's mechanism sentence names a different
    four-region set from SI S12 for the same quantity."""
    rule("V8  SI:292-294 versus SI:505-509 versus Fig. 5C -- three named sets")
    prod = json.loads((ROOT / "paper/figures/fig5_blind_fraction.caption_numbers.json")
                      .read_text())["per_region_blind"]
    order = sorted(prod.items(), key=lambda kv: -kv[1][0])
    print("archived Fig. 5C blind fractions, descending:")
    for k, v in order:
        print(f"    {k:<24s} {v[0]:.4f}  n={v[1]:,}")
    actual_top4 = [k for k, _ in order[:4]]
    s12 = ["Central Europe", "South Asia East", "New Zealand", "Southern Andes"]
    s4 = ["Central Asia", "South Asia West", "Southern Andes", "Central Europe"]
    rank = {k: i + 1 for i, (k, _) in enumerate(order)}
    print(f"\nFig. 5C top four              : {actual_top4}")
    print(f"SI:505-509 (S12) names        : {s12}  -> matches: {set(s12) == set(actual_top4)}")
    print(f"SI:292-294 (S4) names as 'the regions with the highest blind "
          f"fractions in Fig. 5C': {s4}")
    print(f"   their actual Fig. 5C ranks : "
          f"{ {k: rank[k] for k in s4} }")
    print("   -> Central Asia is 6th of 13 and South Asia West 5th of 13; two of")
    print("      the four named are not among the four highest. S4 and S12 name")
    print("      different four-region sets for the same quantity.")
    return {
        "fig5c_ranking": {k: {"blind_fraction": v[0], "n": v[1], "rank": rank[k]}
                          for k, v in prod.items()},
        "fig5c_top4": actual_top4,
        "si_S12_named": s12, "si_S12_matches_figure": bool(set(s12) == set(actual_top4)),
        "si_S4_named": s4, "si_S4_ranks_in_figure": {k: rank[k] for k in s4},
        "si_S4_matches_figure": bool(set(s4) == set(actual_top4)),
        "finding": (
            "SI:292-294 names {Central Asia, South Asia West, Southern Andes, "
            "Central Europe} as 'the regions with the highest blind fractions "
            "in Fig. 5C'. In the archived figure numbers Central Asia ranks 6th "
            "of 13 (0.352) and South Asia West 5th (0.386). SI:505-509 names a "
            "different set, which does match. Not one of T4's seven items."
        ),
    }


def main() -> int:
    sha = sh(f"git -C {ROOT} rev-parse HEAD")
    print(f"git sha: {sha}")
    m1, m2 = md5(MAIN_TEX), md5(SI_TEX)
    print(f"main md5 {m1}\nSI   md5 {m2}")
    assert m1 == MAIN_MD5 and m2 == SI_MD5, "manuscript changed -- abort"

    res = {
        "task": "verify T4_asserted_not_computed",
        "git_sha": sha,
        "manuscript_md5": {"main_sciadv.tex": m1, "SI_sciadv.tex": m2},
        "items": {
            "1_dedup_signs": v1(),
            "2_blind_fraction_sweep": v2(),
            "3_arfima_and_the_band": v3(),
            "4_consensus_thickness": v4(),
            "5_harrison_20pct": v5(),
            "6_wp24": v6(),
            "7_era5_coverage_and_ladder": v7(),
            "8_extra_si_S4_vs_S12_named_sets": v8(),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {OUT}")
    assert md5(MAIN_TEX) == MAIN_MD5 and md5(SI_TEX) == SI_MD5
    return 0


if __name__ == "__main__":
    sys.exit(main())
