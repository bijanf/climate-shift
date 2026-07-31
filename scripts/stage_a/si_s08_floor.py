#!/usr/bin/env python
"""SI Sect. S8 — every derived number quoted in the false-positive-floor section.

This script does not run any new Monte Carlo.  It reads the four archived
primary sources and derives the summary statistics that appear in the SI
text and tables, so that each one is traceable to a file rather than to a
hand calculation:

  glacier_outputs/paper/empirical_floor_diagnostic.csv          (112 cells, wp19)
  glacier_outputs/paper/empirical_floor_diagnostic_summary.json (wp19 "production")
  glacier_outputs/paper/surrogate_fp_rate_stratified.csv        (20 cells, wp17)
  glacier_outputs/paper/wp24_surrogate_aggregate_type1.json     (wp24)
  glacier_outputs/stage_a/t8_floor_mechanism.json               (T8 mechanism)

The one thing it does compute directly is the number of rolling windows K
that the production ``rolling_ar1`` returns for a 40-year record at each of
the four sweep windows, because the w = 25 behaviour in the grid cannot be
read without it.

Writes glacier_outputs/stage_a/si_s08_floor.json and a LaTeX table body for
the 112-cell grid.  Read-only with respect to every other output.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path("/home/bijanf/Documents/climate_shift")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from glacier_toolkit.analyze.resilience import rolling_ar1  # noqa: E402

PAPER = PROJECT_ROOT / "glacier_outputs" / "paper"
STAGE_A = PROJECT_ROOT / "glacier_outputs" / "stage_a"
OUT_JSON = STAGE_A / "si_s08_floor.json"

NOISE_ORDER = [
    ("iid_gaussian", "NA"),
    ("iid_lognormal", "NA"),
    ("ar1", "0.0"),
    ("ar1", "0.2"),
    ("ar1", "0.4"),
    ("ar1", "0.6"),
    ("ar1", "0.8"),
]
NOISE_LABEL = {
    ("iid_gaussian", "NA"): r"iid Gaussian",
    ("iid_lognormal", "NA"): r"iid lognormal",
    ("ar1", "0.0"): r"AR(1) $\phi = 0.0$",
    ("ar1", "0.2"): r"AR(1) $\phi = 0.2$",
    ("ar1", "0.4"): r"AR(1) $\phi = 0.4$",
    ("ar1", "0.6"): r"AR(1) $\phi = 0.6$",
    ("ar1", "0.8"): r"AR(1) $\phi = 0.8$",
}
DET_ORDER = ["linear", "poly2", "poly3", "loess"]
DET_LABEL = {"linear": "linear", "poly2": "poly-2", "poly3": "poly-3", "loess": "LOESS"}
WIN_ORDER = [10, 15, 20, 25]


def main() -> int:
    sha = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    out: dict = {"item": "SI S8", "git_sha": sha, "script": str(Path(__file__).resolve())}

    # ── 1. the 112-cell grid ───────────────────────────────────────────
    rows = list(csv.DictReader(open(PAPER / "empirical_floor_diagnostic.csv")))
    for r in rows:
        r["fp"] = float(r["fp_rate"])
        r["se"] = float(r["fp_se"])
        r["w"] = int(r["window"])
    fps = [r["fp"] for r in rows]
    cell = {(r["noise_model"], r["phi_or_NA"], r["detrend"], r["w"]): r for r in rows}

    def _id(r):
        return dict(noise=r["noise_model"], phi=r["phi_or_NA"], detrend=r["detrend"], window=r["w"])

    grid = dict(
        n_cells=len(rows),
        n_reps_per_cell=sorted({int(r["n_reps"]) for r in rows}),
        record_length_years=sorted({int(r["n"]) for r in rows}),
        fp_min=min(fps),
        fp_max=max(fps),
        fp_min_cell=_id(min(rows, key=lambda r: r["fp"])),
        fp_max_cell=_id(max(rows, key=lambda r: r["fp"])),
        fp_se_min=min(r["se"] for r in rows),
        fp_se_max=max(r["se"] for r in rows),
        by_window={},
        by_detrend={},
        by_noise={},
    )
    for w in WIN_ORDER:
        s = [r["fp"] for r in rows if r["w"] == w]
        grid["by_window"][str(w)] = dict(
            n=len(s), median=st.median(s), mean=sum(s) / len(s), min=min(s), max=max(s)
        )
    for d in DET_ORDER:
        s = [r["fp"] for r in rows if r["detrend"] == d]
        grid["by_detrend"][d] = dict(n=len(s), median=st.median(s), min=min(s), max=max(s))
    for nm in NOISE_ORDER:
        s = [r["fp"] for r in rows if (r["noise_model"], r["phi_or_NA"]) == nm]
        key = nm[0] if nm[1] == "NA" else f"{nm[0]}_phi{nm[1]}"
        grid["by_noise"][key] = dict(n=len(s), median=st.median(s), min=min(s), max=max(s))

    # separation of the w = 10 and w = 15 blocks
    w10 = [r for r in rows if r["w"] == 10]
    w15 = [r for r in rows if r["w"] == 15]
    exceptions = [r for r in w10 if r["fp"] >= min(x["fp"] for x in w15)]
    grid["w10_vs_w15"] = dict(
        n_w10_cells_below_all_w15=len(w10) - len(exceptions),
        n_w10_cells=len(w10),
        exception_cells=[dict(_id(r), fp=r["fp"]) for r in exceptions],
        w15_cells_undercut=[
            dict(_id(r), fp=r["fp"])
            for r in w15
            if r["fp"] <= max(x["fp"] for x in exceptions)
        ]
        if exceptions
        else [],
        max_w10=max(r["fp"] for r in w10),
        min_w15=min(r["fp"] for r in w15),
    )

    # noise-colour invariance at the production window
    lin10 = [(NOISE_LABEL[(r["noise_model"], r["phi_or_NA"])], r["fp"]) for r in rows
             if r["w"] == 10 and r["detrend"] == "linear"]
    ar_lin10 = [r["fp"] for r in rows
                if r["w"] == 10 and r["detrend"] == "linear" and r["noise_model"] == "ar1"]
    grid["noise_colour_invariance_w10_linear"] = dict(
        cells=lin10,
        all_seven_range=[min(v for _, v in lin10), max(v for _, v in lin10)],
        ar1_phi0_to_0p8_range=[min(ar_lin10), max(ar_lin10)],
    )

    # the production (w = 10) cells the corrected text quotes
    ar_poly2_w10 = [r["fp"] for r in rows
                    if r["w"] == 10 and r["detrend"] == "poly2" and r["noise_model"] == "ar1"]
    grid["production_w10"] = dict(
        iid_gaussian_linear=cell[("iid_gaussian", "NA", "linear", 10)]["fp"],
        iid_gaussian_poly2=cell[("iid_gaussian", "NA", "poly2", 10)]["fp"],
        ar1_poly2_range_phi0_to_0p8=[min(ar_poly2_w10), max(ar_poly2_w10)],
        all_28_cells_range=[min(r["fp"] for r in w10), max(r["fp"] for r in w10)],
    )
    # the w = 15 cells the OLD text quoted as production
    wp19_summary = json.loads((PAPER / "empirical_floor_diagnostic_summary.json").read_text())
    grid["old_production_w15"] = dict(
        wp19_summary_production_fp_rate=wp19_summary["production_fp_rate"],
        wp19_summary_production_AR1_fp_rate=wp19_summary["production_AR1_fp_rate"],
        matched_grid_cell_iid_gaussian_poly2_w15=cell[("iid_gaussian", "NA", "poly2", 15)]["fp"],
        matched_grid_cell_ar1_phi0p4_poly2_w15=cell[("ar1", "0.4", "poly2", 15)]["fp"],
        wp19_interpretation=wp19_summary["interpretation"],
    )
    out["grid_112"] = grid

    # ── 2. how many rolling windows a 40-year record yields ────────────
    rng = np.random.default_rng(0)
    x = rng.standard_normal(40)
    k_by_window = {}
    for w in WIN_ORDER:
        _, vals = rolling_ar1(x, window=w, step=1)
        k_by_window[str(w)] = int(np.sum(np.isfinite(vals)))
    out["n_indicator_windows_at_n40"] = k_by_window

    # ── 3. the rejection rule and its nominal reference ────────────────
    t8 = json.loads((STAGE_A / "t8_floor_mechanism.json").read_text())
    out["rejection_rule"] = dict(
        rule=t8["config"]["rejection_rule"],
        alpha=t8["config"]["alpha"],
        nominal_rate_for_this_rule=t8["config"]["nominal_rate_for_this_rule"],
        source="glacier_toolkit/analyze/resilience_mass.py:345",
    )
    out["t8_fidelity"] = t8["fidelity"]

    # ── 4. T8 record-length sweep (E1) ─────────────────────────────────
    def slim(r):
        return dict(
            n_years=r["n_years"],
            noise=r["noise_model"],
            phi=r["phi"],
            step=r["step"],
            K=r["n_windows"],
            fp=r["fp_rate"],
            fp_se=r["fp_se"],
            tau_var_inflation=r["tau_var_inflation"],
            indicator_lag1_ac=r["indicator_lag1_ac_mean"],
        )

    out["E1_record_length"] = [slim(r) for r in t8["E1_record_length"]]
    out["E2a_step_fixed_N"] = [slim(r) for r in t8["E2a_step_fixed_N"]]
    out["E2b_step_fixed_K30"] = [slim(r) for r in t8["E2b_step_fixed_K"]]
    out["E3a_no_rolling"] = t8["E3a_no_rolling"]
    out["E4_synthesis"] = t8["E4_synthesis"]
    out["headline_contrasts"] = t8["headline_contrasts"]

    ac = [r["indicator_lag1_ac_mean"] for r in t8["E1_record_length"]]
    out["E1_indicator_lag1_ac_range"] = [min(ac), max(ac)]
    vi = [r["tau_var_inflation"] for r in t8["E1_record_length"]]
    out["E1_tau_var_inflation_range"] = [min(vi), max(vi)]
    exc = []
    for k, v in t8["E4_synthesis"].items():
        for f in ("excess_removed_by_disjointing_at_N640", "excess_removed_by_disjointing_at_fixed_K30"):
            if f in v:
                exc.append(v[f])
    out["excess_removed_by_disjointing_range"] = [min(exc), max(exc)]
    hom = [v["homogeneity_p"] for v in t8["E4_synthesis"].values()]
    out["E1_homogeneity_p_range"] = [min(hom), max(hom)]
    span = [v["fp_span_over_16x_record"] for v in t8["E4_synthesis"].values()]
    out["E1_fp_span_max_over_16x_record"] = max(span)

    # ── 5. wp17 stronger nulls ─────────────────────────────────────────
    w17 = list(csv.DictReader(open(PAPER / "surrogate_fp_rate_stratified.csv")))
    for r in w17:
        r["fp"] = float(r["fp_rate_at_alpha_005"])
        r["n_years"] = int(r["n_years"])
    fam = {}
    for f in ("AR1", "ARFIMA", "TAR1"):
        s = [r["fp"] for r in w17 if r["surrogate_type"] == f]
        fam[f] = dict(n=len(s), median=st.median(s), min=min(s), max=max(s))
    byn = {}
    for n in sorted({r["n_years"] for r in w17}):
        s = [r["fp"] for r in w17 if r["n_years"] == n]
        byn[str(n)] = dict(n=len(s), median=st.median(s), min=min(s), max=max(s))
    out["wp17"] = dict(
        n_cells=len(w17),
        n_reps_per_cell=sorted({int(r["n_reps"]) for r in w17}),
        window="fixed at 10, poly-2 detrend",
        overall_range=[min(r["fp"] for r in w17), max(r["fp"] for r in w17)],
        by_family=fam,
        by_record_length=byn,
        cells_below_old_SI_lower_bound_0p23=[
            dict(family=r["surrogate_type"], params=r["parameters_json"], n_years=r["n_years"], fp=r["fp"])
            for r in w17
            if r["fp"] < 0.23
        ],
    )

    # ── 6. wp24 ────────────────────────────────────────────────────────
    w24 = json.loads((PAPER / "wp24_surrogate_aggregate_type1.json").read_text())
    per = w24["per_method_type1_rate"]
    n_outer = w24["n_trajectories_used"]
    se_nominal = float(np.sqrt(0.05 * 0.95 / n_outer))
    out["wp24"] = dict(
        metadata=w24["metadata"],
        per_method_type1_rate=per,
        per_method_range=[min(per.values()), max(per.values())],
        binomial_se_at_nominal_0p05=se_nominal,
        n_methods_within_2se_of_nominal=sum(1 for v in per.values() if abs(v - 0.05) <= 2 * se_nominal),
        n_methods=len(per),
        aggregate_rule_type1_rate=w24["aggregate_rule_type1_rate"],
        joint_rejection_counts=w24["joint_rejection_counts"],
        n_trajectories_used=n_outer,
    )

    # ── 7. LaTeX body for the 112-cell table ───────────────────────────
    lines = []
    for nm in NOISE_ORDER:
        for j, d in enumerate(DET_ORDER):
            lab = NOISE_LABEL[nm] if j == 0 else ""
            vals = " & ".join(f"{cell[(nm[0], nm[1], d, w)]['fp']:.3f}" for w in WIN_ORDER)
            lines.append(f"{lab} & {DET_LABEL[d]} & {vals} \\\\")
        if nm != NOISE_ORDER[-1]:
            lines.append(r"\addlinespace")
    med = " & ".join(f"{grid['by_window'][str(w)]['median']:.4f}" for w in WIN_ORDER)
    kk = " & ".join(str(k_by_window[str(w)]) for w in WIN_ORDER)
    lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{2}}{{l}}{{\emph{{median over the 28 cells}}}} & {med} \\")
    lines.append(rf"\multicolumn{{2}}{{l}}{{\emph{{rolling windows $K$ per replicate}}}} & {kk} \\")
    body = "\n".join(lines)
    (PROJECT_ROOT / "glacier_outputs" / "stage_a" / "si_s08_floor_table.tex.txt").write_text(body + "\n")
    out["latex_table_body_file"] = "glacier_outputs/stage_a/si_s08_floor_table.tex.txt"

    OUT_JSON.write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: v for k, v in out.items() if k not in ("E1_record_length", "E2a_step_fixed_N", "E2b_step_fixed_K30")}, indent=2, default=float))
    print(f"\n[si_s08] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
