#!/usr/bin/env bash
#
# Full re-run after the canonical-index deduplication and region relabelling.
#
# Stages follow the dependency graph: each block only reads tables produced by
# earlier blocks. Scripts are run individually and failures are recorded rather
# than aborting the run, so one broken work package does not cost the whole
# 6-12 h pass. Check rerun_after_dedup.status at the end.
#
# S0 (canonical index), S1 (refit), S2a (Hugonnet) and S3 (per-glacier CSD) are
# assumed already done; pass --from-scratch to redo them.
#
# Usage:
#   bash scripts/rerun_after_dedup.sh [--from-scratch]

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}"

STATUS="${REPO_ROOT}/rerun_after_dedup.status"
: > "${STATUS}"

run() {
    local label="$1"; shift
    local t0 t1
    t0=$(date +%s)
    printf '\n=========== %s ===========\n' "${label}"
    if "$@"; then
        t1=$(date +%s)
        printf 'OK    %-46s %5ds\n' "${label}" "$((t1 - t0))" >> "${STATUS}"
    else
        t1=$(date +%s)
        printf 'FAIL  %-46s %5ds\n' "${label}" "$((t1 - t0))" >> "${STATUS}"
    fi
}

py()  { run "$1" python3 "scripts/$1.py" "${@:2}"; }
mod() { run "$1" python3 -m "glacier_toolkit.pipelines.$1" "${@:2}"; }

if [[ "${1:-}" == "--from-scratch" ]]; then
    run canonical_index python3 -m glacier_toolkit.canonical --build
    mod refit_with_coverage_filter
    run hugonnet_cross_validation python3 -c \
        "from glacier_toolkit.validate.hugonnet_validation import run_hugonnet_cross_validation as f; f()"
    py compute_glacier_climate_csd
fi

# ── S2b: sign-flip validation (depends on the combined table) ───────────────
mod run_sign_flip_validation

# ── S4: everything that reads glacier_resilience_metrics.csv ────────────────
py wp4_pettitt_l5sensitivity
py wp5_spatial_coherence
py wp7_committed_loss
py analyze_bimodality_regimes
py wp8_hugonnet_walltowall
py wp10_power_analysis
py wp14_permutation_regions
py wp16_synth_pettitt_injection
py wp26_neighbor_concordance
py make_fig_retreat_distribution

# ── S5: the (delta-T, A_rel) master table ───────────────────────────────────
run zfold_master python3 -c \
    "from glacier_toolkit.analyze import zfold; zfold.build_master_table()"

# ── S6: mass-balance chain ──────────────────────────────────────────────────
py fetch_dussaillant2025
py wp25_per_region_mass_loss
py wp8_dual_metric_csd
py wp9_objective_classification
py wp11_mass_csd_robustness
py wp12_fisher_z_dualmetric
py wp13_per_family_bh_fdr
py wp18_mass_csd_robustness_tropical_andes
py wp20_response_time_per_region
py wp21_wgms_only_tropical_andes_ar1
py wp22_hugonnet_raw_epoch_andes
py wp23_fisher_z_ess_deflated

# ── S7: climate pathways ────────────────────────────────────────────────────
mod run_multipathway_analysis
mod run_era5_seb_analysis
py test_albedo_feedback

# ── S8: synthetic diagnostics (independent of the dedup, re-run for provenance)
py wp17_arfima_thresholdar_surrogates
py wp19_pipeline_floor_diagnostic
py wp24_surrogate_aggregate_type1

printf '\n=========== SUMMARY ===========\n'
cat "${STATUS}"
printf '\nfailures: %s\n' "$(grep -c '^FAIL' "${STATUS}" || true)"
