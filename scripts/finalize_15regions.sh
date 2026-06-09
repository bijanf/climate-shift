#!/bin/bash
# Finalize phase only: refit, NC-paper analysis, multipathway, sign-flip,
# ERA5 SEB/albedo, feedback tests, figure regen.
# Assumes all 15 region results CSVs already exist (Regions 1, 3, 4, 5, 6,
# 7, 8, 11, 12, 13, 14, 15, 16, 17, 18).
#
# Usage:
#   nohup bash scripts/finalize_15regions.sh > /tmp/finalize15_master.log 2>&1 &
#   disown

set -uo pipefail
cd "$(dirname "$0")/.."

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "==== FINALIZE PHASE (15 regions) ===="

log "Step 1/7: coverage-filter refit"
python3 -m glacier_toolkit.pipelines.refit_with_coverage_filter \
    > /tmp/finalize15_refit.log 2>&1 || log "  refit failed"

log "Step 2/7: NC paper analysis"
python3 -m glacier_toolkit.pipelines.run_nc_paper \
    > /tmp/finalize15_nc_paper.log 2>&1 || log "  nc-paper failed"

log "Step 3/7: multipathway analysis"
python3 -m glacier_toolkit.pipelines.run_multipathway_analysis \
    > /tmp/finalize15_multipath.log 2>&1 || log "  multipathway failed"

log "Step 4/7: Hugonnet sign-flip validation"
python3 -m glacier_toolkit.pipelines.run_sign_flip_validation \
    > /tmp/finalize15_signflip.log 2>&1 || log "  sign-flip failed"

log "Step 5/7: ERA5 SEB resume"
python3 -m glacier_toolkit.pipelines.run_era5_seb_analysis \
    > /tmp/finalize15_era5seb.log 2>&1 || log "  era5-seb failed"

log "Step 6/7: ERA5 albedo + feedback tests"
python3 -u scripts/extract_era5_albedo.py \
    > /tmp/finalize15_era5alb.log 2>&1 || log "  era5-albedo failed"
python3 -u scripts/test_albedo_feedback.py \
    > /tmp/finalize15_feedback.log 2>&1 || log "  feedback tests failed"

log "Step 7/7: regenerate hero + trajectory figures"
python3 scripts/make_fig_hero.py \
    > /tmp/finalize15_hero.log 2>&1 || log "  hero figure failed"
python3 scripts/make_fig_trajectories.py \
    > /tmp/finalize15_traj.log 2>&1 || log "  trajectories failed"


log "==== DONE: 15 RGI regions ===="
