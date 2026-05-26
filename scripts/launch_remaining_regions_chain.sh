#!/bin/bash
# Sequential extraction of the four remaining missing RGI regions:
# Alaska (#1), Greenland Periphery (#5), Arctic Canada North (#3), Arctic
# Canada South (#4).  Runs with the patched landsat_batch.py timeout —
# any GEE hang now becomes a 5-min batch failure rather than a multi-hour
# stall.  After all four extractions, runs the full NC-paper finalize chain.
#
# Usage:
#   nohup bash scripts/launch_remaining_regions_chain.sh \
#       > /tmp/remaining_chain_master.log 2>&1 &
#   disown

set -uo pipefail
cd "$(dirname "$0")/.."

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── Extraction phase ─────────────────────────────────────────────
log "==== EXTRACTION PHASE (regions 1, 5, 3, 4) ===="

log "Starting Region 1 (Alaska — resume from cache)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 1 \
    >> /tmp/region_1_v2.log 2>&1 || log "  region 1 finished with errors (continuing)"

log "Starting Region 5 (Greenland Periphery — fresh)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 5 \
    >> /tmp/region_5_v2.log 2>&1 || log "  region 5 finished with errors (continuing)"

log "Starting Region 3 (Arctic Canada North — resume)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 3 \
    >> /tmp/region_3_v2.log 2>&1 || log "  region 3 finished with errors (continuing)"

log "Starting Region 4 (Arctic Canada South — fresh)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 4 \
    >> /tmp/region_4_v2.log 2>&1 || log "  region 4 finished with errors (continuing)"

# ── Finalize phase ───────────────────────────────────────────────
log "==== FINALIZE PHASE ===="

log "Step 1/8: coverage-filter refit"
python3 -m glacier_toolkit.pipelines.refit_with_coverage_filter \
    >> /tmp/finalize_refit_v2.log 2>&1 || log "  refit failed"

log "Step 2/8: NC paper analysis"
python3 -m glacier_toolkit.pipelines.run_nc_paper \
    >> /tmp/finalize_nc_paper_v2.log 2>&1 || log "  nc-paper failed"

log "Step 3/8: multipathway analysis"
python3 -m glacier_toolkit.pipelines.run_multipathway_analysis \
    >> /tmp/finalize_multipath_v2.log 2>&1 || log "  multipathway failed"

log "Step 4/8: Hugonnet sign-flip validation"
python3 -m glacier_toolkit.pipelines.run_sign_flip_validation \
    >> /tmp/finalize_signflip_v2.log 2>&1 || log "  sign-flip failed"

log "Step 5/8: ERA5 SEB resume (extracts only new glaciers)"
python3 -m glacier_toolkit.pipelines.run_era5_seb_analysis \
    >> /tmp/finalize_era5seb_v2.log 2>&1 || log "  era5-seb failed"

log "Step 6/8: ERA5 albedo resume + feedback tests"
python3 -u scripts/extract_era5_albedo.py \
    >> /tmp/finalize_era5alb_v2.log 2>&1 || log "  era5-albedo failed"
python3 -u scripts/test_albedo_feedback.py \
    >> /tmp/finalize_feedback_v2.log 2>&1 || log "  feedback tests failed"

log "Step 7/8: regenerate hero + trajectory figures"
python3 scripts/make_fig_hero.py \
    >> /tmp/finalize_hero_v2.log 2>&1 || log "  hero figure failed"
python3 scripts/make_fig_trajectories.py \
    >> /tmp/finalize_traj_v2.log 2>&1 || log "  trajectories figure failed"

log "Step 8/8: LaTeX recompile"
cd paper
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m_v2.log 2>&1 || true
bibtex manuscript > /tmp/finalize_bibtex_m_v2.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m_v2.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m_v2.log 2>&1 || true

pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s_v2.log 2>&1 || true
bibtex supplementary > /tmp/finalize_bibtex_s_v2.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s_v2.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s_v2.log 2>&1 || true
cd ..

log "==== DONE ===="
log "Coverage now: 14-15/19 RGI regions, ~70k+ glaciers."
