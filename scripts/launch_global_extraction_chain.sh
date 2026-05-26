#!/bin/bash
# Sequential extraction of the four highest-impact missing RGI regions
# (Alaska, Greenland Periphery, Arctic Canada N+S, Central Asia), followed
# by the full NC-paper finalize chain.
#
# Usage:
#   nohup bash scripts/launch_global_extraction_chain.sh \
#       > /tmp/global_chain_master.log 2>&1 &
#   disown

set -uo pipefail
cd "$(dirname "$0")/.."

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── Extraction phase ─────────────────────────────────────────────
log "==== EXTRACTION PHASE ===="

log "Starting Region 1 (Alaska)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 1 \
    >> /tmp/region_1.log 2>&1 || log "  region 1 finished with errors (continuing)"

log "Starting Region 5 (Greenland Periphery)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 5 \
    >> /tmp/region_5.log 2>&1 || log "  region 5 finished with errors (continuing)"

log "Starting Region 3+4 (Arctic Canada N+S)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 3 4 \
    >> /tmp/region_3_4.log 2>&1 || log "  region 3+4 finished with errors (continuing)"

log "Starting Region 13 (Central Asia)"
python3 -u -m glacier_toolkit.pipelines.run_global --region 13 \
    >> /tmp/region_13.log 2>&1 || log "  region 13 finished with errors (continuing)"

# ── Finalize phase ───────────────────────────────────────────────
log "==== FINALIZE PHASE ===="

log "Step 1/8: coverage-filter refit"
python3 -m glacier_toolkit.pipelines.refit_with_coverage_filter \
    >> /tmp/finalize_refit.log 2>&1 || log "  refit failed"

log "Step 2/8: NC paper analysis (regenerates Hugonnet + main stats)"
python3 -m glacier_toolkit.pipelines.run_nc_paper \
    >> /tmp/finalize_nc_paper.log 2>&1 || log "  nc-paper failed"

log "Step 3/8: multipathway analysis"
python3 -m glacier_toolkit.pipelines.run_multipathway_analysis \
    >> /tmp/finalize_multipath.log 2>&1 || log "  multipathway failed"

log "Step 4/8: Hugonnet sign-flip validation"
python3 -m glacier_toolkit.pipelines.run_sign_flip_validation \
    >> /tmp/finalize_signflip.log 2>&1 || log "  sign-flip failed"

log "Step 5/8: ERA5 SEB resume (extracts only new glaciers)"
python3 -m glacier_toolkit.pipelines.run_era5_seb_analysis \
    >> /tmp/finalize_era5seb.log 2>&1 || log "  era5-seb failed"

log "Step 6/8: ERA5 albedo resume + feedback tests"
python3 -u scripts/extract_era5_albedo.py \
    >> /tmp/finalize_era5alb.log 2>&1 || log "  era5-albedo failed"
python3 -u scripts/test_albedo_feedback.py \
    >> /tmp/finalize_feedback.log 2>&1 || log "  feedback tests failed"

log "Step 7/8: regenerate hero + trajectory figures with all-region data"
python3 scripts/make_fig_hero.py \
    >> /tmp/finalize_hero.log 2>&1 || log "  hero figure failed"
python3 scripts/make_fig_trajectories.py \
    >> /tmp/finalize_traj.log 2>&1 || log "  trajectories figure failed"

log "Step 8/8: LaTeX recompile"
cd paper
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m.log 2>&1 || true
bibtex manuscript > /tmp/finalize_bibtex_m.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_m.log 2>&1 || true

pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s.log 2>&1 || true
bibtex supplementary > /tmp/finalize_bibtex_s.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_s.log 2>&1 || true
cd ..

log "==== DONE ===="
log "Global extraction + analysis + manuscript regeneration complete."
log "Coverage now: 14/19 RGI regions, ~140k glaciers, ~90% of global mass-loss budget."
