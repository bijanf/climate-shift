#!/bin/bash
# Post-region-15 integration chain.
# Waits for glacier_outputs/paper/global_results_region_15.csv to appear,
# then runs the full NC-paper downstream chain:
#   1. glacier-refit-with-coverage-filter  (drops <30% db_area years, refits)
#   2. glacier-nc-paper                    (multivariate + headline stats)
#   3. glacier-multipathway-analysis       (precip control path)
#   4. glacier-sign-flip-validation        (Hugonnet cross-validation)
#   5. glacier-era5-seb-analysis           (SEB trends + extended multipath)
#   6. Rebuild figures
#   7. Recompile manuscript + supplementary
#
# Usage:
#   nohup bash scripts/finalize_after_region15.sh > /tmp/finalize.log 2>&1 &

set -uo pipefail
cd "$(dirname "$0")/.."

CSV=glacier_outputs/paper/global_results_region_15.csv
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "Waiting for $CSV ..."
until [ -f "$CSV" ] && [ "$(wc -l < "$CSV")" -ge 50 ]; do
    sleep 60
done
log "Region 15 CSV ready (lines: $(wc -l < "$CSV"))"

log "Step 1/6: coverage-filter refit"
python3 -m glacier_toolkit.pipelines.refit_with_coverage_filter || log "  refit failed (continuing)"

log "Step 2/6: NC paper analysis (also regenerates all main figures)"
python3 -m glacier_toolkit.pipelines.run_nc_paper || log "  nc-paper failed (continuing)"

log "Step 3/6: multipathway analysis"
python3 -m glacier_toolkit.pipelines.run_multipathway_analysis || log "  multipathway failed (continuing)"

log "Step 4/6: Hugonnet sign-flip validation"
python3 -m glacier_toolkit.pipelines.run_sign_flip_validation || log "  sign-flip failed (continuing)"

log "Step 5/6: ERA5 SEB (resume — extracts only new glaciers)"
python3 -m glacier_toolkit.pipelines.run_era5_seb_analysis || log "  era5-seb failed (continuing)"

log "Step 6/6: LaTeX recompile"
cd paper
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_manuscript.log 2>&1 || log "  LaTeX manuscript failed"
bibtex manuscript > /tmp/finalize_bibtex_manuscript.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_manuscript.log 2>&1 || true
pdflatex -interaction=nonstopmode manuscript.tex > /tmp/finalize_latex_manuscript.log 2>&1 || true

pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_supp.log 2>&1 || log "  LaTeX supplementary failed"
bibtex supplementary > /tmp/finalize_bibtex_supp.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_supp.log 2>&1 || true
pdflatex -interaction=nonstopmode supplementary.tex > /tmp/finalize_latex_supp.log 2>&1 || true
cd ..

log "DONE. manuscript.pdf / supplementary.pdf refreshed."
