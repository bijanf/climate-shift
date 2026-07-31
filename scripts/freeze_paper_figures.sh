#!/usr/bin/env bash
#
# Collect the curated subset of manuscript figures from the analysis output
# directory (glacier_outputs/paper/, gitignored) into paper/figures/. Run this
# after re-running scripts/make_fig*.py / scripts/wp*.py to refresh the figure
# PDFs. paper/figures/ is gitignored (only .gitkeep is tracked), so the copied
# PDFs stay local.
#
# Figure set for the Science Advances submission (area-mass decoupling paper).
# Main figures are written directly to paper/figures/ by their builders:
#   scripts/make_fig1_record.py .. scripts/make_fig5_blind_fraction.py
#
# Usage:
#   bash scripts/freeze_paper_figures.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/glacier_outputs/paper"
DST="${REPO_ROOT}/paper/figures"

mkdir -p "${DST}"

# Main-text figures (built straight into paper/figures/)
main_figs=(
    fig1_record.pdf
    fig2_decoupling.pdf
    # fig3_drivers.pdf retired: it was the R3 figure, R3 was deleted from
    # main_sciadv_v2.tex, and the PDF has been removed.  Its builder,
    # scripts/make_fig3_drivers.py, is kept for provenance only.
    fig4_admissibility.pdf
    fig5_blind_fraction.pdf
)

# Supplementary figures — flattened from SRC
si_figs_flat=(
    fig_retreat_distribution.pdf
    fig_tau_R_per_region.pdf
    fig_wgms_only_sensitivity.pdf
    fig_objective_classification.pdf
    fig_power_analysis.pdf
    fig_mass_csd_robustness.pdf
    fig_tropical_andes_robustness.pdf
    fig_pipeline_floor.pdf
    fig_permutation_null.pdf
    fig_pettitt_injection.pdf
    fig_surrogate_comparison.pdf
    fig_spatial_coherence.pdf
    fig_hugonnet_walltowall.pdf
    fig_l5_pettitt_sensitivity.pdf
    figS_multimetric.pdf
)

# Supplementary figures that live in subdirectories of SRC
declare -A si_figs_subdir=(
    [multipathway/fig_multipathway_by_region.pdf]=fig_multipathway_by_region.pdf
    [sign_flip_validation/fig_sign_flip_comparison.pdf]=fig_sign_flip_comparison.pdf
)

copied=0
already_in_place=0
missing=0
maybe_copy() {
    local src_path="$1" dst_name="$2"
    if [[ -f "${src_path}" ]]; then
        cp "${src_path}" "${DST}/${dst_name}"
        copied=$((copied + 1))
    elif [[ -f "${DST}/${dst_name}" ]]; then
        # Main figures are written directly to paper/figures/ — nothing to copy.
        already_in_place=$((already_in_place + 1))
    else
        echo "MISSING: neither ${src_path} nor ${DST}/${dst_name} exists"
        missing=$((missing + 1))
    fi
}

for f in "${main_figs[@]}" "${si_figs_flat[@]}"; do
    maybe_copy "${SRC}/${f}" "${f}"
done
for src_rel in "${!si_figs_subdir[@]}"; do
    maybe_copy "${SRC}/${src_rel}" "${si_figs_subdir[$src_rel]}"
done

echo "Copied ${copied}, already in place ${already_in_place}, missing ${missing}."
if (( missing > 0 )); then
    echo "Re-run the relevant scripts/make_fig_*.py to regenerate missing figures."
    exit 1
fi
