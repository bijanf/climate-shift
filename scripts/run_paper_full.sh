#!/bin/bash
# NC paper full-scale run: every year 1985-2024, every glacier >= 1 km^2,
# every target region. No --top cap, no year sampling.
#
# Usage:
#   nohup bash scripts/run_paper_full.sh > /tmp/paper_full.log 2>&1 &
#
# Regions are sequenced smallest-to-largest so the small regions finish
# first and can be committed incrementally; each region is independent
# because run_global caches per-region results.

set -uo pipefail
cd "$(dirname "$0")/.."

# Annual sampling 1985-2024 (40 years per glacier)
YEARS=$(python3 -c 'print(",".join(str(y) for y in range(1985, 2025)))')

LOG_DIR="/tmp/paper_full_logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Smallest to largest — rough approximate counts at >=1 km^2:
#   12 Caucasus (~300), 18 NZ (~390), 16 Low Lat (~500), 8 Scand (~744),
#   11 CE (~884), 7 Svalbard (~1500), 17 S Andes (~3000), 15 SA East (~4000),
#   14 SA West (~8000), 13 Central Asia (~10000), 1 Alaska (~5000).
# Region 6 Iceland is already running separately as the proof-of-concept.

REGIONS=(12 18 16 8 11 7 17 15 14 13 1)

for REGION in "${REGIONS[@]}"; do
    REGION_LOG="$LOG_DIR/region_${REGION}.log"
    log "═══════════════════════════════════════════════════════════════════"
    log "  Starting region $REGION full annual → $REGION_LOG"
    log "═══════════════════════════════════════════════════════════════════"

    # NO --top cap. min-area stays 1.0 km^2 (standard for glacier NDSI).
    python3 -m glacier_toolkit.pipelines.run_global \
        --region "$REGION" \
        --min-area-km2 1.0 \
        --years "$YEARS" \
        > "$REGION_LOG" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
        log "  ✓ Region $REGION completed"
    else
        log "  ✗ Region $REGION failed with exit code $EXIT_CODE (continuing)"
    fi
done

log ""
log "═══════════════════════════════════════════════════════════════════"
log "  NC PAPER FULL RUN COMPLETE — all regions at annual resolution"
log "═══════════════════════════════════════════════════════════════════"
