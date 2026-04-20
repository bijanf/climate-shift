#!/bin/bash
# Phase 2 scale-up: run remaining 4 regions at top-1000 sequentially.
#
# Usage:
#   nohup bash scripts/run_phase2_scaleup.sh > /tmp/phase2_scaleup.log 2>&1 &
#
# Each region runs ~30-90 minutes. Sequential to avoid GEE rate limits.
# Cache files are per-region so each can resume independently on interruption.

set -uo pipefail

cd "$(dirname "$0")/.."

YEARS="1985,1990,1995,2000,2005,2010,2015,2020,2024"
LOG_DIR="/tmp/phase2_logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# Ordered smallest-to-largest to validate the pipeline progressively
for REGION in 8 11 16 17; do
    REGION_LOG="$LOG_DIR/region_${REGION}.log"
    log "═══════════════════════════════════════════════════════════════════"
    log "  Starting region $REGION top-1000 → $REGION_LOG"
    log "═══════════════════════════════════════════════════════════════════"

    python3 -m glacier_toolkit.pipelines.run_global \
        --region "$REGION" \
        --top 1000 \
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
log "  PHASE 2 SCALE-UP COMPLETE"
log "═══════════════════════════════════════════════════════════════════"
