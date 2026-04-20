#!/bin/bash
# Retry any target region whose result CSV is missing or trivially small.
# Safe to run repeatedly: cache-resume handles partial state.
#
# Intended to run after run_paper_full.sh so any region interrupted by
# laptop suspend, GEE timeout, or auth drop gets a clean second pass.
#
# Usage (manual):
#   bash scripts/retry_incomplete_regions.sh
#
# Usage (auto-chained after the main run):
#   nohup bash -c 'wait; bash scripts/retry_incomplete_regions.sh' > /tmp/retry.log 2>&1 &

set -uo pipefail
cd "$(dirname "$0")/.."

YEARS=$(python3 -c 'print(",".join(str(y) for y in range(1985, 2025)))')
LOG_DIR="/tmp/paper_full_logs"
mkdir -p "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

REGIONS=(12 18 16 8 11 7 17 15 14 13 1 6)
# A region is "incomplete" if its results CSV has fewer than MIN_ROWS
# lines (header + body). Use a low bar so any region with < ~50 glaciers
# is suspect (all target regions have at least 232 glaciers).
MIN_ROWS=50

PASS=1
while true; do
    NEEDS_RETRY=()
    for REGION in "${REGIONS[@]}"; do
        PADDED=$(printf '%02d' "$REGION")
        CSV="glacier_outputs/paper/global_results_region_${PADDED}.csv"
        if [ ! -f "$CSV" ]; then
            NEEDS_RETRY+=("$REGION")
            continue
        fi
        LINES=$(wc -l < "$CSV")
        if [ "$LINES" -lt "$MIN_ROWS" ]; then
            NEEDS_RETRY+=("$REGION")
        fi
    done

    if [ "${#NEEDS_RETRY[@]}" -eq 0 ]; then
        log "All ${#REGIONS[@]} regions complete. Exiting retry loop (pass $PASS)."
        break
    fi

    log "Pass $PASS: ${#NEEDS_RETRY[@]} region(s) need retry: ${NEEDS_RETRY[*]}"

    for REGION in "${NEEDS_RETRY[@]}"; do
        REGION_LOG="$LOG_DIR/region_${REGION}_retry_pass${PASS}.log"
        log "  → Retrying region $REGION (pass $PASS) → $REGION_LOG"
        python3 -m glacier_toolkit.pipelines.run_global \
            --region "$REGION" \
            --min-area-km2 1.0 \
            --years "$YEARS" \
            > "$REGION_LOG" 2>&1
        EXIT_CODE=$?
        if [ $EXIT_CODE -eq 0 ]; then
            log "    ✓ Region $REGION retry ok (pass $PASS)"
        else
            log "    ✗ Region $REGION still failing (pass $PASS, exit $EXIT_CODE)"
        fi
    done

    PASS=$((PASS + 1))
    if [ "$PASS" -gt 3 ]; then
        log "Reached max retry passes (3). Giving up on remaining regions: ${NEEDS_RETRY[*]}"
        break
    fi
done

log "Retry script done."
