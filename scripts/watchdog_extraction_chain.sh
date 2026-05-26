#!/bin/bash
# Watchdog for the global extraction chain.
#
# Every 60 seconds, finds any python3 run_global process and checks whether
# the corresponding global_areas_region_NN.csv has been written to in the
# last 10 minutes.  If not, the watchdog kills the python3 process so the
# chain can advance to the next region (the chain script's `|| log ...`
# clause makes the kill non-fatal).
#
# Usage:
#   nohup bash scripts/watchdog_extraction_chain.sh \
#       > /tmp/watchdog.log 2>&1 &
#   disown

set -uo pipefail
cd "$(dirname "$0")/.."

STALL_SECONDS=21600   # 6 hours — same as hard-stall.  Soft-stall
                      # (low-CPU heuristic) is disabled because Step 5
                      # CRU climate extraction is network/disk-bound at
                      # 3–10% CPU and writes nothing to cache or log
                      # while it works for 10–30 minutes — exactly the
                      # signal the soft-stall would mistake for a hang.
HARD_STALL_SECONDS=21600 # 6 hours — Step 5 CRU climate extraction on Alaska
                         # (~27k glaciers) writes nothing to cache and can
                         # run several hours at full CPU.  Hard kill only
                         # if cache+log are stale this long.
CPU_BUSY_THRESHOLD=20    # percent — process counts as busy above this
PAPER=glacier_outputs/paper

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "Watchdog started.  STALL_SECONDS=$STALL_SECONDS"

while true; do
    # Find any active run_global pid (skip the watchdog itself / the chain)
    pids=$(pgrep -f "glacier_toolkit.pipelines.run_global" || true)
    if [ -z "$pids" ]; then
        # Chain has finished (no run_global running) → exit watchdog
        log "No run_global process found — chain complete or paused.  Exiting watchdog."
        break
    fi

    for pid in $pids; do
        # Extract the --region argument from the cmdline
        region=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null \
            | grep -oE -- '--region [0-9]+( [0-9]+)*' \
            | head -1 \
            | awk '{print $2}')
        if [ -z "$region" ]; then continue; fi

        # Process start time (epoch).  Skip the watchdog kill if the
        # process is younger than STALL_SECONDS — pre-existing cache files
        # from prior runs would otherwise look stale on a fresh launch.
        proc_start=$(date -d "$(ps -p $pid -o lstart= 2>/dev/null)" +%s 2>/dev/null)
        [ -z "$proc_start" ] && continue
        now=$(date +%s)
        proc_age=$((now - proc_start))
        if [ "$proc_age" -lt "$STALL_SECONDS" ]; then continue; fi

        # Use the LATEST mtime among (cache file, log file, proc_start).
        # Anchoring to proc_start prevents pre-existing files from looking
        # stale.  Files older than the process simply don't count as
        # "recent activity by this process."
        cache="$PAPER/global_areas_region_$(printf '%02d' "$region").csv"
        latest=$proc_start
        # Cache file
        if [ -f "$cache" ]; then
            m=$(stat -c %Y "$cache")
            if [ "$m" -gt "$latest" ]; then latest=$m; fi
        fi
        # All log variants for this region (region_3.log, region_3_v2.log, ...)
        for f in /tmp/region_${region}.log /tmp/region_${region}_v*.log; do
            if [ -f "$f" ]; then
                m=$(stat -c %Y "$f")
                if [ "$m" -gt "$latest" ]; then latest=$m; fi
            fi
        done

        age=$((now - latest))

        # Only kill if (mtime stale AND CPU idle) OR (hard stall threshold).
        # CRU TS extraction can run 30+ min at high CPU without log writes —
        # we should NOT kill that.
        cpu_int=$(ps -p "$pid" -o pcpu= 2>/dev/null | awk '{printf "%d",$1+0}')
        [ -z "$cpu_int" ] && cpu_int=0

        if [ "$age" -gt "$HARD_STALL_SECONDS" ]; then
            reason="hard-stall (${age}s mtime, ${cpu_int}% CPU)"
        elif [ "$age" -gt "$STALL_SECONDS" ] && [ "$cpu_int" -lt "$CPU_BUSY_THRESHOLD" ]; then
            reason="soft-stall (${age}s mtime, ${cpu_int}% CPU < ${CPU_BUSY_THRESHOLD}%)"
        else
            continue
        fi

        log "STALL: pid=$pid region=$region $reason — sending SIGTERM"
        kill -TERM "$pid" 2>&1 || true
        sleep 10
        if kill -0 "$pid" 2>/dev/null; then
            log "    SIGTERM ignored — sending SIGKILL"
            kill -KILL "$pid" 2>&1 || true
        fi
    done

    sleep 60
done

log "Watchdog exited cleanly."
