#!/bin/bash
# WP5 overnight pipeline (user request, 3 December 2026, evening):
# 1. let batch 4 finish under the old runner (5 background workers; it stops at the boundary);
# 2. the rest of the search at 10 workers, normal priority, no decision window;
# 3. the finalists: 22 training days in both modes, the no-GPS band, the split-half check.
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
W=reports/phase3_baseline/wp5
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$W/logs/overnight.log"; }
log "overnight pipeline started (pid $$); waiting for the old runner (pid 31703) to exit"
while kill -0 31703 2>/dev/null; do sleep 10; done
log "old runner exited; runner: 10 workers, normal priority, no decision window"
uv run --no-sync python scripts/wp5_runner.py --workers 10 --priority normal --grace-min 0 \
    >> "$W/logs/runner_stdout.txt" 2>&1
rc=$?
if [ $rc -ne 0 ] || ! tail -1 "$W/logs/runner.log" | grep -q "the search is done"; then
    log "runner ended without finishing the search (rc $rc); pipeline stops"
    exit 1
fi
log "search done; finalists"
uv run --no-sync python scripts/wp5_finalists.py --workers 10 >> "$W/logs/finalists.log" 2>&1
rc=$?
log "finalists finished (rc $rc)"
exit $rc
