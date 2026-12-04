#!/bin/bash
# WP6 on the frozen configuration (D29: configs/parameters.yaml, the WP5 `reference` finalist).
# The simulation re-run on this configuration exists (sim_scenarios_wp6-reference.json, 3 Dec).
# Waits for the WP5 finalists' no-GPS band to finish, then the stationary-period check
# (decides D10) and the RTS smoother check, on the 8 development days in both modes.
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
O=reports/phase3_baseline/wp6
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$O/wp6.log"; }
log "wp6 started (pid $$); waiting for the finalists' band and report"
while pgrep -f "scripts/wp5_finalists.py" > /dev/null; do sleep 30; done
log "stationary-period check (10 workers)"
uv run --no-sync python scripts/stationary_check.py "$O/stationary" --workers 10 > "$O/stationary.log" 2>&1
log "stationary rc $?; RTS smoother check (6 workers)"
uv run --no-sync python scripts/rts_check.py "$O/rts" --workers 6 > "$O/rts.log" 2>&1
log "rts rc $?; all done"
