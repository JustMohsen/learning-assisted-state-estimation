#!/bin/bash
# WP6 runs after the WP5 finalists (user request, 3 December 2026, evening), on the final
# configuration of the search: simulation scenarios, stationary-period check, RTS smoother.
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
W=reports/phase3_baseline/wp5
O=reports/phase3_baseline/wp6
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$W/logs/overnight.log"; }
log "wp6 pipeline started (pid $$); waiting for the finalists"
until grep -qE "finalists finished|pipeline stops" "$W/logs/overnight.log"; do sleep 60; done
if grep -q "pipeline stops" "$W/logs/overnight.log"; then log "wp6: the search did not finish; stop"; exit 1; fi
F="$W/final_overrides.yaml"
mkdir -p "$O"
log "wp6: simulation scenarios (final configuration)"
uv run --no-sync python scripts/sim_baseline.py --override "$F" --tag wp5-final > "$O/sim.log" 2>&1
log "wp6: simulation rc $?; stationary-period check"
uv run --no-sync python scripts/stationary_check.py "$O/stationary" --override "$F" --workers 10 > "$O/stationary.log" 2>&1
log "wp6: stationary rc $?; RTS smoother check"
uv run --no-sync python scripts/rts_check.py "$O/rts" --override "$F" --workers 5 > "$O/rts.log" 2>&1
log "wp6: rts rc $?; all done"
