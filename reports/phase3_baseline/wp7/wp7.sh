#!/bin/bash
# WP7 on the validation days (D4), after WP6 (user request, 4 December 2026, morning: run WP7
# after WP6 without waiting). Configuration frozen (D29); no zero-velocity updates (D10).
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
O=reports/phase3_baseline/wp7
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$O/wp7.log"; }
log "wp7 queued (pid $$); waiting for WP6"
until grep -q "all done" reports/phase3_baseline/wp6/wp6.log 2>/dev/null; do sleep 30; done
log "validation days: scripts/wp7_validation.py (10 workers)"
uv run --no-sync python scripts/wp7_validation.py --workers 10 > "$O/run.log" 2>&1
log "wp7 rc $?; done"
