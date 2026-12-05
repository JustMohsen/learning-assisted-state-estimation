#!/bin/bash
# Phase 4 beta (plans/PHASE_4_BETA.md): training on 9 day streams, then the night pipeline:
# checkpoint selection on the development days, the chosen B on all 22 training days in both
# modes, the no-GPS band, the validation days, the RTS check and the summary; then the test days,
# once (section 4b). Every step reuses saved outputs, so rerunning this script resumes after a
# crash.
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
O=runs/phase4_beta
mkdir -p "$O"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$O/beta.log"; }
log "beta started (pid $$)"
if [ ! -f "$O/train/delta_final.npy" ]; then
  uv run --no-sync python scripts/phase4_beta.py train > "$O/train.log" 2>&1
  log "train rc $?"
fi
uv run --no-sync python scripts/phase4_beta.py night --workers 10 > "$O/night.log" 2>&1
rc=$?; log "night rc $rc"
# The held-out test days, once, after B is frozen (plans/PHASE_4_BETA.md section 4b).
if [ $rc -eq 0 ]; then
  uv run --no-sync python scripts/phase4_beta.py test --workers 10 > "$O/test.log" 2>&1
  log "test rc $?"
fi
log "done"
