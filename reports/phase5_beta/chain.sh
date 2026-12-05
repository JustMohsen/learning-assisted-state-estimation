#!/bin/bash
# Final sprint chain (plans/FINAL_SPRINT.md). After the Phase 4 beta pipeline finishes:
#   1. merge the Phase 5 code (branch phase5-beta) into main;
#   2. Phase 5 beta: train C, evaluate it (22 days, band, validation), report;
#   3. Phase 7: A, B and C once on the test days, final report;
#   4. Phase 5 RTS check and summary.
# Every step reuses saved outputs, so rerunning this script resumes.
set -u
MAIN="$(dirname "$(git -C "$(dirname "$0")" rev-parse --path-format=absolute --git-common-dir)")"
cd "$MAIN"
mkdir -p runs/phase5_beta runs/phase7_final
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a runs/final_sprint.log; }
log "chain started (pid $$); waiting for the Phase 4 beta pipeline"
while pgrep -f "reports/phase4_beta/beta.sh" > /dev/null; do sleep 60; done
if ! awk '/beta started/{ok=0} /night rc 0/{ok=1} END{exit !ok}' runs/phase4_beta/beta.log; then
  log "Phase 4 night pipeline did not finish cleanly; stopping"
  exit 1
fi
if ! git merge-base --is-ancestor phase5-beta HEAD; then
  git merge --no-edit phase5-beta >> runs/final_sprint.log 2>&1 || { log "merge failed"; exit 1; }
  log "merged phase5-beta into main"
fi
uv run --no-sync python scripts/phase5_beta.py train > runs/phase5_beta/train.log 2>&1
log "phase5 train rc $?"
uv run --no-sync python scripts/phase5_beta.py eval --workers 10 > runs/phase5_beta/eval.log 2>&1
log "phase5 eval rc $?"
uv run --no-sync python scripts/phase5_beta.py report >> runs/phase5_beta/eval.log 2>&1
log "phase5 report rc $?"
uv run --no-sync python scripts/phase7_final.py all --workers 10 > runs/phase7_final/phase7.log 2>&1
log "phase7 rc $?"
uv run --no-sync python scripts/phase5_beta.py rts --workers 10 >> runs/phase5_beta/eval.log 2>&1
log "phase5 rts rc $?; done"
