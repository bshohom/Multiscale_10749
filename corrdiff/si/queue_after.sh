#!/usr/bin/env bash
# Wait for a running `run.sh RUN` (by PID) to finish, then run the SI stages on the same run.
#
#   setsid nohup bash corrdiff/si/queue_after.sh PID RUN > corrdiff/runs/RUN/si_queue.log 2>&1 &
#
# Starts only if the CorrDiff run ended cleanly (its console log ends in "== done" and the
# summary exists), so a failed CorrDiff run is not followed by SI on a partial regression model.
set -uo pipefail
PID=$1; RUN=$2
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$HERE/runs/$RUN

echo "$(date -Is) waiting for PID $PID (run.sh $RUN)"
while kill -0 "$PID" 2>/dev/null; do sleep 120; done
echo "$(date -Is) PID $PID exited"

if ! tail -1 "$OUT/console.log" | grep -q "^== done" || [ ! -f "$OUT/eval/summary.txt" ]; then
  echo "CorrDiff run did not finish cleanly; not starting SI. Last lines of console.log:"
  tail -5 "$OUT/console.log"
  exit 1
fi

# batch 64 x 4 should fit (as for CorrDiff's diffusion stage); if not, 32 x 8 keeps the
# effective batch at 256 and resumes from any checkpoint already written
bash "$HERE/run.sh" "$RUN" si_train || BATCH=32 bash "$HERE/run.sh" "$RUN" si_train || exit 1
bash "$HERE/run.sh" "$RUN" si_generate score
