#!/usr/bin/env bash
# Full training set (all 11,972 events before 2019, 35,916 windows), as Earthformer trains: plain,
# Hermite, log-spiral and FNO, seed 0 of each first, then the plain U-Net at full 1 km input
# resolution (down=1, tests the 2 km pooling), then seeds 1 and 2. Each run keeps its best
# validation-MSE checkpoint and scores it on the full test split (Earthformer's 12,159-window set).
#
#   bash nowcast/run_full.sh            # from the repo root, in the multiscale env
#   python -m nowcast.analyze --suffix _full --extra unet-plain_d1
#
# Log: runs/nowcast/run_full.log. Results: nowcast/outputs/*_full*_test-full.{json,npz}.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
EPOCHS=${EPOCHS:-30}
LOG=runs/nowcast/run_full.log
mkdir -p runs/nowcast
run() {
  echo "=== $(date '+%F %T') $*" | tee -a "$LOG"
  "$PY" -m nowcast.train --train-events 100000 --epochs "$EPOCHS" --full-test "$@" 2>&1 \
    | grep -v -i "pysteps configuration" | tee -a "$LOG"
}
for family in plain hermite spiral fno; do run --family "$family" --tag _full; done
run --family plain --down 1 --tag _d1_full
for seed in 1 2; do
  for family in plain hermite spiral fno; do run --family "$family" --seed "$seed" --tag _full; done
done
echo "=== $(date '+%F %T') done" | tee -a "$LOG"
"$PY" -m nowcast.analyze --suffix _full --extra unet-plain_d1 2>&1 | tee -a "$LOG"
