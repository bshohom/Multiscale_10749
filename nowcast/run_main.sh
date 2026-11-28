#!/usr/bin/env bash
# Run 2 of the plan in nowcast/README.md: plain and Hermite U-Nets on the full 2,500-event training
# subset, 3 seeds each, interleaved so both families have results early. Each run trains for 20
# epochs, keeps the best validation checkpoint, then scores it once on the test subset.
#
#   bash nowcast/run_main.sh            # from the repo root, in the multiscale env
#
# Log: runs/nowcast/run_main.log. Results: nowcast/outputs/unet-*_test.{json,npz}.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p runs/nowcast
for seed in 0 1 2; do
  for family in plain hermite; do
    echo "=== $(date '+%F %T') ${family} seed ${seed}" | tee -a runs/nowcast/run_main.log
    "$PY" -m nowcast.train --family "$family" --seed "$seed" 2>&1 \
      | grep -v -i "pysteps configuration" | tee -a runs/nowcast/run_main.log
  done
done
echo "=== $(date '+%F %T') done" | tee -a runs/nowcast/run_main.log
"$PY" -m nowcast.evaluate --compare 2>&1 | grep -v -i "pysteps configuration" | tee -a runs/nowcast/run_main.log
