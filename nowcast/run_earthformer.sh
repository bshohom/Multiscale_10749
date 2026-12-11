#!/usr/bin/env bash
# Earthformer (Gao et al. 2022) on the full training set, scored on the full test split, with the same recipe as
# run_full.sh (30 epochs, batch 8, AdamW 1e-3, OneCycle). Official model code: clone
# https://github.com/amazon-science/earth-forecasting-transformer (tested at 7732b03) beside this repo, or set
# EARTHFORMER_REPO. Needs einops (in environment.yaml).
#
#   bash nowcast/run_earthformer.sh half     # every width halved: 2.18 M params (our size)
#   bash nowcast/run_earthformer.sh full     # released SEVIR config: 8.66 M params
#   ACCUM=1 bash nowcast/run_earthformer.sh full   # on an 80 GB GPU: whole batch of 8 at once
#
# ACCUM splits each batch of 8 into micro-batches (same update, less memory). Defaults fit 16 GB:
# half 4 x 2 (6 GB peak), full 8 x 1 (6 GB peak). Log: runs/nowcast/run_earthformer.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
EPOCHS=${EPOCHS:-30}
LOG=runs/nowcast/run_earthformer.log
mkdir -p runs/nowcast
case "${1:-half}" in
  half) args=(--ef-base-units 64 --ef-stem 8 32 64 --accum "${ACCUM:-4}" --tag _half_full) ;;
  full) args=(--ef-base-units 128 --ef-stem 16 64 128 --accum "${ACCUM:-8}" --tag _full) ;;
  *) echo "usage: $0 half|full" >&2; exit 2 ;;
esac
echo "=== $(date '+%F %T') earthformer ${1:-half} ${args[*]}" | tee -a "$LOG"
"$PY" -m nowcast.train --family earthformer --train-events 100000 --epochs "$EPOCHS" --full-test \
  --seed "${SEED:-0}" "${args[@]}" 2>&1 | grep -v -i "pysteps configuration" | tee -a "$LOG"
