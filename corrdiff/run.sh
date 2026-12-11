#!/usr/bin/env bash
# CorrDiff-Mini replication with NVIDIA's reference code (PhysicsNeMo examples/weather/corrdiff),
# plus a stochastic-interpolant (SI) replacement for its diffusion stage (corrdiff/si/).
#
#   bash corrdiff/run.sh [RUN_NAME] [STAGE ...]
#
# Stages, in order (default: the CorrDiff ones): split regression diffusion generate score
# SI stages (need the regression stage): si_train si_generate, then score again.
# Each training stage resumes from its newest checkpoint, so rerunning after an interruption
# continues where it stopped. Outputs: corrdiff/runs/RUN_NAME/{regression,diffusion,si,eval}/.
#
# Recipe = NVIDIA's HRRR-Mini configs, unchanged except:
#   - trained on 2018-2020 only; 2021 is held out for scoring (NVIDIA's recipe has no test split)
#   - batch_size_per_gpu=64 with 4 accumulation rounds, so the effective batch is still 256
#     (256 per step does not fit in 16 GB)
#   - no in-training validation, so 2021 is not looked at before scoring
#   - checkpoints every 250k samples, newest 3 kept (disk)
set -euo pipefail

RUN=${1:-mini_ref}; shift || true
STAGES=${*:-split regression diffusion generate score}

HERE=$(cd "$(dirname "$0")" && pwd)
PY=${CORRDIFF_PY:-$HOME/miniconda3/envs/corrdiff/bin/python}
EX=${CORRDIFF_EXAMPLE:-$HOME/src/physicsnemo/examples/weather/corrdiff}
PIN=a881d50   # PhysicsNeMo commit this was set up and smoke-tested on
DATA=$HERE/data/hrrr_mini_split
OUT=$HERE/runs/$RUN
GEN_CFG=config_generate_hrrr_mini_test2021.yaml
BATCH=${BATCH:-64}
REG_SAMPLES=${REG_SAMPLES:-2000000}    # NVIDIA's training_duration for HRRR-Mini regression
DIFF_SAMPLES=${DIFF_SAMPLES:-8000000}  # and for HRRR-Mini diffusion
SI_SAMPLES=${SI_SAMPLES:-$DIFF_SAMPLES} # SI gets the diffusion model's budget
SI_EPS=${SI_EPS:-1.0}                  # sigma_t = eps (1 - t); 1 is Chen et al.'s Navier-Stokes value
SI_STEPS=${SI_STEPS:-"35 200"}         # 35 = CorrDiff's network evaluations; 200 = Chen et al.

head=$(git -C "$EX" rev-parse --short=7 HEAD)
[ "$head" = "$PIN" ] || echo "WARNING: PhysicsNeMo at $head, set up on $PIN" >&2
mkdir -p "$OUT"
echo "$(date -Is) run=$RUN stages=[$STAGES] physicsnemo=$head batch=$BATCH reg=$REG_SAMPLES diff=$DIFF_SAMPLES si=$SI_SAMPLES si_eps=$SI_EPS si_steps=[$SI_STEPS]" >> "$OUT/run.txt"

common=(dataset.data_path=$DATA/train.nc dataset.stats_path=$DATA/stats.json
        training.hp.batch_size_per_gpu=$BATCH wandb.mode=offline ++wandb.results_dir=$OUT/wandb
        # NVIDIA's default saves every 5k samples and keeps all: ~250 GB at 126 MB each.
        # Every 250k samples, newest 3 kept; the final checkpoint is always written.
        training.io.save_checkpoint_freq=250000 training.io.save_n_recent_checkpoints=3)

# Newest NAME.<rank>.<samples>.mdlus in DIR, by sample count.
latest() { local f; f=$(ls -1 "$1" 2>/dev/null | grep "^$2\..*\.mdlus$" | sort -t. -k3,3n | tail -1)
           [ -n "$f" ] && echo "$1/$f"; }
regression_ckpt() {
  REG=$(latest "$OUT/regression/checkpoints_regression" CorrDiffRegressionUNet)
  [ -n "$REG" ] || { echo "no regression checkpoint in $OUT/regression" >&2; exit 1; }
  echo "regression checkpoint: $REG"
}

for stage in $STAGES; do
  echo "== $stage ($(date -Is))"
  case $stage in
  split)
    [ -f "$DATA/test.nc" ] && { echo "split exists, skipping"; continue; }
    $PY "$HERE/split_hrrr_mini.py" "$HERE/data/hrrr_mini/hrrr_mini_train.nc" "$DATA" --test-year 2021
    cp "$HERE/data/hrrr_mini/stats.json" "$DATA/" ;;
  regression)
    $PY "$EX/train.py" --config-name=config_training_hrrr_mini_regression.yaml "${common[@]}" \
      hydra.run.dir=$OUT/regression ++training.io.checkpoint_dir=$OUT/regression \
      training.hp.training_duration=$REG_SAMPLES \
      2>&1 | tee -a "$OUT/regression.log" ;;
  diffusion)
    regression_ckpt
    $PY "$EX/train.py" --config-name=config_training_hrrr_mini_diffusion.yaml "${common[@]}" \
      hydra.run.dir=$OUT/diffusion ++training.io.checkpoint_dir=$OUT/diffusion \
      ++training.io.regression_checkpoint_path=$REG training.hp.training_duration=$DIFF_SAMPLES \
      2>&1 | tee -a "$OUT/diffusion.log" ;;
  generate)
    regression_ckpt
    RES=$(latest "$OUT/diffusion/checkpoints_diffusion" EDMPrecondSuperResolution)
    echo "diffusion checkpoint: $RES"
    # CorrDiff (regression mean + diffusion residual), then the regression UNet alone (the
    # paper's "UNet" baseline). Both use the same 2021 times.
    for mode in all regression; do
      $PY "$EX/generate.py" --config-dir="$HERE/conf" --config-name=$GEN_CFG \
        dataset.data_path=$DATA/test.nc dataset.stats_path=$DATA/stats.json \
        generation.io.reg_ckpt_filename=$REG generation.io.res_ckpt_filename=$RES \
        generation.inference_mode=$mode ++generation.io.output_filename=$OUT/eval/$mode.nc \
        hydra.run.dir=$OUT/eval/hydra_$mode \
        2>&1 | tee -a "$OUT/generate.log"
    done ;;
  si_train)
    regression_ckpt
    $PY "$HERE/si/train_si.py" --reg-ckpt "$REG" --data "$DATA" --out "$OUT/si" \
      --samples $SI_SAMPLES --batch $BATCH --eps $SI_EPS \
      2>&1 | tee -a "$OUT/si_train.log" ;;
  si_generate)
    regression_ckpt
    for steps in $SI_STEPS; do
      $PY "$HERE/si/generate_si.py" --si-dir "$OUT/si" --reg-ckpt "$REG" --data "$DATA" \
        --times-config "$HERE/conf/$GEN_CFG" --steps $steps --out "$OUT/eval/si_$steps.nc" \
        2>&1 | tee -a "$OUT/si_generate.log"
    done ;;
  score)
    # every sample file in eval/, skipping those already scored since they were written
    for f in "$OUT"/eval/*.nc; do
      name=$(basename "$f" .nc)
      case $name in scores_*) continue ;; esac
      s="$OUT/eval/scores_$name.nc"
      [ "$s" -nt "$f" ] && { echo "$name: already scored"; continue; }
      $PY "$EX/score_samples.py" "$f" "$s" 2>&1 | tee -a "$OUT/score.log"
    done
    $PY "$HERE/summarize_scores.py" "$OUT/eval" | tee "$OUT/eval/summary.txt" ;;
  *) echo "unknown stage $stage" >&2; exit 1 ;;
  esac
done
echo "== done ($(date -Is))"
