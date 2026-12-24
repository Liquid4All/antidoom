#!/bin/bash
# FTPO LoRA on mined pairs, data-parallel over the job's GPUs, merged into OUT/merged. The pairs of the
# MINED directories are first checked and collected into OUT/pairs, and a merged snapshot is saved to
# OUT/steps/step_<n> every SAVE_EVERY optimizer steps. OUT must be new.
#
#   MODEL=<HF checkpoint> MINED="<mine.sh part dirs, globs allowed>" OUT=<run dir> \
#     CAUSAL_CONV1D_WHEEL=<wheel from build_causal_conv1d.sh> [SAVE_EVERY=10] [EXTRA="<trainer flags>"] train.sh
set -uo pipefail
source "$(dirname "$0")/common.sh"
MODEL=${MODEL:?} MINED=${MINED:?} OUT=${OUT:?} WHEEL=${CAUSAL_CONV1D_WHEEL:?}
EXTRA=${EXTRA:-} SAVE_EVERY=${SAVE_EVERY:-10}
mkdir -p "$OUT"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
NGPU=$(echo "$G" | tr , '\n' | wc -l)
rocm_docker "$G" "
  pip install -q peft==0.19.1 trl==1.2.0 2>&1 | tail -2
  pip install -q --no-deps $WHEEL || exit 1
  python -c 'import causal_conv1d' || exit 1
  python -m antidoom.collect_audio_pairs --mined $MINED --output $OUT/pairs || exit 1
  torchrun --standalone --nproc_per_node=$NGPU -m antidoom.audio_ftpo_train -c $CONFIG --model $MODEL \
    --pairs $OUT/pairs --output-dir $OUT --save-every $SAVE_EVERY $EXTRA 2>&1 | tee $OUT/train.log | grep -vE 'causal_conv1d_(fn|update)|HTTP Request'
  rc=\${PIPESTATUS[0]}; chown -R $(id -u):$(id -g) $OUT; exit \$rc"
