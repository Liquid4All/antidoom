#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 PAIRS=$2 FINAL=$3 STEPS=$4 SAVE_EVERY=$5 EPOCHS=$6 MAX_EXAMPLES=$7
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dm3-antidoom-20261213/deps/liquid-audio
WHEEL=/home/shared_tw/laij_team/jp_audio_related/yongmin/audio-bench/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
OUT=${FINAL}_training
mkdir -p "$OUT"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
NGPU=$(echo "$G" | tr , '\n' | wc -l)
rocm_docker "$G" "
  pip install --no-deps '$WHEEL'
  python -c 'import causal_conv1d'
  torchrun --standalone --nproc_per_node='$NGPU' -m antidoom.audio_ftpo_train \
    -c '$CONFIG' --model '$MODEL' --pairs '$PAIRS'/ftpo_pairs-*.jsonl --output-dir '$OUT' \
    --merged-output-dir '$FINAL' --step-checkpoints-dir '$STEPS' --save-every '$SAVE_EVERY' \
    --max-train-examples '$MAX_EXAMPLES' --num-epochs '$EPOCHS' --no-early-stopping \
    2>&1 | tee '$OUT/train.log'
  chown -R $(id -u):$(id -g) '$OUT' '$FINAL' '$STEPS'
"
