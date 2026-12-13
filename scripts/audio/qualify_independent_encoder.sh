#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 PAIRS=$2 OUT=$3
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dc3-antidoom-20261213/deps/liquid-audio
WHEEL=/home/shared_tw/laij_team/jp_audio_related/yongmin/audio-bench/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
mkdir -p "$OUT"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
test "$(echo "$G" | tr , '\n' | wc -l)" -eq 8
rocm_docker "$G" "
  pip install --no-deps '$WHEEL'
  python -c 'import causal_conv1d'
  torchrun --standalone --nproc_per_node=8 -m antidoom.qualify_independent_encoder \
    --model '$MODEL' --pairs '$PAIRS' --output '$OUT'
  torchrun --standalone --nproc_per_node=8 -m antidoom.audio_ftpo_train \
    -c '$OUT/canary.yaml' --model '$MODEL' --pairs '$OUT/fixtures.jsonl' \
    --output-dir '$OUT/training' --merged-output-dir '$OUT/merged' \
    --step-checkpoints-dir '$OUT/steps' --save-every 1 --max-steps 2 --no-early-stopping
  python -m antidoom.qualify_independent_encoder --verify --model '$MODEL' --pairs '$PAIRS' --output '$OUT'
  chown -R $(id -u):$(id -g) '$OUT'
"
