#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 SOURCE=$2 OUT=$3 LANGUAGE=$4
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dm3-antidoom-20261213/deps/liquid-audio
WHEEL=/home/shared_tw/laij_team/jp_audio_related/yongmin/audio-bench/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
G=$(visible_gpus 0)
rocm_docker "$G" "pip install --no-deps '$WHEEL'
  python -c 'import causal_conv1d'
  python -m antidoom.audio_canary --model '$MODEL' --source '$SOURCE' --output '$OUT' --language '$LANGUAGE'
  chown -R $(id -u):$(id -g) '$OUT'"
