#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 DATA=$2 OUT=$3
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dm3-antidoom-20261213/deps/liquid-audio
G=$(visible_gpus 0)
rocm_docker "$G" "
  python -u -m antidoom.qualify_audio_frontend --model '$MODEL' \
    --manifest '$DATA/wav/manifest.jsonl' --output '$OUT'
  chown -R $(id -u):$(id -g) '$OUT'
"
