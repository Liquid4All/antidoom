#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 SOURCE=$2 OUT=$3 LANGUAGE=$4
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dm3-antidoom-20261213/deps/liquid-audio
G=$(visible_gpus 0)
rocm_docker "$G" "python -m antidoom.audio_canary --model '$MODEL' --source '$SOURCE' --output '$OUT' --language '$LANGUAGE'
  chown -R $(id -u):$(id -g) '$OUT'"
