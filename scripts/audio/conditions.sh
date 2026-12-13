#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
SOURCE=$1 OUT=$2 MODE=$3
mkdir -p "$OUT"
cp "$SOURCE/bench_text.jsonl" "$OUT/bench_text.jsonl"
if [ "$MODE" = train ]; then
  $AUG_PY "$SC/augment.py" "$SOURCE" "$SOURCE/bench_text.jsonl" "$SC/gtm_user_audio.py" "$OUT/wav" clean,aug,slow,phone,reverb 2
elif [ "$MODE" = rest ]; then
  $AUG_PY "$SC/augment.py" "$SOURCE" "$SOURCE/bench_text.jsonl" "$SC/gtm_user_audio.py" "$OUT/wav" clean,aug,slow,phone,reverb 2 rest
else
  $AUG_PY "$SC/augment.py" "$SOURCE" "$SOURCE/bench_text.jsonl" "$SC/gtm_user_audio.py" "$OUT/wav"
fi
