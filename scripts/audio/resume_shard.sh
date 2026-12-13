#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 DATA=$2 OUT=$3 TEXT_TEMP=$4 MAX_STEPS=$5 SHARD=$6 NUM_SHARDS=$7
test "$SHARD" -ge 0
test "$SHARD" -lt "$NUM_SHARDS"
IDENTITY=$(printf '%s/identity-%03d.json' "$OUT" "$SHARD")
test -f "$IDENTITY"
.venv/bin/python - "$IDENTITY" "$NUM_SHARDS" <<'PY'
import json, sys
identity = json.load(open(sys.argv[1]))
if identity["num_shards"] != int(sys.argv[2]):
    raise ValueError("resume must preserve the original logical shard count")
PY
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dc3-antidoom-20261213/deps/liquid-audio
WHEEL=/home/shared_tw/laij_team/jp_audio_related/yongmin/audio-bench/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
G=$(visible_gpus 0)
test "$(echo "$G" | tr , '\n' | wc -l)" -eq 1
rocm_docker "$G" "
  pip install --no-deps '$WHEEL'
  python -c 'import causal_conv1d'
  OMP_NUM_THREADS=2 python -u -m antidoom.audio_mine -c '$CONFIG' --model '$MODEL' \
    --input-jsonl '$DATA/wav/manifest.jsonl' --output-dir '$OUT' --temp '$TEXT_TEMP' \
    --max-steps '$MAX_STEPS' --shard '$SHARD' --num-shards '$NUM_SHARDS' \
    2>&1 | tee '$OUT/worker-$SHARD-single-resume.log'
  chown -R $(id -u):$(id -g) '$OUT'
"
.venv/bin/python scripts/audio/summarize_manifest.py "$DATA/wav/manifest.jsonl" "$OUT"
