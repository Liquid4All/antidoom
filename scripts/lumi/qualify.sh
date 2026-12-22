#!/usr/bin/env bash
# Qualify the Lumi antidoom implementation on CKPT with real USER audio from DATA (antidoom.lumi_qualify).
#   qualify.sh CKPT DATA OUT [ROWS]
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=$1 DATA=$2 OUT=$3 ROWS=${4:-12}
lumi_provision
mkdir -p "$OUT"
cd "$LUMI_REPO"
HIP_VISIBLE_DEVICES=$(visible_gpus 0 | cut -d, -f1) "$LUMI_PY" -u -m antidoom.lumi_qualify -c "$CONFIG" \
  --model "$MODEL" --input-jsonl "$DATA/wav/manifest.jsonl" --output-dir "$OUT" --rows "$ROWS" 2>&1 | tee "$OUT/qualify.log"
