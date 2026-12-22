#!/usr/bin/env bash
# Replay a condition manifest with a native Lumi checkpoint (antidoom.lumi_mine), PROCS workers per GPU, then check
# coverage and summarize with scripts/audio/summarize_manifest.py.
#   rollout.sh CKPT DATA OUT TEXT_TEMP PROCS MAX_STEPS [LIMIT]
# DATA holds wav/manifest.jsonl (antidoom conditions layout). LIMIT > 0 replays only the first LIMIT rows (smoke runs).
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=$1 DATA=$2 OUT=$3 TEXT_TEMP=$4 PROCS=$5 MAX_STEPS=$6 LIMIT=${7:-0}
lumi_provision
mkdir -p "$OUT"
MANIFEST="$DATA/wav/manifest.jsonl"
if [ "$LIMIT" -gt 0 ]; then
  head -n "$LIMIT" "$MANIFEST" > "$OUT/manifest.jsonl"
  MANIFEST="$OUT/manifest.jsonl"
fi
G=$(visible_gpus 0,1,2,3,4,5,6,7)
N=$(( $(echo "$G" | tr , '\n' | wc -l) * PROCS ))
echo "lumi rollout: GPUs=$G workers=$N manifest=$MANIFEST ($(wc -l < "$MANIFEST") rows)"
cd "$LUMI_REPO"
pids=(); i=0
for g in $(echo "$G" | tr , ' '); do
  for _ in $(seq 1 "$PROCS"); do
    OMP_NUM_THREADS=2 HIP_VISIBLE_DEVICES=$g "$LUMI_PY" -u -m antidoom.lumi_mine -c "$CONFIG" \
      --model "$MODEL" --input-jsonl "$MANIFEST" --output-dir "$OUT" \
      --temp "$TEXT_TEMP" --max-steps "$MAX_STEPS" --shard $i --num-shards "$N" > "$OUT/worker-$i.log" 2>&1 &
    pids+=($!); i=$((i+1))
  done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if [ "$rc" -ne 0 ]; then
  for f in "$OUT"/worker-*.log; do echo "== $f"; tail -5 "$f"; done
fi
"$LUMI_PY" scripts/audio/summarize_manifest.py "$MANIFEST" "$OUT"
exit $rc
