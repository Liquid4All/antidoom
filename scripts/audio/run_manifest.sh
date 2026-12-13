#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
MODEL=$1 DATA=$2 OUT=$3 TEXT_TEMP=$4 PROCS=$5 MAX_STEPS=$6
NODES=${SLURM_JOB_NUM_NODES:-1}
if [ "$NODES" -gt 1 ] && [ "${7:-}" != worker ]; then
  srun --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 --kill-on-bad-exit=1 bash "$0" "$@" worker
  .venv/bin/python scripts/audio/summarize_manifest.py "$DATA/wav/manifest.jsonl" "$OUT"
  exit 0
fi
LIQUID_AUDIO=/home/shared_tw/laij_team/experiments/albert/dc3-antidoom-20261213/deps/liquid-audio
WHEEL=/home/shared_tw/laij_team/jp_audio_related/yongmin/audio-bench/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
mkdir -p "$OUT"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
LOCAL_N=$(( $(echo "$G" | tr , '\n' | wc -l) * PROCS ))
N=$((LOCAL_N * NODES))
OFFSET=$(( ${SLURM_NODEID:-0} * LOCAL_N ))
echo "rollout node ${SLURM_NODEID:-0}/$NODES: GPUs=$G workers=$LOCAL_N offset=$OFFSET total=$N"
rocm_docker "$G" "
  pip install --no-deps '$WHEEL'
  python -c 'import causal_conv1d'
  pids=(); i=$OFFSET
  for g in \$(echo '$G' | tr , ' '); do
    for p in \$(seq 1 '$PROCS'); do
      OMP_NUM_THREADS=2 HIP_VISIBLE_DEVICES=\$g python -u -m antidoom.audio_mine -c '$CONFIG' \
        --model '$MODEL' --input-jsonl '$DATA/wav/manifest.jsonl' --output-dir '$OUT' \
        --temp '$TEXT_TEMP' --max-steps '$MAX_STEPS' --shard \$i --num-shards '$N' > '$OUT'/worker-\$i.log 2>&1 &
      pids+=(\$!); i=\$((i+1))
    done
  done
  rc=0
  for pid in \"\${pids[@]}\"; do wait \"\$pid\" || rc=1; done
  chown -R $(id -u):$(id -g) '$OUT'
  exit \$rc
"
if [ "${7:-}" != worker ]; then
  .venv/bin/python scripts/audio/summarize_manifest.py "$DATA/wav/manifest.jsonl" "$OUT"
fi
