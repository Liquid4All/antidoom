#!/bin/bash
# Mine FTPO pairs from an LFM2.5-Audio HF checkpoint answering the voiced pool, one part per node.
#
#   VOICED=<TTS output dir> POOL=<pool accepted/ dir> WORK=<work dir> [REST=1] \
#     [MAX_QUARANTINED=0.01] mine.sh HF_CHECKPOINT PART PARTS [PROCS_PER_GPU] [TEMP]
#
# The first job to arrive maps the voiced rows back to the pool (WORK/pool_text.jsonl,
# WORK/user_audio-part*/); every job then augments its part with 2 of 5 sound conditions per
# conversation and mines it with PROCS_PER_GPU processes on each GPU.
# REST=1 mines the 3 conditions the first pass left out, into separate dirs. The job fails when a pool
# row is not voiced as written (up to MAX_QUARANTINED of them are left out instead, listed in
# WORK/quarantine.jsonl) or when any mining process fails; submit it again to run what is missing.
set -uo pipefail
source "$(dirname "$0")/common.sh"
VOICED=${VOICED:?} POOL=${POOL:?} WORK=${WORK:?}
MODEL=$1 PART=$2 PARTS=$3 PROCS=${4:-3} TEMP=${5:-0.1}
SUF=${REST:+-rest}
WAV=$WORK/wav-part$PART$SUF
OUT=$WORK/mined-t$TEMP$SUF/part$PART
mkdir -p "$WORK" "$OUT"
if mkdir "$WORK/.building" 2>/dev/null; then
  rm -rf "$WORK.tmp"
  if uv run --no-project -q --with pyarrow --with soundfile python -I "$SC/build_bench.py" "$VOICED" "$POOL" "$WORK.tmp" \
      --parts "$PARTS" --max-quarantined "${MAX_QUARANTINED:-0.01}" \
    && mv "$WORK.tmp/bench_text.jsonl" "$WORK/pool_text.jsonl" && mv "$WORK.tmp"/user_audio-part* "$WORK.tmp/quarantine.jsonl" "$WORK/" \
    && rmdir "$WORK.tmp"; then
    touch "$WORK/.built"
  else
    # Lets the waiting jobs stop, and the next submission try again.
    rmdir "$WORK/.building"
    exit 1
  fi
else
  until [ -f "$WORK/.built" ]; do
    [ -d "$WORK/.building" ] || { echo "the job mapping the voiced rows failed"; exit 1; }
    sleep 60
  done
fi
if [ ! -f "$WAV/manifest.jsonl" ]; then
  $AUG_PY "$SC/augment.py" "$WORK/user_audio-part$PART" "$WORK/pool_text.jsonl" "$SC/gtm_user_audio.py" "$WAV" \
    clean,aug,slow,phone,reverb 2 ${REST:+rest} || exit 1
fi
wc -l "$WAV/manifest.jsonl"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
N=$(( $(echo "$G" | tr , '\n' | wc -l) * PROCS ))
rocm_docker "$G" "
  i=0; pids=; for g in \$(echo $G | tr , ' '); do for p in \$(seq 1 $PROCS); do
    HIP_VISIBLE_DEVICES=\$g python -m antidoom.audio_mine -c $CONFIG --model $MODEL \
      --input-jsonl $WAV/manifest.jsonl --output-dir $OUT --temp $TEMP --shard \$i --num-shards $N > $OUT/log-\$i.txt 2>&1 &
    pids=\"\$pids \$!\"; i=\$((i+1)); done; done
  failed=0; for pid in \$pids; do wait \$pid || failed=\$((failed+1)); done
  chown -R $(id -u):$(id -g) $OUT
  echo generations \$(cat $OUT/generations-*.jsonl | wc -l) pairs \$(cat $OUT/ftpo_pairs-*.jsonl | wc -l) failed processes \$failed
  [ \$failed = 0 ]"
