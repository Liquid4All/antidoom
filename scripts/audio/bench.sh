#!/bin/bash
# Audio loop bench: every held-out conversation under all 8 sound conditions, replayed through 8
# llama-liquid-audio-servers (one per GPU) the way the voice runtime runs it. Writes
# BENCH/runs/TAG/replay.jsonl, one row per (conversation, condition) with `loop`.
#
#   LLAMA_CPP=<llama.cpp checkout> BENCH=<bench dir> MODEL=<GGUF dir> TAG=<run name> \
#     [MAIN=LFM2.5-Audio-1.5B-F16.gguf] [REPO=<HF GGUF repo>] [VOICED=<dir> POOL=<dir>] bench.sh
#
# REPO downloads the GGUFs into MODEL first. VOICED and POOL (the held-out pool, voiced) build
# BENCH/bench_text.jsonl and BENCH/user_audio/ when BENCH has none. GUARD=1 cuts replies with the
# runtime's repetition guard; SAVE_AUDIO_DIR keeps the spoken replies. TOOL_FORMAT=wrapped sends tool
# results as a checkpoint trained on the tool response markers reads them. Every held-out pool row must be
# voiced as written, or no bench is built.
set -uo pipefail
GGUF_REPO=${REPO:-}  # common.sh sets REPO to this checkout
source "$(dirname "$0")/common.sh"
LC=${LLAMA_CPP:?} BENCH=${BENCH:?} MODEL=${MODEL:?} TAG=${TAG:?}
MAIN=${MAIN:-LFM2.5-Audio-1.5B-F16.gguf}
BIN=$LC/build-rocm/bin/llama-liquid-audio-server
if [ -n "$GGUF_REPO" ] && [ ! -f "$MODEL/$MAIN" ]; then
  uv run --no-project -q --with huggingface_hub python -I -c "import sys;from huggingface_hub import snapshot_download as s;s(sys.argv[1],local_dir=sys.argv[2],allow_patterns=['*.gguf','*.json','*.txt','README.md'])" "$GGUF_REPO" "$MODEL" || exit 1
fi
if [ ! -f "$BENCH/bench_text.jsonl" ]; then
  uv run --no-project -q --with pyarrow --with soundfile python -I "$SC/build_bench.py" "${VOICED:?no bench; set VOICED}" "${POOL:?no bench; set POOL}" "$BENCH" || exit 1
fi
echo "bench conversations $(wc -l < "$BENCH/bench_text.jsonl")"
if [ ! -f "$BENCH/wav/manifest.jsonl" ]; then
  $AUG_PY "$SC/augment.py" "$BENCH/user_audio" "$BENCH/bench_text.jsonl" "$SC/gtm_user_audio.py" "$BENCH/wav" || exit 1
fi
pick() { find "$MODEL/" -maxdepth 1 -name "$1-*.gguf" | sort | head -1; }
MMPROJ=$(pick mmproj) VOCODER=$(pick vocoder) SPEAKER=$(pick tokenizer)
RUN=$BENCH/runs/$TAG; mkdir -p "$RUN"
PORTS=""
for g in 0 1 2 3 4 5 6 7; do
  p=$((18100+g)); PORTS="$PORTS${PORTS:+,}$p"
  ( while :; do HIP_VISIBLE_DEVICES=$g "$BIN" -m "$MODEL/$MAIN" -mm "$MMPROJ" -mv "$VOCODER" --tts-speaker-file "$SPEAKER" \
        --ctx-size 16384 -ngl 99 --host 127.0.0.1 --port $p >> "$RUN/server-$g.log" 2>&1
      echo "server $g exited $? $(date)" >> "$RUN/server-$g.log"; sleep 2; done ) &
done
for p in ${PORTS//,/ }; do for _ in $(seq 1 120); do curl -s -o /dev/null "http://127.0.0.1:$p/" && break; sleep 5; done; done
grep -h -m1 -E 'ggml_cuda_init|CLIP using|audio_decoder_ggml_ctx' "$RUN"/server-*.log | sort | uniq -c
if grep -qE 'no ROCm-capable device|using CPU backend' "$RUN"/server-*.log; then
  echo "servers fell back to CPU"; pkill -f llama-liquid-audio-server; exit 1
fi
python3 -I "$SC/replay_srv.py" "$BENCH/wav/manifest.jsonl" "$BENCH/bench_text.jsonl" "$RUN/replay.jsonl" "$PORTS"
replayed=$?
echo "rows $(wc -l < "$RUN/replay.jsonl"); restarts $(grep -h 'exited' "$RUN"/server-*.log | wc -l)"
python3 -I - "$RUN/replay.jsonl" <<'P'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in rows if r["loop"] is not None]
print(f"loop rate {sum(r['loop'] for r in ok)}/{len(ok)} = {sum(r['loop'] for r in ok) / max(len(ok), 1):.2%}, errors {len(rows) - len(ok)}")
P
# shellcheck disable=SC2046
kill $(jobs -p) 2>/dev/null; pkill -f llama-liquid-audio-server; exit $replayed
