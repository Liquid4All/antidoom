#!/bin/bash
# Merged HF checkpoint -> GGUF dir that runs like the shipped model: the main GGUF converted from HF
# and stamped with the shipped main GGUF's metadata (funcforge.*, general.languages,
# tokenizer.chat_template, ...), plus symlinks to the shipped mmproj / vocoder / tokenizer GGUFs.
#
#   LLAMA_CPP=<Liquid4All/llama.cpp checkout> HF=<merged checkpoint> SHIPPED=<shipped GGUF dir> OUT=<dir> \
#     [MAIN=LFM2.5-Audio-1.5B-F16.gguf] [OUTTYPE=f16] [Q8=1] to_gguf.sh
#
# MAIN names the shipped main GGUF and the output; OUTTYPE should match its precision. Q8=1 also
# writes a Q8_0 main (needs LLAMA_CPP/build-rocm/bin/llama-quantize).
set -euo pipefail
LC=${LLAMA_CPP:?} HF=${HF:?} SHIPPED=${SHIPPED:?} OUT=${OUT:?}
MAIN=${MAIN:-LFM2.5-Audio-1.5B-F16.gguf}
OUTTYPE=${OUTTYPE:-f16}
SC=$(cd "$(dirname "$0")" && pwd)
PY="uv run -q --no-project --with torch --with transformers --with safetensors --with numpy --with sentencepiece --with $LC/gguf-py python"
mkdir -p "$OUT"
$PY "$LC/convert_hf_to_gguf.py" "$HF" --outtype "$OUTTYPE" --outfile "$OUT/raw-main.gguf" 2>&1 | tail -3
$PY "$SC/gguf_main.py" stamp "$OUT/raw-main.gguf" "$SHIPPED/$MAIN" "$OUT/$MAIN"
rm "$OUT/raw-main.gguf"
$PY "$SC/gguf_main.py" compare "$OUT/$MAIN" "$SHIPPED/$MAIN"
if [ "${Q8:-}" = 1 ]; then
  "$LC/build-rocm/bin/llama-quantize" "$OUT/$MAIN" "$OUT/${MAIN%-*}-Q8_0.gguf" Q8_0 2>&1 | tail -2
fi
for f in "$SHIPPED"/mmproj-*.gguf "$SHIPPED"/vocoder-*.gguf "$SHIPPED"/tokenizer-*.gguf; do
  ln -sfn "$f" "$OUT/$(basename "$f")"
done
ls -la "$OUT"
