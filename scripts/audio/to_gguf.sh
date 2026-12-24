#!/bin/bash
# Merged HF checkpoint -> GGUF dir that runs like the shipped model: the main GGUF converted from HF
# and stamped with the shipped main GGUF's metadata (funcforge.*, tokenizer.chat_template, ...), plus
# symlinks to the shipped mmproj / vocoder / tokenizer GGUFs. The result is checked before it exits
# (gguf_main.py verify), and OUT/bundle-<precision>.json records what was checked.
#
#   LLAMA_CPP=<Liquid4All/llama.cpp checkout> HF=<merged checkpoint> SHIPPED=<shipped GGUF dir> OUT=<dir> \
#     LANGUAGES=<ja | en | ja,en> [MAIN=LFM2.5-Audio-1.5B-F16.gguf] [OUTTYPE=f16] [Q8=1] [COMPANIONS=<dir>] to_gguf.sh
#
# MAIN names the shipped main GGUF and the output; OUTTYPE should match its precision. LANGUAGES is what
# the model is delivered for, whatever the shipped GGUF says. Q8=1 also writes a Q8_0 main, converted
# straight from HF, which must then be BF16 or FP32: no FP16 file is ever its source. COMPANIONS holds
# the mmproj / vocoder / tokenizer files when they are not SHIPPED's.
set -euo pipefail
LC=${LLAMA_CPP:?} HF=${HF:?} SHIPPED=${SHIPPED:?} OUT=${OUT:?} LANGUAGES=${LANGUAGES:?}
MAIN=${MAIN:-LFM2.5-Audio-1.5B-F16.gguf}
OUTTYPE=${OUTTYPE:-f16}
COMPANIONS=${COMPANIONS:-$SHIPPED}
SC=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-"uv run -q --no-project --with torch --with transformers --with safetensors --with numpy --with sentencepiece --with $LC/gguf-py python"}
mkdir -p "$OUT"
for kind in mmproj vocoder tokenizer; do
  files=("$COMPANIONS/$kind"-*.gguf)
  [ "${#files[@]}" = 1 ] && [ -f "${files[0]}" ] || { echo "$COMPANIONS must hold one $kind-*.gguf"; exit 1; }
  ln -sfn "$(realpath "${files[0]}")" "$OUT/$(basename "${files[0]}")"
done

# convert TYPE NAME: HF -> OUT/NAME at TYPE, stamped and checked.
convert() {
  $PY "$LC/convert_hf_to_gguf.py" "$HF" --outtype "$1" --outfile "$OUT/raw-main.gguf" 2>&1 | tail -3
  $PY "$SC/gguf_main.py" stamp "$OUT/raw-main.gguf" "$SHIPPED/$MAIN" "$OUT/$2" "$LANGUAGES"
  rm "$OUT/raw-main.gguf"
  $PY "$SC/gguf_main.py" verify "$OUT/$2" "$1" "$HF" "$SHIPPED/$MAIN" "$LANGUAGES" "$OUT/bundle-$1.json"
}

if [ "${Q8:-}" = 1 ]; then
  $PY "$SC/gguf_main.py" require-source "$HF"
fi
convert "$OUTTYPE" "$MAIN"
$PY "$SC/gguf_main.py" compare "$OUT/$MAIN" "$SHIPPED/$MAIN"
if [ "${Q8:-}" = 1 ]; then
  convert q8_0 "${MAIN%-*}-Q8_0.gguf"
fi
ls -la "$OUT"
