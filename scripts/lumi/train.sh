#!/usr/bin/env bash
# FTPO on a native Lumi checkpoint (antidoom.lumi_ftpo_train) with collected preferences.
#   train.sh CKPT PAIRS_DIR FINAL STEPS SAVE_EVERY EPOCHS MAX_EXAMPLES
# FINAL and STEPS/step_N are native checkpoint directories (model.pt + config.yaml).
set -euo pipefail
source "$(dirname "$0")/env.sh"
MODEL=$1 PAIRS=$2 FINAL=$3 STEPS=$4 SAVE_EVERY=$5 EPOCHS=$6 MAX_EXAMPLES=$7
lumi_provision
OUT=${FINAL}_training
mkdir -p "$OUT"
G=$(visible_gpus 0,1,2,3,4,5,6,7)
NGPU=$(echo "$G" | tr , '\n' | wc -l)
cd "$LUMI_REPO"
HIP_VISIBLE_DEVICES=$G "$LUMI_VENV/bin/torchrun" --standalone --nproc_per_node="$NGPU" -m antidoom.lumi_ftpo_train \
  -c "$CONFIG" --model "$MODEL" --pairs "$PAIRS"/ftpo_pairs-*.jsonl --output-dir "$OUT" \
  --merged-output-dir "$FINAL" --step-checkpoints-dir "$STEPS" --save-every "$SAVE_EVERY" \
  --max-train-examples "$MAX_EXAMPLES" --num-epochs "$EPOCHS" --no-early-stopping 2>&1 | tee "$OUT/train.log"
