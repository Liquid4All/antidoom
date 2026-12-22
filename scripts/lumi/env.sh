# shellcheck shell=bash
# Sourced by scripts/lumi/*.sh: the Lumi runtime venv (.venv-lumi) for native Lumi checkpoints on AMD (ROCm 7.2).
#
# Same pins as assistant-eval's scripts/sh/provision_lumi_jp.sh (the lumi-jp-audio eval backend that scored the
# bilingual SFT checkpoints): liquid-omni-eval's Lumi model code at the jp-general-lumi commit defining the
# lfm25_350m_jp variant, the Lumi card's runtime packages (torch ROCm 7.2, the LiquidAI transformers fork, flash-attn
# and aiter wheels), liquid-codec-private and PyAV for the training-identical 16 kHz resampling. On top: antidoom
# itself (--no-deps) and what its mining/FTPO modules import (peft, safetensors, datasets, ...). No Docker: the venv
# runs directly on the node.
set -euo pipefail
LUMI_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
LUMI_VENV="$LUMI_REPO/.venv-lumi"
LUMI_PY="$LUMI_VENV/bin/python"
CONFIG=${CONFIG:-configs/audio_amd.yaml}
export LUMI_OMNI_EVAL_COMMIT=60f8d5d1f558ba1a072ea9df7a83255a1de82695 # liquid-omni-eval jp-general-lumi
codec_commit=7052f05a50cd99ded8770f25f110ea08b5ac7f36                    # liquid-codec-private
transformers_spec="git+ssh://git@github.com/Liquid4All/transformers_private.git@469b1f1d7d127be0a53aafc0bbd8e6105584fac7"
toolcalling_spec="git+ssh://git@github.com/Liquid4All/LFM3ToolCalling.git@96a418afe4b9765f0ea0e7d870c6df8f52d2897f"
attn_wheels=/home/teams/audio/sbrought/flash-attn-py312-torch210-rocm71

lumi_provision() {
  if [ "${DITTOPILOT_CLUSTER:-amd}" != "amd" ]; then
    echo "[lumi] the Lumi runtime is pinned to ROCm wheels: run on the amd cluster" >&2
    return 1
  fi
  local marker="$LUMI_VENV/.lumi-$(sha1sum "${BASH_SOURCE[0]}" | cut -c1-12)"
  [ -f "$marker" ] && return 0
  [ -x "$LUMI_PY" ] || uv venv --python 3.12 "$LUMI_VENV"
  uv pip install --python "$LUMI_PY" --index-strategy unsafe-best-match \
    --index-url https://download.pytorch.org/whl/rocm7.2 --extra-index-url https://pypi.org/simple \
    'torch==2.11.0+rocm7.2' 'torchaudio==2.11.0+rocm7.2' jaxtyping beartype pyyaml soundfile numpy av \
    'peft==0.19.1' safetensors requests tqdm datasets \
    "$transformers_spec" "$toolcalling_spec" \
    "$attn_wheels/flash_attn-2.8.4-py3-none-any.whl" \
    "$attn_wheels/amd_aiter-0.1.11.post2.dev15+g428e8e761-cp312-cp312-linux_x86_64.whl"
  # flash-attn pulls PyPI's (CUDA) triton, which shares the `triton` package directory with torch's triton-rocm.
  uv pip uninstall --python "$LUMI_PY" triton
  local triton_rocm
  triton_rocm="$("$LUMI_PY" -c 'import importlib.metadata as m; print(m.version("triton-rocm"))')"
  uv pip install --python "$LUMI_PY" --reinstall --no-deps --index-url https://download.pytorch.org/whl/rocm7.2 \
    "triton-rocm==$triton_rocm"
  uv pip install --python "$LUMI_PY" --no-deps \
    "git+ssh://git@github.com/Liquid4All/liquid-codec-private.git@$codec_commit" \
    "liquid-omni-eval @ git+ssh://git@github.com/Liquid4All/liquid-omni-eval.git@$LUMI_OMNI_EVAL_COMMIT"
  uv pip install --python "$LUMI_PY" --no-deps -e "$LUMI_REPO"
  "$LUMI_PY" -c '
from liquid_omni_eval.models.lumi.variants import VARIANTS
import antidoom.lumi_mine, antidoom.lumi_ftpo_train, peft  # noqa: F401
v = VARIANTS["lfm25_350m_jp"]
assert (v.im_end, v.audio_start, v.text_end, v.mixed_start) == (7, 128, 130, 131), v
assert (v.interleaved_n_text, v.interleaved_n_audio) == (6, 9), v
print("[lumi] runtime ok, peft", peft.__version__)
'
  # The backbone config/weights LumiModel builds from (overwritten by model.pt): fetch once, before parallel workers.
  "$LUMI_PY" -c '
from huggingface_hub import snapshot_download
from liquid_omni_eval.models.lumi.variants import VARIANTS
v = VARIANTS["lfm25_350m_jp"]
print("[lumi] backbone", snapshot_download(v.backbone_repo, revision=v.backbone_revision))
'
  touch "$marker"
}

visible_gpus() {
  echo "${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-$1}}"
}
