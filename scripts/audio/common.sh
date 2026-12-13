# shellcheck shell=bash
# Sourced by the scripts in this folder. Paths passed to them must lie under $MOUNT, which is
# bind-mounted into the container at the same path; so must this checkout.
SC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ANTIDOOM_REPO=$(cd "$SC/../.." && pwd)
IMAGE=${IMAGE:-vllm/vllm-openai-rocm:v0.33.0-rocm72}
MOUNT=${MOUNT:-/home/shared_tw}
LIQUID_AUDIO=${LIQUID_AUDIO:-liquid-audio==1.3.0}
CONFIG=${CONFIG:-configs/audio_amd.yaml}
AUG_PY="uv run --no-project -q --with pyarrow --with numpy --with audiomentations --with pyloudnorm --with soundfile --with scipy python -I"

# rocm_docker GPUS SCRIPT: run SCRIPT in $IMAGE from the repo root with antidoom and liquid-audio
# installed. --no-deps keeps the image's ROCm torch.
rocm_docker() {
  local gpus=$1 body=$2
  env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES docker run --rm --network=host --ipc=host --shm-size 64G \
    --group-add video --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
    -e HF_HOME -e HF_TOKEN -e PYTHONDONTWRITEBYTECODE=1 -e HIP_VISIBLE_DEVICES="$gpus" \
    -v "$MOUNT:$MOUNT" -v "$ANTIDOOM_REPO:$ANTIDOOM_REPO" -w "$ANTIDOOM_REPO" --entrypoint bash "$IMAGE" -c "
    set -euo pipefail
    pip install --no-deps -e .
    pip install --no-deps '$LIQUID_AUDIO'
    pip install einops librosa soundfile pyarrow peft==0.19.1 trl==1.2.0
    $body"
}

visible_gpus() {
  echo "${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-$1}}"
}
