#!/bin/bash
# Build a causal-conv1d wheel for gfx942 against the training image's torch into WHEEL_DIR, and check
# it against a plain depthwise conv1d. train.sh installs it; the image has no ROCm build of it.
#
#   WHEEL_DIR=<dir under $MOUNT> build_causal_conv1d.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
WHEEL_DIR=${WHEEL_DIR:?}
REV=cd81f04
mkdir -p "$WHEEL_DIR"
G=$(visible_gpus 0)
env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES docker run --rm --network=host --ipc=host --shm-size 16G \
  --group-add video --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="${G%%,*}" -v "$MOUNT:$MOUNT" -w /tmp --entrypoint bash "$IMAGE" -c "
  set -euo pipefail
  git clone -q https://github.com/Dao-AILab/causal-conv1d.git && cd causal-conv1d && git checkout -q $REV
  # setup.py adds --offload-arch=native unless HIP_ARCHITECTURES is set.
  CAUSAL_CONV1D_FORCE_BUILD=TRUE HIP_ARCHITECTURES=gfx942 PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=16 \
    pip wheel --no-build-isolation --no-deps -w $WHEEL_DIR . > /tmp/build.log 2>&1 || { tail -40 /tmp/build.log; exit 1; }
  pip install -q --no-deps $WHEEL_DIR/causal_conv1d-*.whl
  python - <<'P'
import torch
from causal_conv1d import causal_conv1d_fn
x = torch.randn(1, 64, 128, device='cuda', dtype=torch.bfloat16)
w = torch.randn(64, 3, device='cuda', dtype=torch.bfloat16)
y = causal_conv1d_fn(x, w, None)
ref = torch.nn.functional.conv1d(torch.nn.functional.pad(x.float(), (2, 0)), w.float().unsqueeze(1), groups=64)
err = (y.float() - ref).abs().max().item()
print('max abs err vs reference', err)
assert err < 0.1
P
  chown -R $(id -u):$(id -g) $WHEEL_DIR"
ls -la "$WHEEL_DIR"
