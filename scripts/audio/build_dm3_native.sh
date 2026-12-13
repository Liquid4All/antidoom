#!/usr/bin/env bash
# Build the qualified demo adapter in isolation; this CPU operation runs no inference.
set -euo pipefail
SOURCE=$1 OUT=$2
DEMO=ffc643fe83e7d2cc35c49bec1ee39f2152fd2b4c
LLAMA=cfd980c5354a873318984e8694b3e695da197742
IMAGE=vllm/vllm-openai-rocm:v0.33.0-rocm72
mkdir -p "$OUT"
python3 - "$SOURCE" "$DEMO" <<'PY'
import hashlib
import json
import pathlib
import sys

source = pathlib.Path(sys.argv[1])
identity = json.loads((source / "identity.json").read_text())
assert identity["commit"] == sys.argv[2]
with (source / "demo.bundle").open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == identity["bundle_sha256"]
PY
if [ ! -d "$OUT/source/.git" ]; then
  git clone --no-checkout "$SOURCE/demo.bundle" "$OUT/source"
fi
git -C "$OUT/source" checkout --detach "$DEMO"
git -C "$OUT/source" submodule update --init --recursive
test "$(git -C "$OUT/source" rev-parse HEAD)" = "$DEMO"
test "$(git -C "$OUT/source/vendor/llama.cpp" rev-parse HEAD)" = "$LLAMA"
# No GPU devices are exposed: HIP kernels are compiled explicitly for MI325X/gfx942.
docker run --rm --network=host --ipc=host \
  -v /home/shared_tw:/home/shared_tw --entrypoint bash "$IMAGE" -c '
  set -euo pipefail
  out=$1
  export DEBIAN_FRONTEND=noninteractive
  apt-get -qq update
  apt-get -qq install -y --no-install-recommends software-properties-common python3.10 python3-apt
  /usr/bin/python3.10 /usr/bin/add-apt-repository -y ppa:ubuntu-toolchain-r/test
  apt-get -qq update
  apt-get -qq install -y --no-install-recommends gcc-13 g++-13
  pip install "cmake==3.31.6" "ninja==1.11.1.4"
  gcc-13 --version
  cmake -S "$out/source" -B "$out/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DDEMO_WERROR=OFF -DGGML_HIP=ON \
    -DAMDGPU_TARGETS=gfx942 -DGPU_TARGETS=gfx942 -DGGML_NATIVE=OFF \
    -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
    -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc -no-pie"
  cmake --build "$out/build" --target inference_probe denso-demo -j 16
  chown -R "$2:$3" "$out"
' bash "$OUT" "$(id -u)" "$(id -g)"
python3 - "$OUT" "$DEMO" "$LLAMA" "$IMAGE" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
files = [root / "build/src/inference/inference_probe", root / "build/denso-demo"]
report = dict(zip(("demo_commit", "llama_commit", "container"), sys.argv[2:]))
report["backend"] = "HIP/gfx942"
report["host_compiler"] = "GCC13; static libstdc++/libgcc as in qualified Orin build"
report["inference_executed"] = False
report["binaries"] = {
    str(f.relative_to(root)): hashlib.file_digest(f.open("rb"), "sha256").hexdigest()
    for f in files
}
(root / "build-identity.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
PY
