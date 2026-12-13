#!/usr/bin/env bash
# A narrow decoder smoke: production Model, first USER turn, canned tool responses.
set -euo pipefail
MODEL=$1 RUNTIME=$2 SOURCE=$3 OUT=$4
IMAGE=vllm/vllm-openai-rocm:v0.33.0-rocm72
G=${HIP_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-0}}
G=${G%%,*}
mkdir -p "$OUT/cases"
.venv/bin/python - "$SOURCE" "$OUT" <<'PY'
import hashlib
import json
import pathlib
import sys

import pyarrow.parquet as pq

source, out = map(pathlib.Path, sys.argv[1:])
rows = [json.loads(line) for line in (source / "bench_text.jsonl").open()]
chosen = []
for shape in ("base", "long_profile", "long_utterance", "long_conversation", "all_long"):
    eligible = [r for r in rows if r["source"] == shape and not r.get("callee")]
    chosen.append(min(eligible, key=lambda r: hashlib.sha256(r["conv_id"].encode()).digest()))
audio = {
    row["conversation_id"]: row["audio_chat"][0]["content"][0]["audio"]
    for row in pq.read_table(source / "voiced.parquet").to_pylist()
    if row["conversation_id"] in {r["conv_id"] for r in chosen}
}
for i, row in enumerate(chosen):
    case = out / "cases" / f"{i:02d}"
    case.mkdir()
    (case / "user.wav").write_bytes(audio[row["conv_id"]])
    (case / "system.txt").write_text(row["system"])
    (case / "source.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
PY
env -u HIP_VISIBLE_DEVICES -u ROCR_VISIBLE_DEVICES docker run --rm --network=host --ipc=host \
  --group-add video --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="$G" -v /home/shared_tw:/home/shared_tw \
  --entrypoint bash "$IMAGE" -c '
  set -euo pipefail
  runtime=$1 model=$2 out=$3
  for case in "$out"/cases/*; do
    set +e
    timeout 900 "$runtime/build/src/inference/inference_probe" \
      --audio "$model" --wav "$case/user.wav" --n-ctx 16384 --max-tokens 4096 \
      --prompt-file "$case/system.txt" --out "$case/reply.wav" 2>&1 | tee "$case/probe.log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "$rc" > "$case/exit-code.txt"
  done
  chown -R "$4:$5" "$out"
' bash "$RUNTIME" "$MODEL" "$OUT" "$(id -u)" "$(id -g)"
.venv/bin/python - "$OUT" "$RUNTIME" "$MODEL" <<'PY'
import json
import pathlib
import re
import sys
import wave

out, runtime, model = map(pathlib.Path, sys.argv[1:])
results = []
for case in sorted((out / "cases").iterdir()):
    log = (case / "probe.log").read_text(errors="replace")
    source = json.loads((case / "source.json").read_text())
    row = {
        "case": case.name,
        "conversation_id": source["conv_id"],
        "shape": source["source"],
        "exit_code": int((case / "exit-code.txt").read_text()),
        "speech_completed": bool(re.search(r"speech:.*\n\s+completed \(usable=", log)),
        "gpu_backend_observed": "ROCm" in log or "HIP" in log,
        "waveform_present": (case / "reply.wav").is_file(),
    }
    if row["waveform_present"]:
        with wave.open(str(case / "reply.wav")) as wav:
            row.update(sample_rate=wav.getframerate(), channels=wav.getnchannels(), samples=wav.getnframes())
            row["seconds"] = wav.getnframes() / wav.getframerate()
    results.append(row)
report = {
    "runtime": json.loads((runtime / "build-identity.json").read_text()),
    "model": str(model),
    "scope": "production native Model first-turn decoder smoke; five frozen selection shapes",
    "tool_round_limit": 4,
    "tool_results": 'canned [{"status":"ok"}]',
    "tests_incoming_events": False,
    "tests_multiturn_history": False,
    "independent_crop_oracle": False,
    "intelligibility_evaluated": False,
    "cases": results,
}
(out / "native-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
if any(row["exit_code"] for row in results):
    raise SystemExit("native process failed; inspect retained case logs")
PY
