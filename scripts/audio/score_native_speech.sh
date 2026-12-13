#!/usr/bin/env bash
# Independent ASR diagnostics over policy-aware playback WAVs, without trimming or gating.
set -euo pipefail
SOURCE=$1 ASR=$2 OUT=$3 LANGUAGE=$4
REVISION=91dcb0605daf65f88dbb04fef015c423241d941d
test "$(basename "$ASR")" = "$REVISION"
test -f "$ASR/config.json"
mkdir -p "$OUT"
if [ "$LANGUAGE" = en ]; then
  REPO=zonos2-engine
  COMMIT=d79dec2a0e709c5463caa7ea63ae9c5c9dac80f9
  PY=/home/shared_tw/laij_team/zonos2/runtime/env-edf94767e19fa5a0/bin/python
else
  REPO=omnivoice-engine
  COMMIT=15c80484e285ec32e9600f20faea19186005c5d7
  PY=/home/shared_tw/laij_team/omnivoice/runtime/env-6d843e9c847263d4/bin/python
fi
git clone --no-checkout "git@github.com:Liquid4All/$REPO.git" "$OUT/engine"
git -C "$OUT/engine" checkout --detach "$COMMIT"
test "$(git -C "$OUT/engine" rev-parse HEAD)" = "$COMMIT"
.venv/bin/python - "$SOURCE" "$OUT" "$ASR" "$COMMIT" <<'PY'
import json
import pathlib
import re
import sys

source, out = map(pathlib.Path, sys.argv[1:3])
records, excluded = [], []
for case in sorted((source / "cases").iterdir()):
    log = (case / "probe.log").read_text(errors="replace")
    match = re.search(r'^speech: (".*")$', log, re.MULTILINE)
    text = re.sub(r"<\|[^|]*\|>", "", json.loads(match[1])).strip() if match else ""
    if not text or text == "<pass>":
        decisions = [json.loads(value) for value in re.findall(r'^decision\[\d+\]: (".*")$', log, re.MULTILINE)]
        if text == "<pass>" or "<pass>" in decisions:
            reason = "intentional pass"
        elif not match and len(decisions) == 4 and len(re.findall(
            r'^decision\[\d+\]: ".*"\n\s+completed \(usable=true\)', log, re.MULTILINE
        )) == 4:
            reason = "native probe exhausted its four decision rounds before speech"
        else:
            reason = "empty emitted spoken text" if match else "no speech pass; inspect native case result"
        excluded.append({"id": case.name, "reason": reason})
        continue
    # Missing/empty WAVs remain eligible so the scorer records loading/signal failures.
    records.append({"id": case.name, "text": text, "audio": str(case / "reply.wav")})
with (out / "manifest.jsonl").open("w") as stream:
    for row in records:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
report = {
    "source": str(source),
    "asr_snapshot": sys.argv[3],
    "scorer_commit": sys.argv[4],
    "native_cases": len(records) + len(excluded),
    "spoken_references": len(records),
    "excluded_from_text_comparison": excluded,
    "playback_wav_modified": False,
    "reference_used_for_transcription": False,
    "quality_gate": False,
}
(out / "diagnostic-scope.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
PY
export HF_HOME=/home/shared_tw/cache/_shared/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_BLAS_PREFER_HIPBLASLT=0 TORCH_BLAS_PREFER_CUBLASLT=0 ROCBLAS_USE_HIPBLASLT=0
cd "$OUT/engine"
"$PY" - "$REVISION" <<'PY'
import sys

from eval.asr import Granite

assert Granite.revision == sys.argv[1]
assert Granite.model_id == "ibm-granite/granite-speech-5.0-470m-turboctc"
PY
if [ -s "$OUT/manifest.jsonl" ]; then
  "$PY" -m eval.score "$OUT/manifest.jsonl" --out "$OUT/scores.parquet" --no-sim --no-utmos
fi
