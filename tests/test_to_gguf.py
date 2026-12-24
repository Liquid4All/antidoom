"""to_gguf.sh with stand-ins for the converter and llama-quantize: a Q8 main comes straight from a BF16 or FP32
checkpoint, and the finished bundle is checked."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import gguf_main
import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter, quants
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = "{{ shipped }}"
MAIN = "M-F16.gguf"

CONVERTER = """
import json, sys
from pathlib import Path
sys.path[:0] = {paths!r}
from test_to_gguf import write_gguf
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
with open({log!r}, "a") as f:
    f.write(json.dumps([sys.argv[1], args["--outtype"]]) + "\\n")
write_gguf(args["--outfile"], args["--outtype"], {{"tokenizer.chat_template": "hf"}})
"""


def write_gguf(path, outtype, strings=None, languages=None, numbers=None):
    writer = GGUFWriter(path, "lfm2")
    for key, text in (strings or {}).items():
        writer.add_string(key, text)
    for key, number in (numbers or {}).items():
        writer.add_uint32(key, number)
    if languages:
        writer.add_array("general.languages", languages)
    kind = GGMLQuantizationType[outtype.upper()]
    for i in range(3):
        writer.add_tensor(f"blk.{i}", quants.quantize(np.ones((4, 32), np.float32), kind), raw_dtype=kind)
    writer.add_tensor("norm", np.ones(32, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def run(tmp_path):
    llama, hf, shipped = tmp_path / "llama.cpp", tmp_path / "hf", tmp_path / "shipped"
    for d in (llama / "build-rocm/bin", hf, shipped):
        d.mkdir(parents=True)
    log = tmp_path / "converted.jsonl"
    (llama / "convert_hf_to_gguf.py").write_text(CONVERTER.format(paths=[str(ROOT / "tests"), str(ROOT / "scripts/audio")], log=str(log)))
    quantizer = llama / "build-rocm/bin/llama-quantize"
    quantizer.write_text(f"#!/bin/sh\necho '[\"quantizer\"]' >> {log}\n")
    quantizer.chmod(0o755)
    (hf / "config.json").write_text(json.dumps({"interleaved_n_text": 6, "interleaved_n_audio": 9}))
    save_file({"w": torch.ones(2, dtype=torch.bfloat16)}, hf / "model.safetensors")
    write_gguf(shipped / MAIN, "f16", {"tokenizer.chat_template": TEMPLATE, "funcforge.catalog": "x"}, ["ja", "en"])
    cadence = {"interleaved_n_text": 6, "interleaved_n_audio": 9}
    for kind in gguf_main.COMPANIONS:
        write_gguf(shipped / f"{kind}-M.gguf", "bf16", numbers=cadence if kind == "vocoder" else None)

    def go(**env):
        variables = {**os.environ, "LLAMA_CPP": str(llama), "HF": str(hf), "SHIPPED": str(shipped),
                     "OUT": str(tmp_path / "out"), "MAIN": MAIN, "LANGUAGES": "ja", "PY": sys.executable, **env}
        done = subprocess.run(["bash", str(ROOT / "scripts/audio/to_gguf.sh")], check=False, env=variables,
                              capture_output=True, text=True)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return done, calls

    go.hf, go.shipped, go.out = hf, shipped, tmp_path / "out"
    return go


def test_the_default_q8_request_never_reads_an_fp16_file(run):
    done, calls = run(Q8="1")
    assert done.returncode == 0, done.stdout + done.stderr
    # Both files are converted from the checkpoint; no quantizer reads one of them.
    assert calls == [[str(run.hf), "f16"], [str(run.hf), "q8_0"]]
    q8 = GGUFReader(run.out / "M-Q8_0.gguf")
    assert set(gguf_main.tensor_types(q8)) == {"Q8_0", "F32"}
    fields = gguf_main.kv(q8)
    # What the model is delivered for, not what the shipped file says.
    assert gguf_main.value(fields["general.languages"]) == ["ja"]
    assert gguf_main.value(fields["tokenizer.chat_template"]) == TEMPLATE
    receipt = json.loads((run.out / "bundle-q8_0.json").read_text())
    assert (receipt["problems"], receipt["source"]["dtypes"], receipt["interleave"]) == ([], {"BF16": 1}, [6, 9])
    assert set(receipt["companions"]) == set(gguf_main.COMPANIONS)


def test_a_q8_request_from_an_fp16_checkpoint_fails_before_converting(run):
    save_file({"w": torch.ones(2, dtype=torch.float16)}, run.hf / "model.safetensors")
    done, calls = run(Q8="1")
    assert done.returncode != 0 and calls == []
    assert "straight from BF16 or FP32" in done.stderr


def test_the_final_bundle_is_checked(run):
    write_gguf(run.shipped / "vocoder-M.gguf", "bf16")
    done, _ = run(Q8="1")
    assert done.returncode != 0 and "the vocoder interleaves [6, 12], the checkpoint [6, 9]" in done.stderr
    write_gguf(run.shipped / "vocoder-M.gguf", "f16", numbers={"interleaved_n_text": 6, "interleaved_n_audio": 9})
    done, _ = run(Q8="1")
    assert done.returncode != 0 and "vocoder-M.gguf is an F16 file" in done.stderr
    # An F16 bundle may hold it.
    assert run()[0].returncode == 0


def test_a_main_file_of_another_precision_language_or_template_is_refused(run):
    assert run()[0].returncode == 0
    main = run.out / "M-Q8_0.gguf"
    shutil.copy(run.out / MAIN, main)
    with pytest.raises(SystemExit) as failure:
        gguf_main.verify(str(main), "q8_0", str(run.hf), str(run.shipped / MAIN),
                         "en", str(run.out / "r.json"))
    assert "not Q8_0" in str(failure.value) and "general.languages is not en" in str(failure.value)


def test_a_missing_companion_fails(run):
    (run.shipped / "mmproj-M.gguf").unlink()
    done, calls = run()
    assert done.returncode != 0 and calls == [] and "mmproj" in done.stdout
