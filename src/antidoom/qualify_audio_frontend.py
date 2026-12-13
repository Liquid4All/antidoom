"""Compare legacy and v3 frontend tensors and RNG consumption on frozen held-out WAVs."""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch

from antidoom.audio_protocol import AudioProtocol, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from liquid_audio import ChatState, LFM2AudioProcessor

    rows = [json.loads(line) for line in args.manifest.open()]
    if any(row["split"] not in {"selection", "test"} for row in rows):
        raise ValueError("qualification expects frozen held-out inputs")
    paths = sorted({path for row in rows for path in row["wavs"]})
    proc = LFM2AudioProcessor.from_pretrained(args.model, device="cuda").eval()
    protocol = AudioProtocol()
    rng_consuming = 0
    for index, path in enumerate(paths, 1):
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.mean(1)).unsqueeze(0)
        cpu_before, gpu_before = torch.get_rng_state(), torch.cuda.get_rng_state()
        old = ChatState(proc)
        old.new_turn("user")
        old.add_audio(wave, rate)
        cpu_after, gpu_after = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.set_rng_state(cpu_before)
        torch.cuda.set_rng_state(gpu_before)
        new = ChatState(proc)
        new.new_turn("user")
        trace = protocol.add_user_audio(new, wave, rate)
        assert trace["zero_padding_samples"] == 0, path
        for field in ("text", "audio_in", "audio_in_lens", "audio_out", "modality_flag"):
            assert torch.equal(getattr(old, field), getattr(new, field)), (path, field)
        assert torch.equal(cpu_after, torch.get_rng_state()), (path, "CPU RNG")
        assert torch.equal(gpu_after, torch.cuda.get_rng_state()), (path, "GPU RNG")
        rng_consuming += not (torch.equal(cpu_before, cpu_after) and torch.equal(gpu_before, gpu_after))
        if index % 100 == 0:
            print(f"frontend tensors/RNG exact {index}/{len(paths)}", flush=True)
    report = {
        "manifest_sha256": file_sha256(args.manifest),
        "model": str(args.model),
        "protocol": protocol.to_dict(),
        "waveforms": len(paths),
        "all_tensors_exact": True,
        "rng_consumption_exact": True,
        "rng_consuming_inputs": rng_consuming,
        "scope": "non-short held-out frontend only; no claim of bitwise full-rollout determinism",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
