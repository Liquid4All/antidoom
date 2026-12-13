"""Qualify the native two-hop minimum on real short USER clips and exact preference replay."""

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch

from antidoom.audio_ftpo_train import ContextBuilder, input_embeddings
from antidoom.audio_protocol import AudioProtocol, file_sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

    short = {
        "71d9a5e34a50ccd8adf62121d7bf88f981dbb0b96b73a7cb41402bb0b0568982",
        "44b785e0f633d587ba30e4d31ef3eaf0095fff7e1a4977197488ec818205bd0f",
    }
    cases = {}
    for path in sorted((args.source / "clips").glob("*.parquet")):
        rows = pq.read_table(path, columns=["chunk_id", "duration_s", "text"]).to_pylist()
        for row in rows:
            if row["chunk_id"] in short or ("normal" not in cases and (row["duration_s"] or 0) >= 0.1):
                label = row["chunk_id"] if row["chunk_id"] in short else "normal"
                cases[label] = path, row
        if short <= cases.keys() and "normal" in cases:
            break
    if len(cases) != 3:
        raise ValueError("required real short/normal USER canary clips not found")
    args.output.mkdir(parents=True, exist_ok=True)
    model = LFM2AudioModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    proc = LFM2AudioProcessor.from_pretrained(args.model, device="cuda").eval()
    protocol = AudioProtocol()
    system = "You are Claire, a personal in-car assistant."

    def chat_start():
        chat = ChatState(proc)
        chat.new_turn("system")
        chat.add_text(system)
        chat.end_turn()
        chat.new_turn("user")
        return chat

    reports = []
    for label, (path, row) in cases.items():
        key = row["chunk_id"]
        audio = pq.read_table(path, columns=["audio"], filters=[("chunk_id", "=", key)])["audio"][0].as_py()
        raw = args.output / f"{label}.wav"
        raw.write_bytes(audio)
        before = file_sha256(raw)
        samples, rate = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        wave = torch.from_numpy(samples.mean(1)).unsqueeze(0)
        old = chat_start()
        old_error = None
        try:
            old.add_audio(wave, rate)
        except ValueError as exc:
            old_error = str(exc)
        chat = chat_start()
        trace = protocol.add_user_audio(chat, wave, rate)
        if label == "normal":
            assert old_error is None and trace["zero_padding_samples"] == 0
            for name in ("text", "audio_in", "audio_in_lens", "audio_out", "modality_flag"):
                assert torch.equal(getattr(chat, name), getattr(old, name)), name
        else:
            assert old_error and "length 1" in old_error
            assert trace["resampled_samples"] == 186 and trace["prepared_samples"] == 320
            assert trace["zero_padding_samples"] == 134
        chat.end_turn()
        chat.new_turn("assistant")
        pair = {
            "system": system,
            "protocol": protocol.to_dict(),
            "prefix": [],
            "context_turns": [{"wav": str(raw), "passes": [], "input_audio": trace}],
        }
        rebuilt = ContextBuilder(model, proc).build(pair)
        for name in ("text", "audio_in", "audio_in_lens", "audio_out", "modality_flag"):
            assert torch.equal(getattr(chat, name), getattr(rebuilt, name)), name
        assert torch.isfinite(chat.audio_in).all()
        with torch.no_grad():
            output = model.lfm(inputs_embeds=input_embeddings(model, rebuilt), use_cache=False)
        assert torch.isfinite(output.last_hidden_state).all()
        assert file_sha256(raw) == before
        reports.append(
            {
                "chunk_id": key,
                "text": row["text"],
                "trace": trace,
                "legacy_rejected": old_error is not None,
                "replay_exact": True,
                "encoder_lfm_finite": True,
                "raw_wav_unchanged": True,
            }
        )
    report = {
        "model": str(args.model),
        "protocol": protocol.to_dict(),
        "cases": reports,
        "normal_input_exact": True,
        "native_minimum": "resample16k then right-pad to 2*hop_length",
    }
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
