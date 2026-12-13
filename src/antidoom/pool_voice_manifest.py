"""Route synthetic USER turns to the qualified native TTS engines without altering model context."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from antidoom.audio_protocol import file_sha256
from antidoom.english_tts_parts import split_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--language", choices=("en", "ja"), required=True)
    ap.add_argument("--split", choices=("train", "selection", "test"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.language == "en":
        config = args.bank / "voices-config.json"
        if file_sha256(config) != "1a45e4f46f9bf78fc30c3a6e9a72572dd6c40bf025c4f08f4c1b4959a10665bc":
            raise ValueError("English voice-plan identity differs")
        bank = json.loads(config.read_text())
        voices = bank["voices"]
        users = bank["user_voice_indices"]
        if users != list(range(106)) or len(voices) != 109:
            raise ValueError("unexpected English voice ordering")
        if any(not Path(voice["wav"]).is_file() for voice in voices):
            raise ValueError("missing English reference WAV")
        (args.output / "voices.json").write_text(json.dumps({"voices": voices}, indent=2))
        bank_hash = file_sha256(config)
    else:
        bank_path = args.bank / "bank.parquet"
        bank = pq.read_table(bank_path, columns=["voice_id", "pool", "frames_per_weight"]).to_pylist()
        median = sorted(row["frames_per_weight"] for row in bank)[len(bank) // 2]
        users = [
            row["voice_id"]
            for row in bank
            if row["pool"] == "user" and 0.5 * median <= row["frames_per_weight"] <= 2.5 * median
        ]
        if len(users) != 1270:
            raise ValueError(f"qualified Japanese USER pool has {len(users)} voices, expected1270")
        bank_hash = file_sha256(bank_path)
    manifest, contexts, seen = [], [], set()
    files = sorted((args.pool / "accepted").glob("*.parquet"))
    if not files:
        raise ValueError("pool has no accepted files")
    for path in files:
        for row in pq.read_table(path).to_pylist():
            cid = str(row["conversation_id"])
            if cid in seen:
                raise ValueError(f"duplicate pool ID {cid}")
            seen.add(cid)
            voice = users[
                int.from_bytes(hashlib.sha256(("dm3-antidoom-voice-v1/" + cid).encode()).digest()[:8], "little")
                % len(users)
            ]
            contexts.append(
                {
                    "conv_id": cid,
                    "system": row["system"],
                    "callee": row.get("callee") or [],
                    "user_turns": row["user_turns"],
                    "group": row["family"],
                    "source": row["shape"],
                    "split": args.split,
                }
            )
            for index, text in enumerate(row["user_turns"]):
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"empty USER turn: {cid}/{index}")
                parts = split_text(text) if args.language == "en" else [text]
                assert "".join(parts) == text
                for part_index, target in enumerate(parts):
                    spoken = target.strip() if args.language == "en" else target
                    if not spoken:
                        raise ValueError(f"empty USER synthesis chunk: {cid}/{index}/{part_index}")
                    identity = hashlib.sha256(
                        f"{args.language}/{cid}/{index}/{part_index}/{target}".encode()
                    ).hexdigest()
                    item = {
                        "conversation_id": cid,
                        "turn_index": index,
                        "part_index": part_index,
                        "role": "user",
                        "text": spoken,
                    }
                    if args.language == "en":
                        item.update(chunk_id=identity, voice=voice, target_text=target)
                    else:
                        item.update(id=identity, voice_id=voice, keep_audio=True)
                    manifest.append(item)
    output = args.output / "manifest.parquet"
    if args.language == "ja":
        pq.write_table(pa.Table.from_pylist(manifest), output)
        manifest_hash = file_sha256(output)
    else:
        directory = args.output / "manifest"
        directory.mkdir()
        hashes = []
        for start in range(0, len(manifest), 128):
            output = directory / f"items-{start // 128:05d}.parquet"
            pq.write_table(pa.Table.from_pylist(manifest[start : start + 128]), output)
            hashes.append(file_sha256(output))
        manifest_hash = hashlib.sha256("".join(hashes).encode()).hexdigest()
    with (args.output / "pool.jsonl").open("w") as stream:
        for row in contexts:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    binding = {
        "manifest_sha256": manifest_hash,
        "voice_bank_sha256": bank_hash,
        "language": args.language,
        "split": args.split,
        "conversations": len(contexts),
        "user_turns": sum(len(row["user_turns"]) for row in contexts),
        "synthesis_chunks": len(manifest),
        "english_chunk_policy": "dc3-plain-v1:488utf8bytes/320chars;lossless boundaries;direct PCM join"
        if args.language == "en"
        else None,
        "voice_count": len(users),
        "source_pool": str(args.pool),
        "source_bank": str(args.bank),
        "system_and_callee_unvoiced": True,
    }
    (args.output / "manifest-binding.json").write_text(json.dumps(binding, indent=2) + "\n")
    print(json.dumps(binding), flush=True)


if __name__ == "__main__":
    main()
