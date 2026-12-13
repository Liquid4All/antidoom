"""Reconcile every voiced USER clip with its unchanged synthetic conversation and write canonical audio rows."""

import argparse
import io
import json
import wave
from collections import OrderedDict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from antidoom.english_tts_parts import join_wavs
from antidoom.native_tts_quarantine import POLICY, verified_unavailable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--voiced", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--language", choices=("en", "ja"), required=True)
    ap.add_argument("--technical-failure-policy", choices=("error-v1", POLICY), default="error-v1")
    args = ap.parse_args()
    pools = [json.loads(line) for line in (args.prepared / "pool.jsonl").open()]
    manifests = (
        [args.prepared / "manifest.parquet"]
        if args.language == "ja"
        else sorted((args.prepared / "manifest").glob("*.parquet"))
    )
    manifest = [row for file in manifests for row in pq.read_table(file).to_pylist()]
    identity = "id" if args.language == "ja" else "chunk_id"
    expected = {row[identity]: row for row in manifest}
    if len(expected) != len(manifest):
        raise ValueError("duplicate planned USER synthesis identity")
    if args.technical_failure_policy == POLICY and args.language != "en":
        raise ValueError("native technical quarantine is qualified only for the English engine")
    unavailable = verified_unavailable(args.voiced, set(expected)) if args.technical_failure_policy == POLICY else {}
    quarantined = {expected[key]["conversation_id"] for key in unavailable}
    files = (
        sorted(args.voiced.glob("part*/shard_*.parquet"))
        if args.language == "ja"
        else sorted((args.voiced / "clips").glob("*.parquet"))
    )
    clips, seen_clips = {}, set()
    for path in files:
        for index, row in enumerate(pq.read_table(path, columns=[identity, "text", "audio"]).to_pylist()):
            key = row[identity]
            if key not in expected or key in seen_clips:
                raise ValueError(f"unexpected/duplicate TTS clip {key}")
            seen_clips.add(key)
            if row["text"] != expected[key]["text"]:
                raise ValueError(f"TTS source text changed for {key}")
            audio = row.get("audio")
            if key in unavailable:
                if audio is not None:
                    raise ValueError(f"native unavailable clip contains fabricated audio: {key}")
                continue
            if not audio:
                raise ValueError(f"missing TTS waveform {key}; recover this clip before publication")
            with wave.open(io.BytesIO(audio)) as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getnframes() < wav.getframerate() / 10:
                    raise ValueError(f"invalid/short USER WAV {key}")
            clips[key] = (path, index)
    if seen_clips != set(expected) or set(clips) | set(unavailable) != set(expected):
        raise ValueError(f"TTS coverage {len(clips)}/{len(expected)}; missing {list(set(expected) - set(clips))[:10]}")
    by_turn = {}
    for key, row in expected.items():
        by_turn.setdefault((row["conversation_id"], row["turn_index"]), []).append((row["part_index"], key))
    for pool in pools:
        for index, text in enumerate(pool["user_turns"]):
            parts = sorted(by_turn[pool["conv_id"], index])
            if [i for i, _ in parts] != list(range(len(parts))):
                raise ValueError("missing/duplicate USER synthesis part")
            if "".join(expected[key].get("target_text", expected[key]["text"]) for _, key in parts) != text:
                raise ValueError("USER synthesis parts do not reconstruct the original text")
    cache = OrderedDict()

    def get_audio(key):
        path, index = clips[key]
        if path not in cache:
            cache[path] = pq.read_table(path, columns=["audio"])["audio"].to_pylist()
            if len(cache) > 8:
                cache.popitem(last=False)
        cache.move_to_end(path)
        return cache[path][index]

    def turn_audio(cid, index):
        parts = [get_audio(key) for _, key in sorted(by_turn[cid, index])]
        return join_wavs(parts) if args.language == "en" else parts[0]

    content = pa.struct([("modality", pa.string()), ("text", pa.string()), ("audio", pa.binary())])
    turn = pa.struct([("role", pa.string()), ("content", pa.list_(content))])
    schema = pa.schema(
        [("conversation_id", pa.string()), ("text_chat", pa.list_(turn)), ("audio_chat", pa.list_(turn))]
    )
    published = [pool for pool in pools if pool["conv_id"] not in quarantined]
    if not published:
        raise ValueError("no complete USER conversations remain")
    args.output.mkdir(parents=True, exist_ok=False)
    with pq.ParquetWriter(args.output / "voiced.parquet", schema) as writer:
        for start in range(0, len(published), 64):
            batch = []
            for pool in published[start : start + 64]:
                text_chat, audio_chat = [], []
                for index, text in enumerate(pool["user_turns"]):
                    text_chat.append({"role": "user", "content": [{"modality": "text", "text": text, "audio": None}]})
                    audio_chat.append(
                        {
                            "role": "user",
                            "content": [
                                {"modality": "audio", "text": text, "audio": turn_audio(pool["conv_id"], index)}
                            ],
                        }
                    )
                batch.append({"conversation_id": pool["conv_id"], "text_chat": text_chat, "audio_chat": audio_chat})
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    with (args.output / "bench_text.jsonl").open("w") as stream:
        for pool in published:
            stream.write(json.dumps(pool, ensure_ascii=False) + "\n")
    with (args.output / "quarantined-conversations.jsonl").open("w") as stream:
        for pool in pools:
            if pool["conv_id"] in quarantined:
                proof = {
                    key: rows
                    for key, rows in unavailable.items()
                    if expected[key]["conversation_id"] == pool["conv_id"]
                }
                stream.write(
                    json.dumps({"policy": POLICY, "context": pool, "unavailable_attempts": proof}, ensure_ascii=False)
                    + "\n"
                )
    report = {
        "planned_conversations": len(pools),
        "conversations": len(published),
        "planned_user_turns": sum(len(row["user_turns"]) for row in pools),
        "user_turns": sum(len(row["user_turns"]) for row in published),
        "quarantined_conversations": len(quarantined),
        "unavailable_chunks": len(unavailable),
        "native_clip_records": len(seen_clips),
        "quarantined_synthesis_chunks": sum(row["conversation_id"] in quarantined for row in expected.values()),
        "technical_failure_policy": args.technical_failure_policy,
        "synthesis_chunks": len(expected),
        "covered": len(clips),
        "id_mismatches": 0,
        "text_mismatches": 0,
        "system_and_callee_unvoiced": True,
    }
    (args.output / "assembly-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
