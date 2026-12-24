"""Map a voiced loop-prompt pool back to its pool rows: OUT/bench_text.jsonl + user_audio/.

    build_bench.py VOICED_DIR POOL_DIR OUT [--parts N] [--max-quarantined SHARE]

VOICED_DIR: the TTS output parquets (`text_chat`, `audio_chat`). POOL_DIR: the pool's `accepted/`
parquets (assistant-data-gen `loop_prompt_pool`). A voiced row's conversation id is its
`conversation_id` column when the TTS kept one, else the "Conversation <id>." the English pool
writes into the system turn. A pool row's `callee` events (system messages the model answers before
the first user turn; never voiced) are carried along, empty for a pool without the column. With --parts, user
audio is split into user_audio-part{k}/ so each part can be augmented and mined on its own node.

Every pool row must come back voiced, once, with exactly its user turns and audio for each. A conversation that
does not is left out whole and written to OUT/quarantine.jsonl with the reason; the run fails when they are more
than --max-quarantined of the pool (default 0, so a held-out bench is complete or does not exist). An id the pool
does not hold, or one that comes twice, always fails. bench_text.jsonl is written last, only on success.
"""
import argparse
import io
import json
import re
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

POOL_COLUMNS = ("conversation_id", "family", "shape", "system", "user_turns", "callee")
SCHEMA = pa.schema([("conversation_id", pa.string()), ("audio_chat", pa.list_(pa.struct([
    ("role", pa.string()), ("content", pa.list_(pa.struct([("modality", pa.string()), ("audio", pa.binary())])))])))])


def read(path, columns):
    names = pq.read_schema(path).names
    return pq.read_table(path, columns=[c for c in columns if c in names]).to_pylist()


def read_pool(pool):
    rows = {}
    for f in sorted(pool.rglob("*.parquet")):
        for r in read(f, POOL_COLUMNS):
            if r["conversation_id"] in rows:
                raise SystemExit(f"the pool holds {r['conversation_id']} twice")
            rows[r["conversation_id"]] = r
    if not rows:
        raise SystemExit(f"no pool rows in {pool}")
    return rows


def voiced_id(row):
    if row.get("conversation_id"):
        return row["conversation_id"]
    m = re.search(r"Conversation (\S+)\.", row["text_chat"][0]["content"][0]["text"])
    return m.group(1) if m else None


def has_sound(audio):
    try:
        return bool(audio) and sf.info(io.BytesIO(audio)).frames > 0
    except sf.LibsndfileError:
        return False


def problem(row, wavs, source):
    """Why a voiced row cannot stand for its pool row, or None."""
    spoken = [m["content"][0]["text"] for m in row["text_chat"] if m["role"] == "user"]
    if len(wavs) != len(source["user_turns"]):
        return f"{len(wavs)} audio turns for {len(source['user_turns'])} user turns"
    if spoken != source["user_turns"]:
        return "the voiced user text differs from the pool's"
    silent = [i for i, w in enumerate(wavs) if not has_sound(w)]
    return f"no audio in user turns {silent}" if silent else None


def build(voiced, pool, out, parts=0, max_quarantined=0.0):
    source = read_pool(pool)
    writers = []
    for k in range(max(parts, 1)):
        d = out / (f"user_audio-part{k}" if parts else "user_audio")
        d.mkdir(parents=True, exist_ok=True)
        writers.append(pq.ParquetWriter(d / "part-00000.parquet", SCHEMA))
    texts, quarantined, seen = [], {}, set()
    # Vocalized parquets hold ~8 GiB of WAV per voice, so stream one file at a time.
    for f in sorted(voiced.rglob("*.parquet")):
        batches = [[] for _ in writers]
        for r in read(f, ("conversation_id", "text_chat", "audio_chat")):
            cid = voiced_id(r)
            if cid not in source:
                raise SystemExit(f"{f}: voiced row {cid} is not in the pool")
            if cid in seen:
                raise SystemExit(f"{f}: {cid} was voiced twice")
            seen.add(cid)
            s = source[cid]
            wavs = [m["content"][0]["audio"] for m in r["audio_chat"] if m["role"] == "user"]
            if why := problem(r, wavs, s):
                quarantined[cid] = why
                continue
            texts.append({"conv_id": cid, "group": s["family"], "source": s["shape"], "system": s["system"],
                          "callee": s.get("callee") or [], "user_turns": s["user_turns"]})
            batches[zlib.crc32(cid.encode()) % len(writers)].append({"conversation_id": cid, "audio_chat": [
                {"role": "user", "content": [{"modality": "audio", "audio": w}]} for w in wavs]})
        for writer, rows in zip(writers, batches, strict=True):
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    for w in writers:
        w.close()
    quarantined |= {cid: "never voiced" for cid in source.keys() - seen}
    with open(out / "quarantine.jsonl", "w") as f:
        for cid, why in sorted(quarantined.items()):
            f.write(json.dumps({"conv_id": cid, "reason": why}, ensure_ascii=False) + "\n")
    print(f"pool {len(source)} voiced {len(seen)} usable {len(texts)} quarantined {len(quarantined)}",
          sorted(quarantined.items())[:5])
    if len(quarantined) > max_quarantined * len(source):
        raise SystemExit(f"{len(quarantined)} of {len(source)} pool rows have no matching voiced row; "
                         f"see {out / 'quarantine.jsonl'}")
    tmp = out / "bench_text.jsonl.tmp"
    with open(tmp, "w") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in sorted(texts, key=lambda t: t["conv_id"]))
    tmp.replace(out / "bench_text.jsonl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("voiced", type=Path)
    ap.add_argument("pool", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", type=int, default=0)
    ap.add_argument("--max-quarantined", type=float, default=0.0)
    a = ap.parse_args()
    build(a.voiced, a.pool, a.out, a.parts, a.max_quarantined)
