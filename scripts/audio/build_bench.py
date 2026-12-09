"""Map a voiced loop-prompt pool back to its pool rows: BENCH_DIR/bench_text.jsonl + user_audio/.

    build_bench.py VOICED_DIR POOL_DIR BENCH_DIR [PARTS]

VOICED_DIR: the TTS output parquets (`text_chat`, `audio_chat`). POOL_DIR: the pool's `accepted/`
parquets (assistant-data-gen `loop_prompt_pool`). A voiced row's conversation id is its
`conversation_id` column when the TTS kept one, else the "Conversation <id>." the English pool
writes into the system turn. A pool row's `callee` events (system messages the model answers before
the first user turn; never voiced) are carried along, empty for a pool without the column. With PARTS, user audio is split into user_audio-part{k}/ so each part
can be augmented and mined on its own node.
"""
import glob
import json
import re
import sys
import zlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

voc, pool, bench = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
parts = int(sys.argv[4]) if len(sys.argv) > 4 else 0
n = max(parts, 1)
cols = ["conversation_id", "family", "shape", "system", "user_turns", "callee"]
src = {r["conversation_id"]: r for f in sorted(pool.rglob("*.parquet"))
       for r in pq.read_table(f, columns=[c for c in cols if c in pq.read_schema(f).names]).to_pylist()}

schema = pa.schema([("conversation_id", pa.string()), ("audio_chat", pa.list_(pa.struct([
    ("role", pa.string()), ("content", pa.list_(pa.struct([("modality", pa.string()), ("audio", pa.binary())])))])))])
writers = []
for k in range(n):
    d = bench / (f"user_audio-part{k}" if parts else "user_audio")
    d.mkdir(parents=True, exist_ok=True)
    writers.append(pq.ParquetWriter(d / "part-00000.parquet", schema))

# Vocalized parquets hold ~8 GiB of WAV per voice, so stream one file at a time.
texts, bad, mismatch, total = [], [], 0, 0
for f in sorted(glob.glob(voc + "/**/*.parquet", recursive=True)):
    batch = []
    names = pq.read_schema(f).names
    for r in pq.read_table(f, columns=[c for c in ("conversation_id", "text_chat", "audio_chat") if c in names]).to_pylist():
        total += 1
        cid = r.get("conversation_id")
        if not cid:
            m = re.search(r"Conversation (\S+)\.", r["text_chat"][0]["content"][0]["text"])
            cid = m.group(1) if m else None
        wavs = [m["content"][0]["audio"] for m in r["audio_chat"] if m["role"] == "user"]
        s = src.get(cid)
        if s is None or len(wavs) != len(s["user_turns"]) or not all(wavs):
            bad.append(cid)
            continue
        if [m["content"][0]["text"] for m in r["text_chat"] if m["role"] == "user"] != s["user_turns"]:
            mismatch += 1
        texts.append({"conv_id": cid, "group": s["family"], "source": s["shape"], "system": s["system"],
                      "callee": s.get("callee") or [], "user_turns": s["user_turns"]})
        batch.append({"conversation_id": cid, "audio_chat": [
            {"role": "user", "content": [{"modality": "audio", "audio": w}]} for w in wavs]})
    for k in range(n):
        rows = [b for b in batch if zlib.crc32(b["conversation_id"].encode()) % n == k]
        if rows:
            writers[k].write_table(pa.Table.from_pylist(rows, schema=schema))
for w in writers:
    w.close()

ids = [t["conv_id"] for t in texts]
assert len(ids) == len(set(ids)), "duplicate conversation ids"
with open(bench / "bench_text.jsonl", "w") as f:
    for t in sorted(texts, key=lambda t: t["conv_id"]):
        f.write(json.dumps(t, ensure_ascii=False) + "\n")
print("vocalized", total, "pool", len(src), "bench", len(texts), "dropped", len(bad), bad[:5], "user-text mismatch", mismatch)
assert len(bad) <= 0.01 * total, "more than 1% of vocalized rows do not map back to the pool"
