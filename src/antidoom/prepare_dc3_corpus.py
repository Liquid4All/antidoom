"""Project native bilingual corpora and split connected source/profile families before pooling."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def profile_key(system: str) -> str | None:
    if "\n# " not in system:
        return None
    profile = system.rsplit("\n# ", 1)[1].partition("\n")[2]
    parts = re.split(r"^## .*$", profile, flags=re.M)[1:]
    if len(parts) < 2:
        return None
    return hashlib.sha256("".join(parts[0].split()).encode()).hexdigest()


def rows(roots: list[Path], language: str):
    column = "conversations" if language == "en" else "conversations_translated"
    seen = set()
    for file in sorted(file for root in roots for file in root.rglob("*.parquet")):
        names = pq.read_schema(file).names
        if column not in names or not ({"conversation_id", "id"} & set(names)):
            continue
        columns = [
            c
            for c in (
                column,
                *(["conversations"] if language == "ja" else []),
                "conversation_id",
                "id",
                "source",
                "sampling_base_id",
                "sampling_source_conversation_id",
                "original_id",
                "assistant_name",
                "original_conversation_id",
                "source_conversation_id",
                "parent_conversation_id",
            )
            if c in names
        ]
        for batch in pq.ParquetFile(file).iter_batches(batch_size=512, columns=columns):
            for row in batch.to_pylist():
                cid = str(row.get("id") or row.get("conversation_id"))
                row["conversation_id"] = cid
                if cid in seen:
                    raise ValueError(f"duplicate source ID {language}/{cid}")
                seen.add(cid)
                conv = row[column]
                if not conv or conv[0].get("role") != "system":
                    raise ValueError(f"missing system context: {language}/{cid}")
                if any(not isinstance(m.get("content"), str) for m in conv):
                    raise ValueError(f"non-text native context: {language}/{cid}")
                yield row, conv


class Families:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        self.parents.setdefault(key, key)
        root = key
        while self.parents[root] != root:
            root = self.parents[root]
        while self.parents[key] != key:
            old = self.parents[key]
            self.parents[key] = root
            key = old
        return root

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        self.parents[max(a, b)] = min(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, nargs="+", required=True)
    ap.add_argument("--language", choices=("en", "ja"), required=True)
    ap.add_argument("--anchor-source", type=Path, nargs="*", default=[])
    ap.add_argument("--outputs", type=Path, nargs=3, required=True)
    args = ap.parse_args()
    families = Families()
    own_sources = ((args.language, args.source),)
    sources = (
        own_sources + ((("ja" if args.language == "en" else "en"), args.anchor_source),)
        if args.anchor_source
        else own_sources
    )
    counts = Counter()
    for language, root in sources:
        for row, conv in rows(root, language):
            identity = "2id/" + str(row["conversation_id"])
            families.find(identity)
            for name in (
                "id",
                "original_conversation_id",
                "source_conversation_id",
                "parent_conversation_id",
                "sampling_base_id",
                "sampling_source_conversation_id",
                "original_id",
            ):
                if row.get(name):
                    families.union(identity, "2id/" + str(row[name]))
            source = row.get("source")
            if isinstance(source, str) and source.startswith("{"):
                source = json.loads(source)
            if isinstance(source, dict):
                original = source.get("original") or {}
                for name in ("id", "conversation_id", "original_id", "sampling_base_id", "merge_identity"):
                    if original.get(name):
                        families.union(identity, "2id/" + str(original[name]))
                counts[language + "/source_ancestry"] += 1
            english = row.get("conversations")
            if english and (anchor := profile_key(english[0]["content"])):
                families.union(identity, "0profile-en/" + anchor)
            if basic := profile_key(conv[0]["content"]):
                families.union(identity, "1profile-ja/" + basic if language == "ja" else "0profile-en/" + basic)
            else:
                counts[language + "/profile_unparsed"] += 1
            counts[language + "/input"] += 1
    schema = pa.schema(
        [
            ("conversation_id", pa.string()),
            ("assistant_name", pa.string()),
            ("conversations", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
            ("source_family", pa.string()),
            ("language", pa.string()),
            ("split", pa.string()),
        ]
    )
    writers, buffers = {}, {}
    for index, (language, _) in enumerate(own_sources):
        for offset, split in enumerate(("train", "selection", "test")):
            out = args.outputs[index * 3 + offset]
            out.mkdir(parents=True, exist_ok=False)
            writers[language, split] = pq.ParquetWriter(out / "data.parquet", schema)
            buffers[language, split] = []
    membership = {split: set() for split in ("train", "selection", "test")}
    try:
        for language, root in own_sources:
            for row, conv in rows(root, language):
                family = families.find("2id/" + str(row["conversation_id"]))
                digest = hashlib.sha256(("dm3-antidoom-split-v1/" + family).encode()).hexdigest()
                bucket = int(digest[:8], 16) % 20
                split = "selection" if bucket == 0 else "test" if bucket == 1 else "train"
                membership[split].add(digest)
                assistant = row.get("assistant_name")
                if not assistant:
                    hit = re.search(
                        r"You are (Claire|Karen|Miles)|あなたは(クレア|カレン|マイルズ)", conv[0]["content"]
                    )
                    if not hit:
                        raise ValueError(f"no persona: {language}/{row['conversation_id']}")
                    assistant = next(v for v in hit.groups() if v)
                assistant = {"クレア": "claire", "カレン": "karen", "マイルズ": "miles"}.get(
                    assistant, assistant.lower()
                )
                key = (language, split)
                buffers[key].append(
                    {
                        "conversation_id": str(row["conversation_id"]),
                        "assistant_name": assistant,
                        "conversations": conv,
                        "source_family": digest,
                        "language": language,
                        "split": split,
                    }
                )
                counts[language + "/" + split] += 1
                if len(buffers[key]) >= 512:
                    writers[key].write_table(pa.Table.from_pylist(buffers[key], schema=schema))
                    buffers[key].clear()
        for key, writer in writers.items():
            if buffers[key]:
                writer.write_table(pa.Table.from_pylist(buffers[key], schema=schema))
    finally:
        for writer in writers.values():
            writer.close()
    for first, second in (("train", "selection"), ("train", "test"), ("selection", "test")):
        assert not membership[first] & membership[second]
    report = {
        "sources": {language: [str(path) for path in root] for language, root in sources},
        "counts": dict(counts),
        "family_counts": {split: len(values) for split, values in membership.items()},
        "split": "source/ancestor/profile components; shared English basic profile anchors translated Japanese; hash90/5/5",
        "source_family_disjoint": True,
    }
    for out in args.outputs:
        (out / "split-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
