"""What reaches the trainer: a voiced pool that matches its source, and pairs a finished generation confirms."""

import io
import json
import subprocess
import wave
from pathlib import Path

import build_bench
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from antidoom.audio_mine import mine
from antidoom.audio_protocol import AudioProtocol, bind_run
from antidoom.collect_audio_pairs import collect, load_collection

ROOT = Path(__file__).resolve().parents[1]


def _wav(frames=160):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16_000)
        f.writeframes(b"\1\0" * frames)
    return out.getvalue()


def _pool(path, ids=("a", "b")):
    rows = [{"conversation_id": i, "family": "song", "shape": "base", "system": "s", "user_turns": ["hi", f"sing {i}"],
             "callee": []} for i in ids]
    path.mkdir()
    pq.write_table(pa.Table.from_pylist(rows), path / "p.parquet")


def _voiced(cid, texts=None, audio=None):
    texts = texts or ["hi", f"sing {cid}"]
    audio = audio or [_wav()] * len(texts)
    return {"conversation_id": cid,
            "text_chat": [{"role": "user", "content": [{"text": t}]} for t in texts],
            "audio_chat": [{"role": "user", "content": [{"audio": a}]} for a in audio]}


def _build(tmp_path, voiced, **kwargs):
    _pool(tmp_path / "pool")
    (tmp_path / "voiced").mkdir()
    pq.write_table(pa.Table.from_pylist(voiced), tmp_path / "voiced" / "v.parquet")
    build_bench.build(tmp_path / "voiced", tmp_path / "pool", tmp_path / "out", **kwargs)
    return [json.loads(line)["conv_id"] for line in (tmp_path / "out/bench_text.jsonl").open()]


def test_a_complete_voiced_pool_maps_back(tmp_path):
    assert _build(tmp_path, [_voiced("b"), _voiced("a")]) == ["a", "b"]


BROKEN = {
    "never voiced": [],
    "differs": [_voiced("b", ["hi", "sing something"])],
    "reversed": [_voiced("b", ["sing b", "hi"])],
    "1 audio turns": [_voiced("b", ["hi"])],
    "no audio": [_voiced("b", audio=[_wav(), b""])],
    "no audio in user turns [1]": [_voiced("b", audio=[_wav(), _wav(0)])],
}


@pytest.mark.parametrize("why", BROKEN)
def test_a_missing_or_mismatched_conversation_fails_the_bench(tmp_path, why):
    with pytest.raises(SystemExit, match="1 of 2 pool rows"):
        _build(tmp_path, [_voiced("a"), *BROKEN[why]])
    assert not (tmp_path / "out/bench_text.jsonl").exists()


def test_mining_may_leave_a_bounded_share_out_with_its_reason(tmp_path):
    assert _build(tmp_path, [_voiced("a"), *BROKEN["differs"]], max_quarantined=0.5, parts=2) == ["a"]
    (row,) = map(json.loads, (tmp_path / "out/quarantine.jsonl").open())
    assert row == {"conv_id": "b", "reason": "the voiced user text differs from the pool's"}
    held = [r for p in (tmp_path / "out").rglob("*.parquet") for r in pq.read_table(p).to_pylist()]
    assert [r["conversation_id"] for r in held] == ["a"]


@pytest.mark.parametrize(("extra", "why"), [("a", "voiced twice"), ("z", "not in the pool")])
def test_an_id_that_repeats_or_is_unknown_always_fails(tmp_path, extra, why):
    with pytest.raises(SystemExit, match=why):
        _build(tmp_path, [_voiced("a"), _voiced("b"), _voiced(extra)], max_quarantined=1.0)


class Model:
    """Loops on the conversations it is told to, and fails or crashes on others."""

    def __init__(self, loops=(), fails=(), crash=None):
        self.loops, self.fails, self.crash = loops, fails, crash

    def run(self, row):
        cid = row["conv_id"]
        if cid == self.crash:
            raise KeyboardInterrupt
        if cid in self.fails:
            raise RuntimeError("no reply")
        pair = {"rejected_id": 1, "multi_chosen_id": [2], "context_turns": [], "prefix": []}
        return {"turns": [], "loop": cid in self.loops}, pair if cid in self.loops else None


def _mine(out, model, *, ids=("a", "b"), shard=0, num_shards=1, condition="clean", **changed):
    out.mkdir(exist_ok=True)
    identity = {"split": "train", "model": "/m", "model_weights_sha256": "w", "config_sha256": "c",
                "protocol": AudioProtocol().to_dict(), "temperature": 0.1, "max_steps": 9, "input_sha256": "i",
                "shard": shard, "num_shards": num_shards, "conversations": len(ids), **changed}
    meta = {k: identity[k] for k in ("split", "model", "protocol", "temperature")}
    meta["fingerprint"] = bind_run(out / f"identity-{shard:03d}.json", identity)
    return mine(model, [{"conv_id": i, "condition": condition, "wavs": []} for i in ids], out, shard, meta)


def test_finished_shards_are_collected_with_their_protocol(tmp_path):
    _mine(tmp_path / "m", Model(["a"]), num_shards=2)
    _mine(tmp_path / "m", Model(["c"]), ids=("c",), shard=1, num_shards=2)
    _mine(tmp_path / "rest", Model(["a"]), condition="reverb", input_sha256="other")
    assert collect([tmp_path / "m", tmp_path / "rest"], tmp_path / "pairs")["pairs"] == 3
    rows, identity, protocol = load_collection(tmp_path / "pairs")
    assert [(r["conv_id"], r["condition"]) for r in rows] == [("a", "clean"), ("c", "clean"), ("a", "reverb")]
    assert (identity["model_weights_sha256"], protocol) == ("w", AudioProtocol())


def _append(path, **row):
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def test_an_orphan_pair_fails_collection(tmp_path):
    _mine(tmp_path / "m", Model(["a"]))
    pair = json.loads((tmp_path / "m/ftpo_pairs-000.jsonl").read_text())
    _append(tmp_path / "m/ftpo_pairs-000.jsonl", **{**pair, "key": "b|clean|t0.1", "conv_id": "b"})
    with pytest.raises(ValueError, match="finished generations confirm"):
        collect([tmp_path / "m"], tmp_path / "pairs")


def test_a_retry_drops_the_pair_a_crash_left_behind(tmp_path):
    _mine(tmp_path / "m", Model(["a"]))
    # A crash after the pair of `a` and before its generation row, which is cut short.
    generations = tmp_path / "m/generations-000.jsonl"
    generations.write_text(generations.read_text().splitlines()[0][:40])
    assert _mine(tmp_path / "m", Model()) == 0
    assert (tmp_path / "m/ftpo_pairs-000.jsonl").read_text() == ""
    assert len(generations.read_text().splitlines()) == 2


def test_an_unfinished_or_failed_shard_fails_collection_until_it_is_run_again(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _mine(tmp_path / "m", Model(["a"], crash="b"))
    with pytest.raises(ValueError, match="1 of 2 conversations"):
        collect([tmp_path / "m"], tmp_path / "pairs")
    assert _mine(tmp_path / "m", Model(fails=["b"])) == 1
    with pytest.raises(ValueError, match="1 failed"):
        collect([tmp_path / "m"], tmp_path / "pairs")
    assert _mine(tmp_path / "m", Model()) == 0
    assert collect([tmp_path / "m"], tmp_path / "pairs")["pairs"] == 1


@pytest.mark.parametrize(
    ("changed", "why"),
    [({"split": "heldout"}, "heldout run"), ({"num_shards": 2}, "1 of 2 shards"),
     ({"model_weights_sha256": "x"}, "model_weights_sha256"), ({"config_sha256": "x"}, "config_sha256"),
     ({"protocol": AudioProtocol(tool_format="wrapped").to_dict()}, "protocol"), ({}, "another directory has")],
)
def test_runs_that_do_not_belong_together_are_refused(tmp_path, changed, why):
    _mine(tmp_path / "m", Model(["a"]))
    _mine(tmp_path / "other", Model(["a"]), **changed)
    with pytest.raises(ValueError, match=why):
        collect([tmp_path / "m", tmp_path / "other"], tmp_path / "pairs")


def test_a_run_is_not_resumed_with_other_settings(tmp_path):
    _mine(tmp_path / "m", Model())
    with pytest.raises(ValueError, match="new output directory"):
        _mine(tmp_path / "m", Model(), temperature=0.7)


def test_the_trainer_reads_only_an_unchanged_collection(tmp_path):
    _mine(tmp_path / "m", Model(["a"]))
    with pytest.raises(ValueError, match="collect_audio_pairs"):
        load_collection(tmp_path / "m")
    collect([tmp_path / "m"], tmp_path / "pairs")
    _append(tmp_path / "pairs/ftpo_pairs.jsonl", key="x")
    with pytest.raises(ValueError, match="changed after"):
        load_collection(tmp_path / "pairs")


@pytest.mark.parametrize(("failing", "code"), [("", 0), ("1", 1)])
def test_mine_sh_fails_when_a_mining_process_fails(tmp_path, failing, code):
    """The script's own container command, with docker and the miner stubbed."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "docker").write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    (stubs / "pip").write_text("#!/bin/bash\n")
    (stubs / "python").write_text(f'#!/bin/bash\n[[ " $* " != *" --shard {failing or "none"} "* ]]\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    work = tmp_path / "work"
    (work / "wav-part0").mkdir(parents=True)
    (work / "wav-part0/manifest.jsonl").write_text("{}\n")
    (work / ".building").mkdir()
    (work / ".built").touch()
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "WORK": str(work), "VOICED": "v", "POOL": "p", "HIP_VISIBLE_DEVICES": "0,1"}
    done = subprocess.run(["bash", str(ROOT / "scripts/audio/mine.sh"), "/m", "0", "1", "2"], check=False, env=env,
                          capture_output=True, text=True)
    assert (done.returncode, f"failed processes {code}" in done.stdout) == (code, True), done.stdout + done.stderr
