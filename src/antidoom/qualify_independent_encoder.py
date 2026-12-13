"""Qualify local frozen-encoder caches and uneven distributed FTPO batches."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import yaml
from safetensors.torch import load_file

from antidoom.audio_ftpo_train import ContextBuilder, input_embeddings, load_pairs
from antidoom.audio_protocol import configure_independent_audio_preprocessing, file_sha256


def has_audio(row):
    return any("wav" in turn for turn in row["context_turns"])


def score(row):
    return len(row["system"]) + len(row["prefix"]) + len(json.dumps(row["context_turns"]))


def qualify(args):
    from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world != 8:
        raise ValueError("qualifier requires the production eight-rank topology")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch.manual_seed(3407)
    rows = load_pairs([args.pairs / "ftpo_pairs-000.jsonl"])
    audio = sorted((row for row in rows if has_audio(row)), key=score)
    empty = sorted((row for row in rows if not has_audio(row)), key=score)
    if len(audio) < 18:
        raise ValueError("not enough real audio replay fixtures")
    empty_row = copy.deepcopy(empty[0] if empty else audio[0])
    if not empty:
        empty_row["key"] = "qualification-system-only|" + empty_row["key"]
        empty_row["context_turns"] = []
    proc = LFM2AudioProcessor.from_pretrained(args.model, device="cuda").eval()
    reference = LFM2AudioModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    local = LFM2AudioModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    configure_independent_audio_preprocessing(local)
    # Deliberately use different cache capacities; embeddings must depend on the input,
    # not on how much memory another rank has reserved for positional encodings.
    local.conformer.set_max_audio_length(1)
    ref_builder, local_builder = ContextBuilder(reference, proc), ContextBuilder(local, proc)
    row = audio[rank]
    expected = input_embeddings(reference, ref_builder.build(row))
    dist.barrier()
    with patch("torch.distributed.all_reduce", side_effect=AssertionError("hidden frozen-encoder collective")):
        actual = input_embeddings(local, local_builder.build(row))
        if not torch.equal(expected, actual):
            raise AssertionError(f"local/global cache embeddings differ: {(expected - actual).abs().max().item()}")
        # Different ranks issue different numbers of prefills, including no-USER-audio
        # contexts. Any hidden collective here fails immediately rather than hanging.
        for i in range(rank % 3):
            replay = empty_row if i % 2 == 0 else audio[(rank + 1) % len(audio)]
            embedded = input_embeddings(local, local_builder.build(replay))
            if not torch.isfinite(embedded).all():
                raise AssertionError("nonfinite independent prefill")
    report = {
        "rank": rank,
        "embedding_exact": True,
        "hidden_prefill_collectives": 0,
        "extra_prefills": rank % 3,
        "reference_cache": reference.conformer.max_audio_length,
        "local_cache": local.conformer.max_audio_length,
    }
    reports = [None] * world
    dist.all_gather_object(reports, report)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        overlength = copy.deepcopy(audio[17])
        overlength["key"] = "qualification-overlength|" + overlength["key"]
        token = proc.text.encode("qualification", add_special_tokens=False)[0]
        overlength["prefix"] += [token] * 16384
        fixtures = [empty_row, *audio[:17], overlength]
        if len({row["key"] for row in fixtures}) != 19:
            raise AssertionError("fixture keys overlap")
        (args.output / "fixtures.jsonl").write_text("".join(json.dumps(row) + "\n" for row in fixtures))
        config = yaml.safe_load(Path("configs/audio_amd.yaml").read_text())
        config["train"].update(
            rejected_regularisation_strength=0, chosen_regularisation_strength=0, max_train_examples=19, num_epochs=1
        )
        (args.output / "canary.yaml").write_text(yaml.safe_dump(config))
        (args.output / "encoder-parity.json").write_text(
            json.dumps(
                {
                    "world_size": world,
                    "ranks": reports,
                    "implementation_only": True,
                    "empty_fixture": "native pair" if empty else "derived system-only replay",
                    "overlength_fixture": "one derived 16384-token extension to exercise a skipped prefill",
                    "canary_training_only_changes": "disable pair regularisation to retain all 19 boundary fixtures",
                },
                indent=2,
            )
        )
    dist.barrier()
    dist.destroy_process_group()


def verify(args):
    torch.set_num_threads(4)
    summary = json.loads((args.output / "training/train_summary.json").read_text())
    records = [json.loads(line) for line in (args.output / "training/train_log.jsonl").read_text().splitlines()]
    if summary["updates"] != 2 or summary["empty_steps"] or summary["examples"]["kept_examples"] != 19:
        raise AssertionError(f"uneven-batch canary did not complete both updates: {summary}")
    if summary["frozen_conformer_sync_max_audio_length"] or summary["world_size"] != 8:
        raise AssertionError("wrong encoder or distributed configuration")
    if sum(record["overlength"] for record in records) != 1 or any(record["oom_steps"] for record in records):
        raise AssertionError("expected exactly one intentional skipped example and no OOM")
    if not all(math.isfinite(value) for record in records for value in record.values() if isinstance(value, float)):
        raise AssertionError("nonfinite training metric")
    source = load_file(str(args.model / "model.safetensors"))
    final = load_file(str(args.output / "merged/model.safetensors"))
    last = load_file(str(args.output / "steps/step_2/model.safetensors"))
    if source.keys() != final.keys() or final.keys() != last.keys():
        raise AssertionError("exported tensor keys differ")
    changed = []
    for key, tensor in final.items():
        if tensor.dtype != source[key].dtype or tensor.shape != source[key].shape:
            raise AssertionError(f"tensor schema differs: {key}")
        if tensor.is_floating_point() and (tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all()):
            raise AssertionError(f"nonfinite or non-BF16 model tensor: {key}")
        if not torch.equal(tensor, last[key]):
            raise AssertionError(f"final and last periodic export differ: {key}")
        if not torch.equal(tensor, source[key]):
            if not key.startswith("lfm."):
                raise AssertionError(f"frozen audio tensor changed: {key}")
            changed.append(key)
    if not changed:
        raise AssertionError("the partial-batch update did not change LFM weights")
    for path in args.model.rglob("*"):
        relative = path.relative_to(args.model)
        if path.is_file() and str(relative) != "model.safetensors":
            if file_sha256(path) != file_sha256(args.output / "merged" / relative):
                raise AssertionError(f"source asset changed: {relative}")
    report = {
        "implementation_only": True,
        "world_size": 8,
        "kept_examples": 19,
        "updates": 2,
        "one_overlength_skip": True,
        "uneven_final_batch": True,
        "finite": True,
        "frozen_audio_and_assets_equal": True,
        "final_last_step_equal": True,
        "changed_lfm_tensors": len(changed),
        "encoder_parity": json.loads((args.output / "encoder-parity.json").read_text()),
    }
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    (verify if args.verify else qualify)(args)


if __name__ == "__main__":
    main()
