"""Train a native Lumi checkpoint with FTPO on pairs mined by antidoom.lumi_mine (Lumi counterpart of
audio_ftpo_train).

Pair selection, the loss and the step loop are audio_ftpo_train's (select_examples, ftpo_group_loss, the recipe in
configs/audio_amd.yaml ``train``). What differs is the model:

* The context of each pair is rebuilt in the Lumi frame exactly as lumi_mine generated it (lumi_runtime.Frame: user
  audio through the same resampler, earlier turns replayed from their generated items, the open assistant turn's
  prefix), and the loss reads the text logits (``lfm.lm_head``) at its last position.
* LoRA adapts only the LFM2.5 backbone (``lfm.model``); the LumiEncoder, its MLP, the codebook embedding, the
  depthformer and the text head stay frozen, so prefill embeddings are computed without gradients.
* Saves are native ``model.pt`` checkpoints: the source checkpoint with its backbone tensors replaced by
  source + LoRA delta (FP32 delta added to the source tensors, cast to the source dtype) through liquid-omni-eval's
  native<->HF conversion. Every other tensor is the source's, byte for byte, and ``config.yaml`` is copied. Before
  training, the conversion is checked to round-trip the source backbone exactly.

    torchrun --nproc_per_node=N -m antidoom.lumi_ftpo_train -c CONFIG --model CKPT \\
        --pairs PAIRS.jsonl [PAIRS.jsonl ...] --output-dir OUT
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from torch import nn

from antidoom.audio_ftpo_train import LOG_EVERY, METRICS, ftpo_group_loss, load_pairs, select_examples
from antidoom.audio_protocol import AudioProtocol
from antidoom.config import load_config
from antidoom.lumi_runtime import VARIANT, Frame, embed_chat, item_from_json, resolve_checkpoint, user_audio

logger = logging.getLogger("lumi_ftpo")
PEFT_PREFIX = "base_model.model."


class LumiContextBuilder:
    def __init__(self, model, proc) -> None:
        self.model, self.proc = model, proc
        self.device = model.codebook_offset.device
        self.dtype = next(model.parameters()).dtype

    def build(self, row: dict[str, Any]):
        if "protocol" not in row or row.get("runtime") != "lumi":
            raise ValueError("preference pair was not mined by antidoom.lumi_mine")
        protocol = AudioProtocol(**row["protocol"])
        frame = Frame(self.proc)
        frame.chat.to(self.device, self.dtype)
        if row["system"]:
            frame.text_turn("system", row["system"])
        for turn in row["context_turns"]:
            if "event" in turn:
                frame.text_turn("system", turn["event"])
            else:
                wav, trace = user_audio(turn["wav"])
                if "input_audio" in turn and trace != turn["input_audio"]:
                    raise ValueError("USER audio frontend replay differs from the mined trace")
                frame.user_audio(wav)
            for p in turn["passes"]:
                if p["kind"] == "tool":
                    frame.text_turn("tool", protocol.tool_text(p["text"]))
                    continue
                frame.assistant([item_from_json(v) for v in p["seg"]])
        frame.open_assistant()
        frame.add_items([item_from_json(v) for v in row["prefix"]])
        return frame.chat


def last_text_logits(model, in_emb: torch.Tensor, proj: torch.Tensor, bf16: bool) -> torch.Tensor:
    # bf16 compute for the backbone (incl. fp32 LoRA weights); the vocabulary projection and loss stay fp32, against a
    # frozen fp32 copy of the text head made once.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        hidden = model.lfm.model(inputs_embeds=in_emb, use_cache=False).last_hidden_state[0, -1]
    return nn.functional.linear(hidden.float(), proj)


# ---------------------------------------------------------------------------------------------- native export
class NativeExporter:
    """Writes source + LoRA delta as a native Lumi checkpoint directory (model.pt, config.yaml)."""

    def __init__(self, source: Path, hf_config: dict, lfm_config_name: str) -> None:
        from liquid_omni_eval.models.lumi.hf_ckpt_conversion import LFMConfig, native_to_hf_state_dict

        self.source = resolve_checkpoint(source)
        self.hf_config = hf_config
        self.raw = torch.load(self.source, map_location="cpu")
        self.native_lfm = {k.removeprefix("lfm."): v for k, v in self.raw.items() if k.startswith("lfm.")}
        if not self.native_lfm:
            raise ValueError(f"{self.source} has no lfm.* backbone tensors")
        self.hf = native_to_hf_state_dict(self.native_lfm, LFMConfig[lfm_config_name])

    def native(self, deltas: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        from liquid_omni_eval.models.lumi.hf_ckpt_conversion import hf_to_native_state_dict

        hf = dict(self.hf)
        for module, delta in deltas.items():
            key = f"model.{module}.weight"
            if key not in hf:
                raise KeyError(f"LoRA module {module} has no backbone tensor {key}")
            base = hf[key]
            if base.shape != delta.shape:
                raise ValueError(f"LoRA delta shape {tuple(delta.shape)} != {key} {tuple(base.shape)}")
            hf[key] = (base.float() + delta.float().cpu()).to(base.dtype)
        if self.hf_config.get("tie_word_embeddings") and "lm_head.weight" in hf:
            # tied text head: the same tensor as the (unadapted) embedding
            hf["lm_head.weight"] = hf["model.embed_tokens.weight"]
        native = hf_to_native_state_dict(hf, self.hf_config)
        if set(native) != set(self.native_lfm):
            raise ValueError(
                f"native backbone keys differ: missing {sorted(set(self.native_lfm) - set(native))[:5]}, "
                f"extra {sorted(set(native) - set(self.native_lfm))[:5]}"
            )
        out = dict(self.raw)
        for k, v in native.items():
            src = self.native_lfm[k]
            if v.shape != src.shape:
                raise ValueError(f"lfm.{k}: converted shape {tuple(v.shape)} != source {tuple(src.shape)}")
            out["lfm." + k] = v.to(src.dtype).contiguous()
        return out

    def check_round_trip(self) -> None:
        """No delta must reproduce every source backbone tensor exactly."""
        out = self.native({})
        bad = [k for k, v in self.raw.items() if not torch.equal(out[k], v)]
        if bad:
            raise ValueError(f"native<->HF conversion does not round-trip {len(bad)} tensors, e.g. {bad[:3]}")

    def save(self, deltas: dict[str, torch.Tensor], out: Path) -> None:
        tmp = out.with_name(out.name + ".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        torch.save(self.native(deltas), tmp / "model.pt")
        for p in self.source.parent.iterdir():
            if p.is_file() and p.suffix in (".yaml", ".json") and p.name != "model.pt":
                shutil.copy2(p, tmp / p.name)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)


def lora_deltas(backbone) -> dict[str, torch.Tensor]:
    """FP32 LoRA delta per adapted Linear, keyed by its module path in the LFM2.5 backbone (``layers.0.self_attn...``)."""
    deltas = {}
    for name, module in backbone.named_modules():
        if hasattr(module, "get_delta_weight") and getattr(module, "active_adapters", None):
            delta = sum(module.get_delta_weight(a).float() for a in module.active_adapters)
            deltas[name.removeprefix(PEFT_PREFIX)] = delta.detach().cpu()
    if not deltas:
        raise ValueError("no LoRA modules in the backbone")
    return deltas


# ---------------------------------------------------------------------------------------------- main
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="native Lumi checkpoint: model.pt or its directory")
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-train-examples", type=int)
    ap.add_argument("--num-epochs", type=float)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--step-checkpoints-dir", type=Path)
    ap.add_argument("--merged-output-dir", type=Path)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--no-early-stopping", action="store_true")
    ap.add_argument("--variant", default=VARIANT)
    args = ap.parse_args()

    cfg = load_config(args.config).train
    if args.max_train_examples is not None:
        cfg.max_train_examples = args.max_train_examples
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.no_early_stopping:
        cfg.early_stopping_chosen_win = None
    if args.save_every < 1:
        raise ValueError("save-every must be positive")
    if cfg.optim not in ("adamw_torch", "adamw_torch_fused"):
        raise ValueError(f"optim={cfg.optim!r} is not supported here; use adamw_torch")
    if cfg.load_in_4bit or cfg.freeze_early_layers:
        raise ValueError("load_in_4bit / freeze_early_layers are not supported for Lumi")
    if cfg.num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    is_main = rank == 0
    if not is_main:
        logging.getLogger().setLevel(logging.WARNING)
    dev = torch.device("cuda", torch.cuda.current_device())
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    from transformers import get_linear_schedule_with_warmup

    from antidoom.lumi_runtime import load_model

    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    model, proc = load_model(args.model, device=str(dev), dtype=dtype, variant=args.variant)
    exporter = None
    if is_main:
        exporter = NativeExporter(args.model, model.lfm.config.to_dict(), model.variant.lfm_config)
        exporter.check_round_trip()
        logger.info("native<->HF round trip exact for %s", exporter.source)
    model.requires_grad_(False)
    model.eval()
    model.lfm.model = get_peft_model(
        model.lfm.model,
        LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(cfg.target_modules),
            bias="none",
        ),
    )
    backbone = model.lfm.model
    params = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        backbone.print_trainable_parameters()
        logger.info("lora param dtypes %s, world %d", sorted({str(p.dtype) for p in params}), world)
    builder = LumiContextBuilder(model, proc)
    proj = model.lfm.lm_head.weight.detach().float()

    examples, counts = select_examples(load_pairs(args.pairs), cfg)
    logger.info("examples %s", dict(counts))
    if not examples:
        raise ValueError(f"no FTPO examples survived selection: {dict(counts)}")

    # Fresh shuffle per epoch; a fractional last epoch is cut, not padded.
    total = max(1, math.ceil(len(examples) * cfg.num_epochs))
    order: list[dict[str, Any]] = []
    while len(order) < total:
        epoch = examples[:]
        random.shuffle(epoch)
        order.extend(epoch)
    order = order[:total]
    batches = [order[i : i + cfg.batch_size] for i in range(0, total, cfg.batch_size)]
    gas = cfg.gradient_accumulation_steps
    if gas % world:
        raise ValueError(f"gradient_accumulation_steps={gas} must be divisible by the {world} ranks")
    per_step = gas  # loss groups per optimizer step, across all ranks
    n_steps = math.ceil(len(batches) / per_step)
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise ValueError("max-steps must be positive")
        n_steps = min(n_steps, args.max_steps)
    opt = torch.optim.AdamW(
        params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=cfg.optim == "adamw_torch_fused"
    )
    sched = get_linear_schedule_with_warmup(opt, math.ceil(n_steps * cfg.warmup_ratio), n_steps)

    log_f = None
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        log_f = (args.output_dir / "train_log.jsonl").open("a")
    window = torch.zeros(2 * len(METRICS) + 2, device=dev)  # metric (sum, count) pairs, then overlength, oom
    t0, step, stopped, updates, empty_steps = time.perf_counter(), 0, False, 0, 0

    def run_group(batch: list[dict[str, Any]]) -> torch.Tensor | None:
        items = []
        for ex in batch:
            chat = builder.build(ex)
            if chat["modality_flag"].shape[1] + 1 > cfg.max_seq_length:
                window[-2] += 1
                continue
            with torch.no_grad():
                in_emb = embed_chat(model, chat)
            with backbone.disable_adapter(), torch.no_grad():
                ref = last_text_logits(model, in_emb, proj, cfg.bf16)
            items.append((last_text_logits(model, in_emb, proj, cfg.bf16), ref, ex["chosen_ids"], ex["rejected_id"]))
        if not items:
            return None
        loss, stats = ftpo_group_loss(items, cfg)
        loss.backward()
        return stats

    for step in range(1, n_steps + 1):
        mine = range((step - 1) * per_step + rank, min(step * per_step, len(batches)), world)
        groups = 0
        stats_acc = torch.zeros(2 * len(METRICS), device=dev)
        try:
            for gi in mine:
                stats = run_group(batches[gi])
                if stats is not None:
                    stats_acc += stats
                    groups += 1
        except torch.cuda.OutOfMemoryError:
            # This rank's share of the step is dropped so an update never mixes in a partial group.
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            stats_acc.zero_()
            groups = 0
            window[-1] += 1
            logger.warning("rank %d OOM at step %d, its groups dropped", rank, step)
        n_groups = torch.tensor(float(groups), device=dev)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(n_groups)
            for p in params:
                dist.all_reduce(p.grad)
        if n_groups.item() == 0:
            opt.zero_grad(set_to_none=True)
            sched.step()
            empty_steps += 1
            continue
        updates += 1
        for p in params:
            p.grad.div_(n_groups)
        window[: 2 * len(METRICS)] += stats_acc
        torch.nn.utils.clip_grad_norm_(params, 2.5)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        if args.step_checkpoints_dir and (step % args.save_every == 0 or step == n_steps):
            if is_main:
                args.step_checkpoints_dir.mkdir(parents=True, exist_ok=True)
                exporter.save(lora_deltas(backbone), args.step_checkpoints_dir / f"step_{step}")
            if world > 1:
                dist.barrier()

        if step % LOG_EVERY and step != n_steps:
            continue
        if world > 1:
            dist.all_reduce(window)
        w = window.tolist()
        window.zero_()
        rec = {
            "step": step,
            "of": n_steps,
            "updates": updates,
            "lr": sched.get_last_lr()[0],
            "elapsed_s": round(time.perf_counter() - t0),
            "overlength": int(w[-2]),
            "oom_steps": int(w[-1]),
            **{name: w[2 * i] / w[2 * i + 1] for i, name in enumerate(METRICS) if w[2 * i + 1]},
        }
        if is_main:
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            logger.info("%s", rec)
        stop_at = cfg.early_stopping_chosen_win
        if stop_at is not None and rec.get("chosen_win", 0) >= stop_at:
            logger.info("chosen_win %.4f >= %s, stopping", rec["chosen_win"], stop_at)
            stopped = True
            break

    if is_main:
        backbone.save_pretrained(args.output_dir / "adapter")
        if cfg.merge_lora:
            exporter.save(lora_deltas(backbone), args.merged_output_dir or args.output_dir / "merged")
        (args.output_dir / "train_summary.json").write_text(
            json.dumps(
                {
                    "examples": dict(counts),
                    "steps_attempted": step,
                    "updates": updates,
                    "empty_steps": empty_steps,
                    "planned_steps": n_steps,
                    "early_stopped": stopped,
                    "world_size": world,
                    "base_model": str(args.model),
                    "variant": args.variant,
                    "pairs": [str(p) for p in args.pairs],
                },
                indent=2,
            )
        )
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
