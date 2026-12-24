"""Train an LFM2.5-Audio checkpoint with FTPO on pairs mined by antidoom.audio_mine.

The loss is the text pipeline's FTPOTrainer.compute_loss at batch size 1: a clipped softplus margin
pushing each chosen token's logit above the rejected token's, plus the MSE tether to the frozen
model's logits (adapter disabled) on every other vocabulary entry and a tolerance-band tether on
the target tokens. Row selection reuses ftpo_data (rejected normalisation, chosen regularisation).

The context of each pair is rebuilt exactly as the miner generated it (user audio, decision /
tool / speech passes, then the interleaved prefix up to the rejected token), under the rollout protocol
saved with the pairs, and the loss reads
the text logits at its last position. LoRA adapts only the language backbone; the audio encoder,
adapter and audio heads stay frozen, so prefill embeddings are computed without gradients.

    torchrun --nproc_per_node=N -m antidoom.audio_ftpo_train -c CONFIG --model DIR \
        --pairs COLLECTION_DIR --output-dir OUT [--save-every N] [--no-early-stopping] [--max-steps N]

COLLECTION_DIR is antidoom.collect_audio_pairs' output. With --save-every, OUT/steps/step_<n> is a full
merged checkpoint, there only once complete. chosen_win says how far training has moved, not which
checkpoint is best: choose among the snapshots by their loop rate on a selection set and the domain eval.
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
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from torch import nn

from antidoom.audio_protocol import (
    AudioProtocol,
    add_user_audio,
    use_independent_audio_lengths,
    weights_sha256,
)
from antidoom.collect_audio_pairs import load_collection
from antidoom.config import TrainConfig, load_config
from antidoom.ftpo_data import (
    DEFAULT_STOP_WORDS,
    _regularise_chosen_examples,
    normalise_chosen_key,
    sample_rows,
)

logger = logging.getLogger("audio_ftpo")
LOG_EVERY = 5


def select_examples(rows: list[dict[str, Any]], cfg: TrainConfig) -> tuple[list[dict[str, Any]], Counter[str]]:
    counts: Counter[str] = Counter(input_rows=len(rows))
    for r in rows:
        # ftpo_data balances sources on this label.
        r["source_dataset"] = f"{r.get('group')}/{r.get('condition')}"
    rows = sample_rows(rows, max_train_examples=cfg.max_train_examples,
                       rejected_strength=cfg.rejected_regularisation_strength,
                       min_chosen_tokens=cfg.min_chosen_tokens, seed=cfg.seed,
                       source_balance_mode=cfg.source_balance_mode)
    counts["after_sampling"] = len(rows)
    candidates = []
    for i, r in enumerate(rows):
        if cfg.filter_rejected_stop_words and r["rejected_decoded"].strip().lower() in DEFAULT_STOP_WORDS:
            counts["rejected_stop_word"] += 1
            continue
        pairs = [(tid, s) for tid, s in zip(r["multi_chosen_id"], r["multi_chosen_decoded"], strict=True)
                 if tid != r["rejected_id"] and tid is not None and tid >= 0]
        if not pairs:
            counts["no_chosen_after_rejected_removed"] += 1
            continue
        # prompt_ids carries the row index through ftpo_data's chosen regularisation.
        candidates.append({"prompt_ids": [i], "chosen_ids": [t for t, _ in pairs],
                           "chosen_keys": [normalise_chosen_key(s) for _, s in pairs],
                           "rejected_token_id": r["rejected_id"]})
    if cfg.chosen_regularisation_strength > 0:
        kept = _regularise_chosen_examples(candidates, cfg.chosen_regularisation_strength, counts)
    else:
        kept = [{k: c[k] for k in ("prompt_ids", "chosen_ids", "rejected_token_id")} for c in candidates]
    examples = [{**rows[e["prompt_ids"][0]], "chosen_ids": e["chosen_ids"]} for e in kept]
    counts["kept_examples"] = len(examples)
    return examples, counts


class ContextBuilder:
    def __init__(self, model, proc, protocol: AudioProtocol) -> None:
        from liquid_audio import ChatState, LFMModality

        self.protocol = protocol
        self.model, self.proc, self.ChatState, self.M = model, proc, ChatState, LFMModality

    def _append(self, chat, seg: list[Any]) -> None:
        if not seg:
            return
        dev = chat.text.device
        text = [v for v in seg if not isinstance(v, dict)]
        audio = [v["a"] for v in seg if isinstance(v, dict)]
        chat.append(
            text=torch.tensor([text], dtype=chat.text.dtype, device=dev).reshape(1, -1),
            audio_out=(torch.tensor(audio, dtype=chat.audio_out.dtype, device=dev).T if audio
                       else chat.audio_out.new_empty((self.model.codebooks, 0))),
            modality_flag=torch.tensor(
                [self.M.AUDIO_OUT if isinstance(v, dict) else self.M.TEXT for v in seg], device=dev),
        )

    def build(self, row: dict[str, Any]):
        chat = self.ChatState(self.proc)
        if row["system"]:
            chat.new_turn("system")
            chat.add_text(row["system"])
            chat.end_turn()
        for turn in row["context_turns"]:
            if "event" in turn:
                chat.new_turn("system")
                chat.add_text(turn["event"])
            else:
                wav, sr = sf.read(turn["wav"], dtype="float32", always_2d=True)
                chat.new_turn("user")
                add_user_audio(chat, torch.from_numpy(wav.mean(1)).unsqueeze(0), sr)
            chat.end_turn()
            for p in turn["passes"]:
                if p["kind"] == "tool":
                    chat.new_turn("tool")
                    chat.add_text(self.protocol.tool_text(p["text"]))
                    chat.end_turn()
                    continue
                chat.new_turn("assistant")
                self._append(chat, p["seg"])
                chat.end_turn()
        chat.new_turn("assistant")
        self._append(chat, row["prefix"])
        return chat


def input_embeddings(model, chat) -> torch.Tensor:
    with torch.no_grad():
        return model._prefill(text=chat.text, audio_in=chat.audio_in, audio_in_lens=chat.audio_in_lens,
                              audio_out=chat.audio_out, modality_flag=chat.modality_flag)


def last_text_logits(model, in_emb: torch.Tensor, proj: torch.Tensor, bf16: bool) -> torch.Tensor:
    # bf16 compute for the backbone (incl. fp32 LoRA weights); the vocabulary projection and loss stay
    # fp32, against a frozen fp32 copy of the tied text head made once.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        hidden = model.lfm(inputs_embeds=in_emb, use_cache=False).last_hidden_state[0, -1]
    return nn.functional.linear(hidden.float(), proj)


# Metric name -> how it is averaged: per optimizer-group value, per row, or per chosen token.
METRICS = ("loss", "pref_loss", "mse_elem", "mse_tgt_tokenwise", "chosen_win", "margin_win", "mean_delta")


def ftpo_group_loss(items: list[tuple[torch.Tensor, torch.Tensor, list[int], int]],
                    cfg: TrainConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """FTPOTrainer.compute_loss over one batch of (logits, ref_logits, chosen_ids, rejected_id):
    preference loss averaged per row, MSE terms pooled over the batch's masked entries.

    Returns the loss and a detached [2 * len(METRICS)] tensor of (sum, count) per metric, so
    nothing syncs to the host until logging."""
    eps = cfg.clip_epsilon_logits
    dev = items[0][0].device
    prefs, wins, margins, deltas = [], [], [], []
    elem_sum = tgt_sum = torch.zeros((), device=dev)
    elem_n = tgt_n = 0
    for logits, ref, chosen_list, rejected in items:
        chosen = torch.tensor(chosen_list, device=dev)
        delta = logits[chosen] - logits[rejected]
        weights = torch.clamp((eps - delta) / eps, 0.0, 1.0)
        prefs.append((F.softplus(eps - delta) * weights).sum() / max(len(chosen_list), 1))
        targets = torch.zeros_like(logits, dtype=torch.bool)
        targets[chosen] = True
        targets[rejected] = True
        n_tgt = len(set(chosen_list) | {rejected})
        diff = logits - ref
        elem_sum = elem_sum + diff.pow(2).masked_fill(targets, 0).sum()
        elem_n += logits.numel() - n_tgt
        tgt_sum = tgt_sum + torch.clamp(diff.abs() - cfg.tau_mse_target, min=0).pow(2).masked_fill(~targets, 0).sum()
        tgt_n += n_tgt
        d = delta.detach()
        wins.append((d > 0).float().mean())
        margins.append((d >= eps).float().sum())
        deltas.append(d.sum())
    pref = torch.stack(prefs).mean()
    mse_elem = elem_sum / max(elem_n, 1)
    mse_tgt = tgt_sum / max(tgt_n, 1)
    loss = pref + cfg.lambda_mse * mse_elem + cfg.lambda_mse_target * mse_tgt
    n_chosen = sum(len(c) for _, _, c, _ in items)
    stats = torch.stack([
        loss.detach(), torch.ones((), device=dev),
        pref.detach(), torch.ones((), device=dev),
        mse_elem.detach(), torch.ones((), device=dev),
        mse_tgt.detach(), torch.ones((), device=dev),
        torch.stack(wins).sum(), torch.full((), float(len(items)), device=dev),
        torch.stack(margins).sum(), torch.full((), float(n_chosen), device=dev),
        torch.stack(deltas).sum(), torch.full((), float(n_chosen), device=dev),
    ])
    return loss, stats


def merged_state(model) -> dict[str, torch.Tensor]:
    """The model's weights with its LoRA merged, under the source checkpoint's names and dtypes. The adapter stays
    live, and each delta is added in fp32 to the untouched base weight, so repeated calls round only once."""
    deltas = {f"{name}.base_layer.weight": sum(module.get_delta_weight(a).float() for a in module.active_adapters)
              for name, module in model.named_modules() if hasattr(module, "get_delta_weight")}
    state = {}
    for name, tensor in model.state_dict().items():
        if ".lora_" in name:
            continue
        value = tensor.detach()
        if name in deltas:
            value = (value.float() + deltas[name]).to(value.dtype)
        # The source checkpoint stores tied weights (depth_embeddings.*.to_logits) under every name, and the GGUF
        # converter reads them by name, so each name gets its own copy.
        state[name.replace("lfm.base_model.model.", "lfm.", 1).replace(".base_layer.", ".")] = (
            value.cpu().clone().contiguous())
    return state


@torch.no_grad()
def save_merged(model, src: Path, out: Path) -> None:
    """Write the merged checkpoint to `out`, which appears only once every file is in it."""
    if out.exists():
        raise ValueError(f"{out} already exists")
    final, out = out, out.with_name(out.name + ".tmp")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for p in src.iterdir():
        if p.name.endswith((".safetensors", ".safetensors.index.json")):
            continue
        dst = out / p.name
        if p.is_dir():
            shutil.copytree(p, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(p, dst)
    save_file(merged_state(model), str(out / "model.safetensors"), metadata={"format": "pt"})
    # safetensors writes the file for its owner only, here the container's root.
    (out / "model.safetensors").chmod(0o644)
    out.rename(final)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True, help="a directory antidoom.collect_audio_pairs wrote")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--max-train-examples", type=int)
    ap.add_argument("--num-epochs", type=float)
    ap.add_argument("--max-steps", type=int, help="stop after this many optimizer steps of the schedule")
    ap.add_argument("--save-every", type=int, default=0, help="save a merged snapshot every N steps; 0 saves none")
    ap.add_argument("--no-early-stopping", action="store_true", help="ignore train.early_stopping_chosen_win")
    args = ap.parse_args()

    cfg = load_config(args.config).train
    if args.max_train_examples is not None:
        cfg.max_train_examples = args.max_train_examples
    if args.num_epochs is not None:
        cfg.num_epochs = args.num_epochs
    if args.no_early_stopping:
        cfg.early_stopping_chosen_win = None
    if args.output_dir.exists() and any((args.output_dir / d).exists() for d in ("steps", "merged")):
        raise ValueError(f"{args.output_dir} holds an earlier run's checkpoints; use a new output directory")
    pairs, identity, protocol = load_collection(args.pairs)
    if weights_sha256(args.model) != identity["model_weights_sha256"]:
        raise ValueError(f"{args.pairs} was mined from other weights than {args.model}")
    if cfg.optim not in ("adamw_torch", "adamw_torch_fused"):
        raise ValueError(f"optim={cfg.optim!r} is not supported here; use adamw_torch")
    if cfg.load_in_4bit:
        raise ValueError("load_in_4bit is not supported for the audio model")
    if cfg.num_epochs <= 0:
        raise ValueError("num_epochs must be positive")
    # Launched by torchrun for data parallelism; every rank holds the same example order and takes
    # interleaved loss groups, and gradients are averaged over all groups of the optimizer step.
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

    from liquid_audio import LFM2AudioModel, LFM2AudioProcessor
    from transformers import get_linear_schedule_with_warmup

    from antidoom.ftpo_train import freeze_lora_to_last_k_layers

    dtype = torch.bfloat16 if cfg.bf16 else torch.float32
    model = LFM2AudioModel.from_pretrained(args.model, device=dev, dtype=dtype)
    use_independent_audio_lengths(model)
    proc = LFM2AudioProcessor.from_pretrained(args.model, device=dev).eval()
    model.requires_grad_(False)
    model.eval()
    model.lfm = get_peft_model(model.lfm, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules), bias="none"))
    if cfg.freeze_early_layers:
        freeze_lora_to_last_k_layers(model.lfm, k=cfg.n_layers_unfrozen, target_modules=tuple(cfg.target_modules))
    params = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        model.lfm.print_trainable_parameters()
        logger.info("lora param dtypes %s, world %d", sorted({str(p.dtype) for p in params}), world)
    builder = ContextBuilder(model, proc, protocol)
    proj = model.lfm.embed_tokens.weight.detach().float()

    examples, counts = select_examples(pairs, cfg)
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
    batches = [order[i:i + cfg.batch_size] for i in range(0, total, cfg.batch_size)]
    gas = cfg.gradient_accumulation_steps
    if gas % world:
        raise ValueError(f"gradient_accumulation_steps={gas} must be divisible by the {world} ranks")
    per_step = gas  # loss groups per optimizer step, across all ranks
    n_steps = math.ceil(len(batches) / per_step)
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
                            fused=cfg.optim == "adamw_torch_fused")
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
            if chat.modality_flag.shape[1] + 1 > cfg.max_seq_length:
                window[-2] += 1
                continue
            in_emb = input_embeddings(model, chat)
            with model.lfm.disable_adapter(), torch.no_grad():
                ref = last_text_logits(model, in_emb, proj, cfg.bf16)
            items.append((last_text_logits(model, in_emb, proj, cfg.bf16), ref, ex["chosen_ids"], ex["rejected_id"]))
        if not items:
            return None
        loss, stats = ftpo_group_loss(items, cfg)
        loss.backward()
        return stats

    last_step = min(n_steps, args.max_steps or n_steps)
    for step in range(1, last_step + 1):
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
        # Average gradients over every loss group that made it into this step, on all ranks.
        n_groups = torch.tensor(float(groups), device=dev)
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(n_groups)
            for p in params:
                dist.all_reduce(p.grad)
        if n_groups.item() == 0:
            # Nothing to learn from this step (all overlength or OOM); the schedule still advances
            # so the LR curve ends where planned.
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

        if is_main and args.save_every and step % args.save_every == 0:
            save_merged(model, args.model, args.output_dir / "steps" / f"step_{step}")

        if step % LOG_EVERY and step != last_step:
            continue
        if world > 1:
            dist.all_reduce(window)
        w = window.tolist()
        window.zero_()
        rec = {"step": step, "of": n_steps, "updates": updates, "lr": sched.get_last_lr()[0],
               "elapsed_s": round(time.perf_counter() - t0), "overlength": int(w[-2]), "oom_steps": int(w[-1]),
               **{name: w[2 * i] / w[2 * i + 1] for i, name in enumerate(METRICS) if w[2 * i + 1]}}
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
        model.lfm.save_pretrained(args.output_dir / "adapter")
        if cfg.merge_lora:
            save_merged(model, args.model, args.output_dir / "merged")
        (args.output_dir / "train_summary.json").write_text(json.dumps(
            {"examples": dict(counts), "steps_attempted": step, "updates": updates, "empty_steps": empty_steps,
             "planned_steps": n_steps, "early_stopped": stopped, "save_every": args.save_every,
             "world_size": world, "base_model": str(args.model), "pairs": str(args.pairs),
             "mined": identity}, indent=2))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
