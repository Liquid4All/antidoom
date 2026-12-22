"""Qualify the Lumi antidoom implementation on a real checkpoint and real USER audio before mining or training.

1. round_trip: liquid-omni-eval's native->HF->native conversion reproduces every source tensor exactly, so a save
   with no LoRA delta is the source checkpoint.
2. replay: for real conversations, the miner's step-wise text logprobs at a spoken-text position equal (within bf16
   kernel tolerance) the logits the FTPO trainer computes by prefilling the rebuilt context (LumiContextBuilder) in one
   pass. Contexts include the earlier turns' generated text/audio items and any tool rounds the model takes.
3. export: with a nonzero LoRA, the live adapted model's logits on a replayed context equal those of a fresh model
   loaded from the exported native model.pt (merge, q/k/v RoPE permutation, fused QKV and tied-head handling).

    python -m antidoom.lumi_qualify -c CONFIG --model CKPT --input-jsonl MANIFEST --output-dir OUT [--rows N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from antidoom.audio_protocol import AudioProtocol
from antidoom.config import load_config
from antidoom.lumi_ftpo_train import LumiContextBuilder, NativeExporter, last_text_logits, lora_deltas
from antidoom.lumi_mine import TOOL_RESULT, LumiRollout
from antidoom.lumi_runtime import VARIANT, Frame, embed_chat, item_to_json, load_model, user_audio

REPLAY_TOL = 0.25  # max |logprob difference| over the recorded top tokens (bf16 step-wise vs one-pass prefill)
EXPORT_TOL = 0.25


def replay_case(roll: LumiRollout, row: dict[str, Any], position: float) -> dict[str, Any] | None:
    """Roll a row forward to its last user turn's spoken reply; return a pair-like record at one spoken position."""
    frame = Frame(roll.proc)
    frame.chat.to(roll.model.codebook_offset.device, next(roll.model.parameters()).dtype)
    if row["system"]:
        frame.text_turn("system", row["system"])
    inputs = [("event", e) for e in row.get("callee") or []] + [("wav", p) for p in row["wavs"]]
    turns: list[dict[str, Any]] = []
    for ti, (kind, value) in enumerate(inputs):
        passes: list[dict[str, Any]] = []
        turns.append({kind: value, "passes": passes})
        if kind == "event":
            frame.text_turn("system", value)
        else:
            wav, trace = user_audio(value)
            frame.user_audio(wav)
            turns[-1]["input_audio"] = trace
        last = ti == len(inputs) - 1
        for _ in range(roll.protocol.max_tool_rounds):
            frame.open_assistant()
            context = json.loads(json.dumps(turns))
            turn = roll.turn(frame)
            if turn.budget:
                return None
            if turn.kind == "speech" and last and len(turn.speech_ids) >= 4:
                idx = max(1, min(len(turn.speech_ids) - 1, int(len(turn.speech_ids) * position)))
                return {
                    "runtime": "lumi",
                    "protocol": roll.protocol.to_dict(),
                    "system": row["system"],
                    "context_turns": context,
                    "prefix": [item_to_json(i) for i in turn.items[: turn.speech_positions[idx]]],
                    "expected": turn.logprobs[idx],
                    "speech_index": idx,
                    "tool_rounds": sum(p["kind"] == "tool" for t in context for p in t["passes"]),
                }
            frame.add_items(turn.items)
            frame.close()
            seg = [item_to_json(i) for i in turn.items]
            if turn.kind == "speech":
                passes.append({"kind": "speech", "seg": seg})
                break
            passes.append({"kind": "decision", "shape": turn.kind, "seg": seg})
            if turn.kind != "tool":
                break
            frame.text_turn("tool", roll.protocol.tool_text(TOOL_RESULT))
            passes.append({"kind": "tool", "text": TOOL_RESULT})
    return None


def compare(expected: list[tuple[str, float]], logits: torch.Tensor, tok) -> dict[str, Any]:
    lp = logits.float().log_softmax(-1)
    ids = tok.convert_tokens_to_ids([t for t, _ in expected])
    diffs = [abs(lp[i].item() - v) for i, (_, v) in zip(ids, expected, strict=True)]
    return {"top1_same": ids[0] == int(lp.argmax()), "max_abs": max(diffs), "mean_abs": sum(diffs) / len(diffs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=12)
    ap.add_argument("--variant", default=VARIANT)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"model": str(args.model), "input": str(args.input_jsonl)}
    torch.manual_seed(0)

    model, proc = load_model(args.model, variant=args.variant)
    exporter = NativeExporter(args.model, model.lfm.config.to_dict(), model.variant.lfm_config)
    exporter.check_round_trip()
    report["round_trip"] = "exact"

    # 2. replay parity: mining-temperature rollouts, rebuilt by the trainer's context builder
    gen = load_config(args.config).generation
    roll = LumiRollout(model, proc, gen, 4096, AudioProtocol("plain", 8, 1.0, 4, 3407))
    builder = LumiContextBuilder(model, proc)
    proj = model.lfm.lm_head.weight.detach().float()
    rows = [json.loads(line) for line in args.input_jsonl.open()]
    rows.sort(key=lambda r: -len(r["wavs"]))  # multi-turn rows first: earlier replies are replayed as items
    cases, results = [], []
    for i, row in enumerate(rows[: args.rows * 3]):
        if len(cases) >= args.rows:
            break
        torch.manual_seed(i)
        with torch.no_grad():
            case = replay_case(roll, row, position=(0.25, 0.5, 0.9)[i % 3])
        if case is None:
            continue
        with torch.no_grad():
            chat = builder.build(case)
            logits = last_text_logits(model, embed_chat(model, chat), proj, True)
        r = compare(case["expected"], logits, proc.tokenizer)
        r.update(conv_id=row["conv_id"], turns=len(case["context_turns"]), tool_rounds=case["tool_rounds"])
        results.append(r)
        cases.append(case)
    report["replay"] = results
    if not results:
        raise RuntimeError("no replayable spoken reply in the sampled rows")
    replay_ok = all(r["top1_same"] and r["max_abs"] < REPLAY_TOL for r in results)
    multi = sum(r["turns"] > 1 for r in results)
    report["replay_ok"] = replay_ok
    report["replay_multi_turn_cases"] = multi

    # 3. export parity with a nonzero LoRA
    from peft import LoraConfig, get_peft_model

    cfg = load_config(args.config).train
    model.lfm.model = get_peft_model(
        model.lfm.model,
        LoraConfig(r=16, lora_alpha=32, target_modules=list(cfg.target_modules), bias="none", init_lora_weights=False),
    )
    with torch.no_grad():
        for name, p in model.lfm.model.named_parameters():
            if "lora_B" in name:
                p.normal_(0, 2e-3)
    out = args.output_dir / "export-check"
    exporter.save(lora_deltas(model.lfm.model), out)
    fresh, _ = load_model(out, variant=args.variant)
    fresh_proj = fresh.lfm.lm_head.weight.detach().float()
    export = []
    with torch.no_grad():
        for case in cases[:4]:
            chat = builder.build(case)
            emb = embed_chat(model, chat)
            live = last_text_logits(model, emb, proj, True)
            base = model.lfm.model.disable_adapter()
            with base:
                unadapted = last_text_logits(model, emb, proj, True)
            reload = last_text_logits(fresh, embed_chat(fresh, chat), fresh_proj, True)
            top = live.topk(50).indices  # compare where the distribution has mass, not the bf16-noisy tail

            def diff(a, b):
                return (a.float().log_softmax(-1)[top] - b.float().log_softmax(-1)[top]).abs().max().item()

            export.append(
                {
                    "live_vs_reload_max_abs": diff(live, reload),
                    "live_vs_base_max_abs": diff(live, unadapted),
                    "top1_same": int(live.argmax()) == int(reload.argmax()),
                }
            )
    report["export"] = export
    # the LoRA must actually move the logits, and the reload must follow the live model, not the base
    export_ok = all(
        e["live_vs_reload_max_abs"] < EXPORT_TOL and e["live_vs_reload_max_abs"] < e["live_vs_base_max_abs"]
        for e in export
    )
    report["export_ok"] = export_ok
    (args.output_dir / "qualification.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("replay", "export")}), flush=True)
    print(json.dumps({"replay": results, "export": export}), flush=True)
    if not (replay_ok and export_ok):
        raise SystemExit("Lumi antidoom qualification failed; see qualification.json")


if __name__ == "__main__":
    main()
