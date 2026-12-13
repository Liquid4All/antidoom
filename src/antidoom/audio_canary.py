"""Qualify the selected model's framing, context replay and LoRA export on a GPU."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

from antidoom.audio_ftpo_train import ContextBuilder, input_embeddings, last_text_logits, save_snapshot
from antidoom.audio_mine import Rollout, Segment
from antidoom.audio_protocol import AudioProtocol, checkpoint_tool_format, file_sha256
from antidoom.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--language", choices=("en", "ja"), required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from liquid_audio import ChatState, LFM2AudioModel, LFM2AudioProcessor

    torch.manual_seed(3407)
    model = LFM2AudioModel.from_pretrained(args.model, device="cuda", dtype=torch.bfloat16).eval()
    proc = LFM2AudioProcessor.from_pretrained(args.model, device="cuda").eval()
    expected_audio = 12 if args.language == "en" else 9
    assert model.codebooks == 8
    assert model.conf.interleaved_n_text == 6 and model.conf.interleaved_n_audio == expected_audio
    policy_path = args.model / "interleave_policy.json"
    if policy_path.is_file():
        policy = json.loads(policy_path.read_text())
    elif args.language == "ja":
        policy = {
            "interleave_policy": "fixed-6-9@1+none",
            "source": "checkpoint cadence and qualified Japanese training contract",
        }
    else:
        raise ValueError("English generated-lead policy file is required")
    protocol = AudioProtocol(tool_format=checkpoint_tool_format(args.model))
    source_file = None
    clip = None
    for path in sorted(args.source.rglob("*.parquet")):
        if "audio_chat" not in pq.read_schema(path).names:
            continue
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["audio_chat"]):
            for row in batch.to_pylist():
                for turn in row["audio_chat"] or []:
                    if turn["role"] != "user":
                        continue
                    for content in turn["content"]:
                        if content.get("audio"):
                            clip, source_file = content["audio"], str(path)
                            break
                    if clip:
                        break
                if clip:
                    break
            if clip:
                break
        if clip:
            break
    if clip is None:
        raise ValueError("no real USER audio found in source")
    wav_path = args.output / "user.wav"
    wav_path.write_bytes(clip)
    wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    system = (
        "You are Claire, a personal smart home assistant."
        if args.language == "en"
        else "あなたはクレアです。スマートホームアシスタントです。"
    )
    chat = ChatState(proc)
    chat.new_turn("system")
    chat.add_text(system)
    chat.end_turn()
    chat.new_turn("user")
    chat.add_audio(torch.from_numpy(wav.mean(1)).unsqueeze(0), sr)
    chat.end_turn()
    chat.new_turn("assistant")
    decision = "<|tool_call_start|>[get_temperature()]<|tool_call_end|>"
    chat.add_text(decision)
    chat.end_turn()
    payload = '[{"current_temperature": 20, "target_temperature": 22}]'
    chat.new_turn("tool")
    chat.add_text(protocol.tool_text(payload))
    chat.end_turn()
    chat.new_turn("assistant")
    prefix_ids = proc.text.encode("<|mixed_start|>", add_special_tokens=False)
    prefix = Segment([("T", tid) for tid in prefix_ids])
    gen = load_config(Path("configs/audio_amd.yaml")).generation
    roll = Rollout(model, proc, gen, 256, protocol)
    roll._append(chat, prefix)
    pair = {
        "system": system,
        "protocol": protocol.to_dict(),
        "prefix": prefix.to_json(),
        "context_turns": [
            {
                "wav": str(wav_path),
                "passes": [
                    {"kind": "decision", "seg": proc.text.encode(decision, add_special_tokens=False)},
                    {"kind": "tool", "text": payload},
                ],
            }
        ],
    }
    rebuilt = ContextBuilder(model, proc).build(pair)
    for key in ("text", "audio_in", "audio_in_lens", "audio_out", "modality_flag"):
        assert torch.equal(getattr(chat, key), getattr(rebuilt, key)), key
    from jinja2 import Environment

    golden_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": decision},
        {"role": "tool", "content": payload},
    ]
    golden = (
        Environment()
        .from_string((args.model / "chat_template.jinja").read_text())
        .render(messages=golden_messages, tools=[], bos_token=proc.text.bos_token, add_generation_prompt=True)
        + "<|mixed_start|>"
    )
    ids = chat.text[0].tolist()
    assert ids == proc.text.encode(golden, add_special_tokens=False), "native template and mined token prefix differ"
    assert ids.count(1) == 1
    rendered = proc.text.decode(ids)
    assert ("<|tool_response_start|>" in rendered) == (protocol.tool_format == "wrapped")
    model.requires_grad_(False)
    model.lfm = get_peft_model(model.lfm, LoraConfig(r=8, lora_alpha=8, target_modules=["q_proj"], bias="none"))
    emb = input_embeddings(model, rebuilt)
    proj = model.lfm.embed_tokens.weight.detach().float()
    loss = last_text_logits(model, emb, proj, True).square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    opt = torch.optim.AdamW(params, lr=1e-5)
    opt.step()
    with torch.no_grad():
        adapted = last_text_logits(model, emb, proj, True)
    independent_weights = {}
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for name, module in model.named_modules():
            if not hasattr(module, "lora_A"):
                continue
            delta = None
            for adapter in module.active_adapters:
                product = module.lora_B[adapter].weight.float() @ module.lora_A[adapter].weight.float()
                if module.fan_in_fan_out:
                    product = product.T
                product = product * module.scaling[adapter]
                delta = product if delta is None else delta + product
            key = name.replace("lfm.base_model.model.", "lfm.", 1) + ".weight"
            base = module.get_base_layer().weight
            independent_weights[key] = (base.float() + delta).to(base.dtype).cpu()
    snapshot = args.output / "snapshot"
    before_snapshot = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    save_snapshot(model, args.model, snapshot)
    assert all(torch.equal(value.cpu(), before_snapshot[name]) for name, value in model.state_dict().items()), (
        "snapshot mutated model state"
    )
    del before_snapshot
    assets = [path for path in args.model.rglob("*") if path.is_file() and path != args.model / "model.safetensors"]
    assert all(file_sha256(path) == file_sha256(snapshot / path.relative_to(args.model)) for path in assets), (
        "snapshot changed copied assets"
    )
    with torch.no_grad():
        after_save = last_text_logits(model, emb, proj, True)
    assert torch.equal(adapted, after_save), "snapshot mutated training state"
    exported = load_file(str(snapshot / "model.safetensors"), device="cpu")
    original = load_file(str(args.model / "model.safetensors"), device="cpu")
    assert set(exported) == set(original), (set(exported) - set(original), set(original) - set(exported))
    frozen = [k for k in original if not k.startswith("lfm.")]
    assert all(torch.equal(exported[k], original[k]) for k in frozen), "audio tensors changed"
    # Preserve PEFT's in-place merge as a diagnostic; its arithmetic may round differently.
    model.lfm = model.lfm.merge_and_unload()
    expected_state = model.state_dict()
    assert set(expected_state) == set(exported)
    peft_differences = []
    for key, value in exported.items():
        peft_reference = expected_state[key].detach().cpu()
        if not torch.equal(peft_reference, value):
            peft_differences.append(
                {
                    "key": key,
                    "max_abs": (peft_reference.float() - value.float()).abs().max().item(),
                    "changed_elements": int((peft_reference != value).sum()),
                }
            )
        reference = independent_weights.get(key, original[key])
        assert reference.shape == value.shape and reference.dtype == value.dtype, key
        assert torch.equal(reference, value), f"independent FP32-add/BF16 materialization differs: {key}"
    (args.output / "merge-comparison.json").write_text(
        json.dumps({"peft_unsafe_differences": peft_differences, "independent_materialization_exact": True}, indent=2)
        + "\n"
    )
    with torch.no_grad():
        for key, weight in independent_weights.items():
            expected_state[key].copy_(weight)
    with torch.no_grad():
        rounded_reference = last_text_logits(model, emb, proj, True)
    live_drift = (rounded_reference - adapted).abs()
    live_merge_error = live_drift.max().item()
    live_merge_rmse = live_drift.square().mean().sqrt().item()
    live_merge_percentiles = torch.quantile(
        live_drift.float(), torch.tensor([0.5, 0.95, 0.99], device=live_drift.device)
    ).tolist()
    del exported, original, expected_state, independent_weights, model, roll, emb, proj
    torch.cuda.empty_cache()
    loaded = LFM2AudioModel.from_pretrained(snapshot, device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        actual = last_text_logits(
            loaded, input_embeddings(loaded, rebuilt), loaded.lfm.embed_tokens.weight.float(), True
        )
    torch.testing.assert_close(actual, rounded_reference, atol=1e-4, rtol=1e-5)
    report = {
        "model": str(args.model),
        "language": args.language,
        "source_file": source_file,
        "cadence": [6, expected_audio],
        "policy": policy,
        "bos_once": True,
        "tool_format": protocol.tool_format,
        "replay_exact": True,
        "native_template_token_prefix_equal": True,
        "gradients_finite": True,
        "snapshot_reload": True,
        "audio_tensors_equal": True,
        "snapshot_max_logit_error": (actual - rounded_reference).abs().max().item(),
        "live_adapter_to_bf16_merge_max_logit_error": live_merge_error,
        "independent_materialization_tensors_equal": True,
        "peft_unsafe_merge_difference_tensors": len(peft_differences),
        "snapshot_nonmutating_state_equal": True,
        "copied_assets_equal": True,
        "live_adapter_to_bf16_merge_rmse": live_merge_rmse,
        "live_adapter_to_bf16_merge_p50_p95_p99": live_merge_percentiles,
        "protocol": protocol.to_dict(),
        "training_fixture_only": True,
    }
    (args.output / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
